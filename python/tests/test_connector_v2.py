"""Connector v2 local contracts: resume rules, query planning, save pins, spans.

No vLLM, torch, native extension or server: the server is a fake.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field, replace
from types import SimpleNamespace

import numpy as np
import pytest

from pegaflow.connector_v2 import semantics as sem
from pegaflow.connector_v2.layout import (
    Layout,
    NsSpec,
    Parallel,
    Unsupported,
    build_layout,
    full_attention_kv_heads,
)
from pegaflow.connector_v2.policy import (
    DEFAULT_EVICTION_ALPHA,
    Policy,
    compute_keep_step_tokens,
    parse_eviction_alpha,
)
from pegaflow.connector_v2.refresh import plan_refresh
from pegaflow.connector_v2.scheduler import LoadPlan, Scheduler, StepPlan
from pegaflow.connector_v2.worker import Region, Worker

FULL4 = sem.Group(sem.FULL, 4)
CKPT4 = sem.Group(sem.CHECKPOINT, 4)
WIN = sem.Group(sem.WINDOW, 4, 7)  # vLLM sliding_window = 8


@pytest.mark.parametrize(
    "groups,present,prompt_len,expected",
    [
        pytest.param([FULL4], [{0, 1, 2}], 100, 12, id="full-prefix"),
        # As v1: the last block loads whole, vLLM recomputes the last token.
        pytest.param([FULL4], [{0, 1, 2}], 12, 11, id="last-token-recomputed"),
        pytest.param([FULL4, WIN], [{0, 1, 2}, {1, 2}], 12, 11, id="window-last-token"),
        pytest.param([FULL4, CKPT4], [{0, 1, 2}, {1, 2}], 12, 8, id="checkpoint-stays-aligned"),
        pytest.param([FULL4, CKPT4], [{0, 1, 2, 3}, {1, 2}], 21, 12, id="checkpoint-at-12"),
        pytest.param([FULL4, CKPT4], [{0, 1, 2, 3}, {0, 3}], 21, 16, id="checkpoint-at-16"),
        # Window needs blocks [(16-7)//4, 4) = [2, 4) at p=16: block 1 is a hole.
        pytest.param([FULL4, WIN], [{0, 1, 2, 3}, {2, 3}], 100, 16, id="window-hole-ok"),
        pytest.param([FULL4, WIN], [{0, 1, 2, 3}, {0, 1, 3}], 100, 8, id="window-gap"),
        pytest.param([FULL4], [set()], 100, 0, id="miss"),
    ],
)
def test_resolve(groups, present, prompt_len, expected):
    assert sem.resolve(groups, [frozenset(p) for p in present], prompt_len) == expected


def test_saveable():
    assert sem.saveable(FULL4, 12, 20) == range(3, 5)
    assert sem.saveable(CKPT4, 12, 20) == range(4, 5)
    assert sem.saveable(CKPT4, 12, 19) == range(0)
    assert sem.saveable(WIN, 0, 9) == range(0, 2)


# ------------------------------------------------------------------ layout
@dataclass
class _Spec:
    block_size: int
    page_size_bytes: int
    max_tp_shards: int | None = None
    num_kv_heads: int | None = None  # per TP rank, as vLLM's


class AttentionSpec(_Spec):
    pass


class FullAttentionSpec(_Spec):
    pass


class MLAAttentionSpec(_Spec):
    pass


@dataclass
class MambaSpec(_Spec):
    mamba_cache_mode: str = "align"


@dataclass
class SlidingWindowSpec(_Spec):
    sliding_window: int = 8


@dataclass
class _Group:
    layer_names: list[str]
    kv_cache_spec: object


@dataclass
class _Config:
    kv_cache_groups: list[_Group]
    hash_block_size: int = 4
    kv_cache_tensors: list = field(default_factory=list)


def test_layout_orders_full_first_and_splits_heads():
    cfg = _Config(
        [
            _Group(["w0"], SlidingWindowSpec(4, 512, max_tp_shards=2)),
            _Group(["f0", "f1"], FullAttentionSpec(4, 1024, max_tp_shards=2)),
        ]
    )
    layout = build_layout(cfg, Parallel(tp_size=4), {"model": "m"})
    full, win = layout.namespaces
    assert (full.gid, full.group, win.group) == (1, FULL4, WIN)
    # Two head shards over TP4: ranks 0,1 hold shard 0; 2,3 shard 1.
    assert full.roles == ((0, True), (0, False), (1, True), (1, False))
    role = full.role(3)
    assert (role["slice_bytes"], role["num_groups"], role["world_size"]) == (1024, 2, 4)
    assert (role["group"], role["save"]) == (1, False)
    assert len(full.namespace) == 32 and full.namespace != win.namespace


def _r(*groups: int) -> tuple[tuple[int, bool], ...]:
    """Roles from each rank's group: the first rank of a group saves it."""
    return tuple((g, g not in groups[:i]) for i, g in enumerate(groups))


@pytest.mark.parametrize(
    "spec,par,kv_heads,roles",
    [
        pytest.param(FullAttentionSpec(4, 1024), Parallel(4), 8, _r(0, 1, 2, 3), id="gqa-tp4"),
        # 4 KV heads over TP8: vLLM replicates each head on 2 adjacent ranks.
        pytest.param(
            FullAttentionSpec(4, 512),
            Parallel(8),
            4,
            _r(0, 0, 1, 1, 2, 2, 3, 3),
            id="gqa-replicated",
        ),
        pytest.param(MLAAttentionSpec(4, 576), Parallel(8), None, _r(*[0] * 8), id="mla-one-copy"),
        pytest.param(
            MLAAttentionSpec(4, 576),
            Parallel(8, sockets=(0, 0, 0, 0, 1, 1, 1, 1)),
            None,
            _r(0, 0, 0, 0, 1, 1, 1, 1),
            id="mla-copy-per-socket",
        ),
        pytest.param(
            FullAttentionSpec(4, 1024, max_tp_shards=2),
            Parallel(4, sockets=(0, 1, 0, 1)),
            None,
            _r(0, 1, 2, 3),
            id="replicas-across-sockets",
        ),
        # PCP replicates the cache.
        pytest.param(MLAAttentionSpec(4, 576), Parallel(2, 2), None, _r(0, 0, 0, 0), id="pcp"),
        # DCP over the PCP axis: the DCP rank is the PCP rank.
        pytest.param(
            MLAAttentionSpec(4, 576), Parallel(2, 2, 2), None, _r(0, 0, 1, 1), id="dcp=pcp"
        ),
        # DCP over TP x PCP spans PCP first: world ranks 1, 2 swap DCP ranks.
        pytest.param(
            MLAAttentionSpec(4, 576), Parallel(2, 2, 4), None, _r(0, 2, 1, 3), id="dcp=tp*pcp"
        ),
        # Two head shards x DCP2 over TP4: every rank holds a distinct part.
        pytest.param(
            FullAttentionSpec(4, 512, max_tp_shards=2),
            Parallel(4, 1, 2),
            None,
            _r(0, 1, 2, 3),
            id="gqa-dcp",
        ),
    ],
)
def test_layout_assigns_slot_groups(spec, par, kv_heads, roles):
    layout = build_layout(_Config([_Group(["l0"], spec)]), par, {}, kv_heads)
    (ns,) = layout.namespaces
    # One vLLM block spans block_size tokens on each DCP rank.
    assert ns.group == sem.Group(sem.FULL, 4 * par.dcp_size)
    assert (ns.roles, ns.num_groups) == (roles, len({g for g, _ in roles}))
    # Sockets choose copies, not the namespace.
    plain = replace(par, sockets=())
    (one,) = build_layout(_Config([_Group(["l0"], spec)]), plain, {}, kv_heads).namespaces
    assert ns.namespace == one.namespace


def test_namespaces_assign_groups_independently():
    """TP2 x PCP2 x DCP2: MLA splits by DCP rank, Mamba by TP rank."""
    cfg = _Config(
        [
            _Group(["f0"], MLAAttentionSpec(4, 576)),
            _Group(["m0"], MambaSpec(4, 4096)),
        ]
    )
    mla, mamba = build_layout(cfg, Parallel(2, 2, 2), {}).namespaces
    assert mla.roles == _r(0, 0, 1, 1)
    assert mamba.roles == _r(0, 1, 0, 1)


@pytest.mark.parametrize(
    "spec,par,same",
    [
        pytest.param(MLAAttentionSpec(8, 576), Parallel(4), True, id="mla-tp4"),
        pytest.param(MLAAttentionSpec(8, 576), Parallel(2, 2), True, id="mla-pcp"),
        pytest.param(MLAAttentionSpec(4, 288), Parallel(2, 1, 2), True, id="mla-dcp"),
        pytest.param(MLAAttentionSpec(2, 144), Parallel(2, 2, 4), True, id="mla-dcp=tp*pcp"),
        pytest.param(MLAAttentionSpec(16, 1152), Parallel(2), False, id="mla-longer-block"),
        pytest.param(FullAttentionSpec(8, 512, num_kv_heads=2), Parallel(4), True, id="gqa-tp4"),
    ],
)
def test_namespace_ignores_the_parallel_layout(spec, par, same):
    """Same model and token span: one namespace for every TP/PCP/DCP layout."""

    def ns(spec, par):
        return build_layout(_Config([_Group(["l0"], spec)]), par, {"model": "m"}).namespaces[0]

    ref_spec = (
        FullAttentionSpec(8, 1024, num_kv_heads=4)
        if isinstance(spec, FullAttentionSpec)
        else MLAAttentionSpec(8, 576)
    )
    assert (ns(spec, par).namespace == ns(ref_spec, Parallel(2)).namespace) is same


@pytest.mark.parametrize(
    "groups,is_mla,override,expected",
    [
        pytest.param([FULL4], True, None, Policy(False, "kernel"), id="mla-one-copy-kernel"),
        pytest.param([FULL4], False, None, Policy(False, "direct"), id="gqa-one-copy-direct"),
        pytest.param([FULL4, CKPT4], False, None, Policy(True, "direct"), id="hybrid-per-socket"),
        pytest.param([FULL4, CKPT4], True, None, Policy(True, "kernel"), id="hybrid-mla"),
        pytest.param([FULL4, WIN], False, " Kernel", Policy(True, "kernel"), id="override"),
    ],
)
def test_policy_defaults_follow_v1(groups, is_mla, override, expected):
    assert Policy.of(groups, is_mla, override) == expected


def test_policy_rejects_an_unknown_backend():
    with pytest.raises(ValueError):
        Policy.of([FULL4], False, "dma")


def test_layout_needs_a_full_group():
    cfg = _Config([_Group(["w0"], SlidingWindowSpec(4, 512))])
    with pytest.raises(Unsupported):
        build_layout(cfg, Parallel(), {})


# --------------------------------------------------------------- scheduler
@dataclass
class Ready:
    num_hit_blocks: int
    lease: bytes
    hit_positions: list[int] = field(default_factory=list)


@dataclass
class Loading:
    planned_hit_blocks: int | None = None


class FakeRpc:
    """Track stored keys and the keys pinned by each outstanding lease."""

    def __init__(self, stored: set[tuple[bytes, bytes]]):
        self.stored = stored
        self.loading = 0  # answer Loading this many times first
        self.planned: int | None = None  # hits a Loading prefix query plans
        self.members_loading = 0  # same, for membership queries only
        self.leases: dict[bytes, list[tuple[bytes, bytes]]] = {}
        self.queries: list[tuple[bool, int]] = []
        self.query_ids: list[str] = []
        self.refreshes: list[tuple[str, list, list, list, int, bool]] = []

    def query_object(self, instance_id, keys, prefix, query_id, candidates=None):
        self.queries.append((prefix, len(keys)))
        self.query_ids.append(query_id)
        query_id = query_id or f"q{len(self.query_ids)}"
        if self.loading:
            self.loading -= 1
            return query_id, Loading(self.planned if prefix else None)
        if not prefix and self.members_loading:
            self.members_loading -= 1
            return query_id, Loading()
        held = []
        positions = []
        if prefix:
            for key in keys:
                if key not in self.stored:
                    break
                held.append(key)
        else:
            for i, ranges in enumerate(candidates):
                column = [k for start, end in ranges for k in keys[start:end]]
                if all(key in self.stored for key in column):
                    positions = [i]
                    held = column
                    break
        lease = f"lease{len(self.queries)}".encode() if held else b""
        if lease:
            self.leases[lease] = held
        return query_id, Ready(len(held), lease, positions)

    def release(self, lease):
        self.leases.pop(lease, None)

    def refresh_prefix(self, instance_id, prefix, members, candidates, position, demote):
        self.refreshes.append((instance_id, prefix, members, candidates, position, demote))


@dataclass
class Req:
    request_id: str
    num_tokens: int
    block_hashes: list[bytes]
    shared_prefix_boundary: int = 0


def _ns(gid: int, group: sem.Group, tag: bytes) -> NsSpec:
    return NsSpec(gid, group, 1, ("l",), tag * 32, 64, 1, ((0, True),))


def _hashes(n: int) -> list[bytes]:
    return [bytes([i]) * 32 for i in range(n)]


def _layout(*groups: sem.Group) -> Layout:
    nss = tuple(_ns(i, g, bytes([65 + i])) for i, g in enumerate(groups))
    return Layout(nss)


def test_attention_only_falls_back_at_a_smaller_windows_page_boundary():
    full, window = _layout(FULL4, sem.Group(sem.WINDOW, 2, 3)).namespaces
    full = replace(full, hash_scale=2)
    hashes = _hashes(4)
    stored = {(full.namespace, key) for key in full.keys(hashes)}
    stored.update((window.namespace, key) for key in hashes[:3])
    scheduler = Scheduler(Layout((full, window)), FakeRpc(stored), "inst")
    assert scheduler.get_num_new_matched_tokens(Req("r", 9, hashes), 0) == (6, True)


def test_hit_loads_only_past_local_and_releases_unused_leases():
    layout = _layout(FULL4, WIN)
    hashes = _hashes(6)
    full, win = layout.namespaces
    stored = {(full.namespace, h) for h in hashes[:5]} | {(win.namespace, h) for h in hashes[2:5]}
    rpc = FakeRpc(stored)
    s = Scheduler(layout, rpc, "inst")
    req = Req("r", 25, hashes)
    # Local hit 8 tokens; store backs blocks up to 5 -> p = 20.
    assert s.get_num_new_matched_tokens(req, 8) == (12, True)
    # vLLM asks again while the request waits for blocks: same hit, no new query.
    n = len(rpc.queries)
    assert s.get_num_new_matched_tokens(req, 8) == (12, True)
    assert len(rpc.queries) == n and len(rpc.leases) == 2
    assert s.get_loaded_group_ids("r") == (0, 1)
    block_ids = ([10, 11, 12, 13, 14, 15], [0, 0, 22, 23, 24, 25])
    s.update_state_after_alloc(req, block_ids, 12)
    (lp,) = s.take_plan().loads
    assert not lp.fail and len(lp.leases) == 2
    # Full loads blocks 2..4; the window needs [(20-7)//4, 5) = [3, 5).
    loaded = sorted((i, gpu) for i, _, gpu in lp.blocks)
    assert loaded == [(0, 12), (0, 13), (0, 14), (1, 23), (1, 24)]


def test_window_with_a_hole_selects_a_complete_lower_window():
    layout = _layout(FULL4, WIN)
    full, win = layout.namespaces
    hashes = _hashes(6)
    # Full blocks back 20 tokens; the window holds only blocks 1 and 2, the
    # window of p = 12 ([(12-7)//4, 3) = {1, 2}), far below the top point.
    stored = {(full.namespace, h) for h in hashes[:5]} | {(win.namespace, h) for h in hashes[1:3]}
    rpc = FakeRpc(stored)
    s = Scheduler(layout, rpc, "inst")
    assert s.get_num_new_matched_tokens(Req("r", 25, hashes), 0) == (12, True)
    assert rpc.queries == [(True, 6), (False, 5)] and len(rpc.leases) == 2


def test_long_sliding_window_sends_each_page_once():
    groups = _layout(sem.Group(sem.FULL, 16), sem.Group(sem.WINDOW, 16, 4095))
    pages = 8192
    hashes = [i.to_bytes(32, "big") for i in range(pages)]
    rpc = FakeRpc({(ns.namespace, h) for ns in groups.namespaces for h in hashes})
    scheduler = Scheduler(groups, rpc, "inst")
    assert scheduler.get_num_new_matched_tokens(Req("long", 16 * pages + 1, hashes), 0) == (
        16 * pages,
        True,
    )
    assert rpc.queries == [(True, pages), (False, pages)]


@pytest.mark.parametrize("peer_has_draft,outcome", [(True, "realigned_hit"), (False, "same_hit")])
def test_cross_node_empty_draft_column_is_a_hit(peer_has_draft, outcome, caplog):
    layout = _layout(FULL4, sem.Group(sem.WINDOW, 4, 7, window_at_request_end=True))
    full, draft = layout.namespaces
    hashes = _hashes(4)
    stored = {(full.namespace, key) for key in hashes[:3]}
    left, right = (
        FakeRpc(stored),
        FakeRpc(stored | ({(draft.namespace, hashes[2])} if peer_has_draft else set())),
    )
    scheduler = Scheduler(layout, left, "two", [(layout, right)])
    try:
        with caplog.at_level("INFO"):
            # The peer's deeper point needs a draft page the first node lacks.
            # The point both can resume from needs none.
            assert scheduler.get_num_new_matched_tokens(Req("two", 17, hashes), 0) == (8, True)
        assert f"outcome={outcome}" in caplog.text
    finally:
        scheduler.shutdown()


def test_missing_draft_hashes_before_request_tail_do_not_cap_full_hit():
    full, draft = _layout(FULL4, sem.Group(sem.WINDOW, 8, 7, window_at_request_end=True)).namespaces
    hashes = _hashes(1)
    rpc = FakeRpc({(full.namespace, hashes[0])})
    scheduler = Scheduler(Layout((full, replace(draft, hash_scale=2))), rpc, "tail")
    assert scheduler.get_num_new_matched_tokens(Req("tail", 33, hashes), 0) == (4, True)


def test_window_queries_only_endpoints_with_hashes_in_every_group():
    layout = _layout(FULL4, sem.Group(sem.WINDOW, 8, 7))
    full, window = layout.namespaces
    window = replace(window, hash_scale=2)
    hashes = _hashes(3)
    rpc = FakeRpc({(full.namespace, h) for h in hashes} | {(window.namespace, hashes[1])})
    scheduler = Scheduler(Layout((full, window)), rpc, "inst")
    # The partial second window page has no key. The first page can resume at 8.
    assert scheduler.get_num_new_matched_tokens(Req("r", 12, hashes), 0) == (8, True)


@pytest.mark.parametrize("ckpt_block,expected", [(3, 16), (0, 4)], ids=["near-top", "deep"])
def test_hybrid_hit_asks_vllm_to_checkpoint_where_the_full_prefix_ends(ckpt_block, expected):
    layout = _layout(FULL4, CKPT4)
    full, ckpt = layout.namespaces
    hashes = _hashes(6)
    stored = {(full.namespace, h) for h in hashes[:5]} | {(ckpt.namespace, hashes[ckpt_block])}
    rpc = FakeRpc(stored)
    s = Scheduler(layout, rpc, "inst")
    req = Req("r", 25, hashes)
    # Full blocks back 20 tokens; resume at the only checkpoint, however far
    # below, and have vLLM commit a checkpoint at 20 for the next request.
    assert s.get_num_new_matched_tokens(req, 0) == (expected, True)
    assert req.shared_prefix_boundary == 20
    # The checkpoint asks only the points the prefix backs (4..20), never
    # past them, so the server has nothing to look for elsewhere.
    assert rpc.queries == [(True, 6), (False, 5)]


def test_checkpoint_namespaces_resume_where_every_one_holds_a_state():
    layout = _layout(FULL4, CKPT4, CKPT4)
    full, a, b = layout.namespaces
    hashes = _hashes(6)
    stored = {(full.namespace, h) for h in hashes[:5]}
    # a holds the states at 16 and 8, b only the one at 8.
    stored |= {(a.namespace, hashes[3]), (a.namespace, hashes[1]), (b.namespace, hashes[1])}
    rpc = FakeRpc(stored)
    s = Scheduler(layout, rpc, "inst")
    assert s.get_num_new_matched_tokens(Req("r", 25, hashes), 0) == (8, True)
    # One joint query leases the only point held by both checkpoint namespaces.
    assert rpc.queries == [(True, 6), (False, 10)]
    assert len(rpc.leases) == 2


def test_loading_polls_only_what_is_still_loading():
    layout = _layout(FULL4, CKPT4)
    full, ckpt = layout.namespaces
    hashes = _hashes(6)
    stored = {(full.namespace, h) for h in hashes[:5]} | {(ckpt.namespace, hashes[3])}
    rpc = FakeRpc(stored)
    rpc.loading, rpc.members_loading = 1, 1
    s = Scheduler(layout, rpc, "inst")
    req = Req("r", 25, hashes)
    # The checkpoint asks in the step the prefix answers: two waits.
    for _ in range(2):
        assert s.get_num_new_matched_tokens(req, 0) == (None, False)
    assert s.get_num_new_matched_tokens(req, 0) == (16, True)
    # The prefix answer is kept while the checkpoint query loads, and each
    # namespace polls under one query id, so the server's fetch can finish.
    assert [prefix for prefix, _ in rpc.queries] == [True, True, False, False]
    assert rpc.query_ids == ["", "q1", "", "q3"] and len(rpc.leases) == 2
    # One prefetch, as v1 counts them: the 4 full blocks and 1 checkpoint load.
    stats = s.take_stats()
    assert stats["prefetch_blocks"] == [5] and "pending_prefetches" not in stats


@pytest.mark.parametrize(
    "planned,full_blocks,points,expected,member_queries,requeries",
    [
        (5, 5, [20, 8], (20, True), 1, 0),
        (5, 4, [8], (8, True), 1, 0),
        (5, 4, [20, 8], (8, True), 3, 1),
        (5, 4, [], (0, False), 1, 0),
        (3, 5, [20], (20, True), 2, 0),
    ],
    ids=["as-planned", "point-in-shorter-prefix", "point-past-prefix", "no-point", "longer"],
)
def test_planned_prefix_asks_for_its_checkpoint_while_it_loads(
    planned, full_blocks, points, expected, member_queries, requeries
):
    layout = _layout(FULL4, CKPT4)
    full, ckpt = layout.namespaces
    hashes = _hashes(6)
    stored = {(full.namespace, h) for h in hashes[:full_blocks]}
    stored |= {(ckpt.namespace, hashes[p // 4 - 1]) for p in points}
    rpc = FakeRpc(stored)
    rpc.loading, rpc.planned = 1, planned
    s = Scheduler(layout, rpc, "inst")
    req = Req("r", 25, hashes)
    # The checkpoint is asked for at the planned end in the step that learns
    # it, long before the fetch ends.
    assert s.get_num_new_matched_tokens(req, 0) == (None, False)
    assert rpc.queries[1][0] is False
    if requeries:
        # A replacement that returns Loading must be polled under its own id.
        rpc.members_loading = 1
        assert s.get_num_new_matched_tokens(req, 0) == (None, False)
    assert s.get_num_new_matched_tokens(req, 0) == expected
    if requeries:
        assert rpc.query_ids == ["", "", "q1", "", "q4"]
    assert sum(not prefix for prefix, _ in rpc.queries) == member_queries
    stats = s.take_stats()
    assert stats["early_member_query_count"] == 1
    assert stats.get("early_member_requery_count", 0) == requeries
    assert len(rpc.leases) == (2 if expected[1] else 0)


def test_early_member_query_uses_the_shortest_shard_plan():
    layout = _layout(FULL4, CKPT4)
    hashes = _hashes(5)
    full, ckpt = layout.namespaces
    stored = {(full.namespace, h) for h in hashes} | {(ckpt.namespace, hashes[2])}
    left, right = FakeRpc(stored), FakeRpc(stored)
    left.loading, left.planned = 1, 5
    right.loading, right.planned = 1, 3
    scheduler = Scheduler(layout, left, "inst", [(layout, right)])
    req = Req("early", 21, hashes)
    try:
        assert scheduler.get_num_new_matched_tokens(req, 0) == (None, False)
        assert left.queries == right.queries == [(True, 5), (False, 3)]
        assert scheduler.get_num_new_matched_tokens(req, 0) == (12, True)
        assert scheduler.take_stats()["early_member_query_count"] == 1
        scheduler.request_finished("early")
        assert not left.leases and not right.leases
    finally:
        scheduler.shutdown()


def test_loading_namespaces_of_a_pass_wait_together():
    layout = _layout(FULL4, CKPT4, CKPT4, CKPT4)
    hashes = _hashes(6)
    full = layout.namespaces[0]
    stored = {(full.namespace, h) for h in hashes[:5]}
    stored |= {(ns.namespace, hashes[3]) for ns in layout.namespaces[1:]}
    rpc = FakeRpc(stored)
    rpc.members_loading = 1
    s = Scheduler(layout, rpc, "inst")
    req = Req("r", 25, hashes)
    # A single member query covers all three checkpoint namespaces.
    assert s.get_num_new_matched_tokens(req, 0) == (None, False)
    assert s.get_num_new_matched_tokens(req, 0) == (16, True)


def test_drifted_loading_query_is_answered_then_dropped():
    layout = _layout(FULL4)
    rpc = FakeRpc({(layout.namespaces[0].namespace, h) for h in _hashes(4)})
    rpc.loading = 1
    s = Scheduler(layout, rpc, "inst")
    req = Req("r", 17, _hashes(4))
    assert s.get_num_new_matched_tokens(req, 0) == (None, False)
    # vLLM's own hit grew meanwhile: the old query is polled with its keys,
    # its lease released, and the new keys asked.
    assert s.get_num_new_matched_tokens(req, 4) == (12, True)
    assert rpc.queries == [(True, 4), (True, 4), (True, 3)] and len(rpc.leases) == 1


def test_window_fallback_cannot_return_old_pages_after_local_prefix_grows(monkeypatch):
    layout = _layout(FULL4, WIN)
    hashes = _hashes(6)
    full, window = ([(ns.namespace, h) for h in hashes] for ns in layout.namespaces)
    stored = {*full, window[2], window[5]}
    left, right = FakeRpc(stored), FakeRpc(stored)
    query = left.query_object
    pending = {}

    def query_with_prefetch(instance, keys, prefix, query_id, candidates=None):
        # The server returns the pages of an outstanding fetch by ID.
        if query_id in pending:
            keys, candidates = pending.pop(query_id)
        elif not prefix and not query_id and len(keys) > 1:
            query_id = query_id or "fallback"
            pending[query_id] = keys, candidates
            return query_id, Loading()
        return query(instance, keys, prefix, query_id, candidates)

    monkeypatch.setattr(left, "query_object", query_with_prefetch)
    scheduler = Scheduler(layout, left, "instance", [(layout, right)])
    request = Req("r", 25, hashes)
    try:
        # The member query remains in flight while the GPU prefix grows.
        assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
        # Five pages now live on the GPU. Both shards must supply page 5.
        assert scheduler.get_num_new_matched_tokens(request, 20) == (4, True)
        scheduler.update_state_after_alloc(request, (list(range(10, 16)), list(range(20, 26))), 4)
        (load,) = scheduler.take_plan().loads
        assert load.blocks == [(0, hashes[5], 15), (1, hashes[5], 25)]
        for node, rpc in enumerate((left, right)):
            pinned = [key for n, lease in load.leases if n == node for key in rpc.leases[lease]]
            assert set(pinned) == {full[5], window[5]}
    finally:
        scheduler.shutdown()


def test_block_aligned_prompt_loads_its_last_block():
    layout = _layout(FULL4)
    rpc = FakeRpc({(layout.namespaces[0].namespace, h) for h in _hashes(2)})
    s = Scheduler(layout, rpc, "inst")
    req = Req("r", 8, _hashes(2))
    assert s.get_num_new_matched_tokens(req, 0) == (7, True)
    s.update_state_after_alloc(req, ([5, 6],), 7)
    (lp,) = s.take_plan().loads
    assert not lp.fail and [gpu for _, _, gpu in lp.blocks] == [5, 6]


@pytest.mark.parametrize(
    "groups, block_ids, external",
    [
        pytest.param((FULL4,), ([1, 2, 0, 4],), 16, id="null-block"),
        pytest.param((FULL4, CKPT4), ([1, 2, 3, 4], [5, 6, 7, 8]), 12, id="wrong-checkpoint"),
    ],
)
def test_unloadable_plan_fails_and_never_loads_again(groups, block_ids, external):
    layout = _layout(*groups)
    rpc = FakeRpc({(ns.namespace, h) for ns in layout.namespaces for h in _hashes(4)})
    s = Scheduler(layout, rpc, "inst")
    req = Req("r", 17, _hashes(4))
    assert s.get_num_new_matched_tokens(req, 0) == (16, True)
    s.update_state_after_alloc(req, block_ids, external)
    (lp,) = s.take_plan().loads
    assert lp.fail and not rpc.leases
    assert s.get_num_new_matched_tokens(req, 0) == (0, False)


@pytest.mark.parametrize(
    "failed, bad_blocks, loads_again",
    [
        pytest.param((), {9}, True, id="other-request-block"),
        pytest.param((), {3}, False, id="own-block"),
        pytest.param(("r",), (), False, id="failed-receive"),
    ],
)
def test_load_failure_by_block_or_receive_stops_loading(failed, bad_blocks, loads_again):
    layout = _layout(FULL4)
    rpc = FakeRpc({(layout.namespaces[0].namespace, h) for h in _hashes(4)})
    s = Scheduler(layout, rpc, "inst")
    req = Req("r", 17, _hashes(4))
    assert s.get_num_new_matched_tokens(req, 0) == (16, True)
    s.update_state_after_alloc(req, ([1, 2, 3, 4],), 16)
    assert not s.take_plan().loads[0].fail
    s.on_loads_done({"r"}, failed, bad_blocks)
    expected = (16, True) if loads_again else (0, False)
    assert s.get_num_new_matched_tokens(req, 0) == expected


@pytest.mark.parametrize(
    "local,peer,expected,outcome",
    [
        ((0, 2), (0, 2, 3), 12, "same_hit"),
        # The nodes answer with different points: the one that answered the
        # deeper point is asked once for the other node's point.
        ((0, 1, 2), (0, 1, 3), 8, "realigned_hit"),
        ((0, 2), (0, 1, 3), 0, "different_positive"),
        ((0, 2), (), 0, "one_miss"),
    ],
)
def test_cross_node_lookup_routes_only_matching_endpoints(local, peer, expected, outcome, caplog):
    full, ck = _layout(FULL4, CKPT4).namespaces
    layout = Layout(tuple(replace(ns, roles=((0, True), (0, False))) for ns in (full, ck)))
    a, b = (layout.for_node(node, 1) for node in range(2))
    assert a.namespaces[0].namespace != b.namespaces[0].namespace
    assert all(
        ns.role(0)["save"] and ns.role(0)["world_size"] == 1
        for part in (a, b)
        for ns in part.namespaces
    )
    hashes = _hashes(4)

    def server(part, checkpoints):
        return FakeRpc(
            {(part.namespaces[0].namespace, h) for h in hashes}
            | {(part.namespaces[1].namespace, hashes[i]) for i in checkpoints}
        )

    left, right = server(a, local), server(b, peer)
    right.stored.remove((b.namespaces[0].namespace, hashes[-1]))
    right.members_loading = 1
    scheduler = Scheduler(a, left, "instance", [(b, right)])
    request = Req("r", 17, hashes)
    try:
        assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
        with caplog.at_level("INFO"):
            assert scheduler.get_num_new_matched_tokens(request, 0) == (expected, bool(expected))
        assert f"outcome={outcome}" in caplog.text
        realigned = outcome in ("realigned_hit", "different_positive")
        assert left.queries == [(True, 4), (True, 3), (False, 3)] + [(False, 1)] * realigned
        if not expected:
            assert not left.leases and not right.leases
            return
        scheduler.update_state_after_alloc(request, ([1, 2, 3, 4], [5, 6, 7, 8]), expected)
        (load,) = scheduler.take_plan().loads
        pages = expected // 4
        assert not load.fail and load.blocks == [(0, hashes[i], i + 1) for i in range(pages)] + [
            (1, hashes[pages - 1], 4 + pages)
        ]
        assert set(load.leases) == {
            (n, lease) for n, rpc in enumerate((left, right)) for lease in rpc.leases
        }
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("peer_hits", [0, 2, 4], ids=["miss", "shorter-peer", "equal"])
def test_cross_node_prefix_leases_pin_only_the_common_blocks(peer_hits):
    layout = _layout(FULL4)
    (full,) = layout.namespaces
    hashes = _hashes(4)
    keys = [(full.namespace, h) for h in hashes]
    left, right = FakeRpc(set(keys)), FakeRpc(set(keys[:peer_hits]))
    scheduler = Scheduler(layout, left, "instance", [(layout, right)])
    request = Req("r", 17, hashes)
    try:
        assert scheduler.get_num_new_matched_tokens(request, 0) == (peer_hits * 4, bool(peer_hits))
        expected_pins = [keys[:peer_hits]] if peer_hits else []
        assert list(left.leases.values()) == list(right.leases.values()) == expected_pins
        assert right.queries == [(True, 4)]
        assert left.queries == ([(True, 4), (True, 2)] if peer_hits == 2 else [(True, 4)])
        if peer_hits:
            scheduler.update_state_after_alloc(request, ([1, 2, 3, 4],), peer_hits * 4)
            (load,) = scheduler.take_plan().loads
            assert load.leases == [(0, next(iter(left.leases))), (1, next(iter(right.leases)))]
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("loading", [False, True], ids=["partial", "loading"])
def test_failed_exact_prefix_query_releases_all_leases(monkeypatch, loading):
    layout = _layout(FULL4)
    (full,) = layout.namespaces
    hashes = _hashes(4)
    keys = [(full.namespace, h) for h in hashes]
    first, second, shortest = (FakeRpc(set(keys[:n])) for n in (4, 3, 2))
    query = second.query_object

    def short_replacement(instance, requested, prefix, query_id, candidates=None):
        if requested == keys[:2]:
            assert list(first.leases.values()) == [keys[:2]]
            assert list(second.leases.values()) == [keys[:3]] and query_id == ""
            if loading:
                second.loading = 1
            else:
                requested = requested[:1]
        return query(instance, requested, prefix, query_id)

    monkeypatch.setattr(second, "query_object", short_replacement)
    scheduler = Scheduler(layout, first, "instance", [(layout, second), (layout, shortest)])
    try:
        assert scheduler.get_num_new_matched_tokens(Req("r", 17, hashes), 0) == (0, False)
        assert second.queries == [(True, 4), (True, 2 if loading else 1)]
        assert not any(server.leases for server in (first, second, shortest))
    finally:
        scheduler.shutdown()


def test_checkpoint_saves_only_at_joint_resume_boundaries():
    # A KDA checkpoint is offered on every fine page, while DCP shards MLA
    # across eight ranks. Only every eighth checkpoint can resume a request.
    page = 1408
    layout = _layout(sem.Group(sem.FULL, page * 8), sem.Group(sem.CHECKPOINT, page))
    scheduler = Scheduler(layout, FakeRpc(set()), "inst")
    pins = []
    scheduler.bind_pins(lambda ids: pins.extend(ids), lambda _: None)
    hashes = _hashes(17)
    request = Req("r", 17 * page + 1, hashes)
    scheduler.get_num_new_matched_tokens(request, 0)
    offers = [(1, b, b * page) for b in range(1, 18)]
    scheduler.plan_saves([], lambda _: None, {"r": offers})
    assert scheduler.take_plan().saves == [(1, hashes[7], 8), (1, hashes[15], 16)]
    assert pins == [8, 16]


@pytest.mark.parametrize(
    "attention_pages,stored_attention_blocks,expected",
    [(8, 0, 16), (8, 1, 8), (1, 0, 0)],
    ids=["dcp8-last-resume-point", "dcp8-stored-prefix-first", "dcp1-vllm-keeps-it"],
)
def test_coarse_resume_points_ask_vllm_for_the_last_one(
    attention_pages, stored_attention_blocks, expected
):
    # vLLM keeps the state near the prompt end on a KDA page. Under DCP8 that
    # is rarely a resume point, so the request asks for its own last one,
    # unless a stored attention prefix without its state is there to mark.
    page = 1408
    layout = _layout(sem.Group(sem.FULL, page * attention_pages), sem.Group(sem.CHECKPOINT, page))
    hashes = _hashes(17)
    stored = {(layout.namespaces[0].namespace, h) for h in hashes[:stored_attention_blocks]}
    request = Req("r", 17 * page + 1, hashes)
    assert Scheduler(layout, FakeRpc(stored), "inst").get_num_new_matched_tokens(request, 0) == (
        0,
        False,
    )
    assert request.shared_prefix_boundary == expected * page


def test_saves_pin_blocks_until_every_worker_saved():
    layout = _layout(FULL4, CKPT4)
    rpc = FakeRpc(set())
    s = Scheduler(layout, rpc, "inst")
    pinned: list[list[int]] = []
    s.bind_pins(lambda ids: pinned.append(ids) or ids, lambda tok: pinned.remove(tok))
    req = Req("r", 9, _hashes(2))
    assert s.get_num_new_matched_tokens(req, 0) == (0, False)
    s.plan_saves([("r", 0, 9)], lambda _: ([5, 6, 7], [0, 0, 0]), {"r": [(1, 31, 8)]})
    plan = s.take_plan()
    assert sorted(gpu for _, _, gpu in plan.saves) == [5, 6, 31]
    assert s.has_pending_saves() and pinned == [[5, 6, 31]]
    assert s.take_stats()["pinned_save_blocks"] == 3
    s.on_saved_through(plan.step)
    assert not s.has_pending_saves() and not pinned
    # The drop to 0 is reported once, so the gauge does not stay stale.
    assert s.take_stats()["pinned_save_blocks"] == 0
    assert "pinned_save_blocks" not in s.take_stats()


# ------------------------------------------------------------------ worker
class _Rpc:
    def __init__(self):
        self.registered = None
        self.saved = []
        self.loaded = []

    def register_context_v2(self, instance_id, device_id, roles, regions, backend):
        self.registered = (device_id, roles, regions, backend)

    def save_objects(self, instance_id, device_id, writes):
        self.saved.append(writes)

    def load_objects(self, instance_id, device_id, shm, objects, leases):
        self.loaded_objects = objects
        self.loaded.append((len(objects), sorted(leases)))


class _Ready:
    def synchronize(self):
        pass


def _release_group(policy, specs, *, sharded=False, **params):
    return SimpleNamespace(
        manager_config=SimpleNamespace(
            manager_cls=type(policy, (), {}), params=SimpleNamespace(**params)
        ),
        kv_cache_specs=specs,
        layer_names=list(specs),
        block_size=1408,
        dcp_sharded=sharded,
        sliding_window_reach=2047,
    )


@pytest.mark.parametrize(
    "draft_heads,overrides,expected",
    [(None, None, 2), (2, None, 2), (4, None, None), (None, [{"total_num_kv_heads": 1}], None)],
)
def test_full_attention_head_count_must_apply_to_every_layer(draft_heads, overrides, expected):
    main = SimpleNamespace(
        get_total_num_kv_heads=lambda: 2,
        model_arch_config=SimpleNamespace(per_layer_overrides=overrides),
    )
    draft = (
        None if draft_heads is None else SimpleNamespace(get_total_num_kv_heads=lambda: draft_heads)
    )
    config = SimpleNamespace(
        model_config=main, speculative_config=SimpleNamespace(draft_model_config=draft)
    )
    assert full_attention_kv_heads(config) == expected


@pytest.mark.parametrize(
    "policy,max_shards,sockets,local_roles",
    [
        ("FullAttentionManager", None, (), _r(0, 0, 0, 0)),
        ("FullAttentionManager", 4, (), _r(0, 0, 1, 1)),
        ("SlidingWindowManager", None, (), _r(0, 1, 2, 3)),
        # Two sockets on each node: a replicated part keeps one copy on each.
        ("FullAttentionManager", None, (0, 0, 1, 1) * 2, _r(0, 0, 1, 1)),
    ],
)
def test_release_gqa_saves_each_distinct_part_per_node(policy, max_shards, sockets, local_roles):
    spec = AttentionSpec(1408, 16, num_kv_heads=1, max_tp_shards=max_shards)
    full = _release_group("FullAttentionManager", {"anchor": spec}, sharded=True)
    target = _release_group(policy, {"target": spec}, sharded=True)
    layout = build_layout(_Config([full, target]), Parallel(8, sockets=sockets), {}, kv_heads=2)
    assert layout.namespaces[1].num_groups == 2 * sum(save for _, save in local_roles)
    one_socket = build_layout(_Config([full, target]), Parallel(8), {}, kv_heads=2)
    for node in range(2):
        ns = layout.for_node(node, 4).namespaces[1]
        assert ns.roles == local_roles
        # The scheduler sees its own node's sockets only: a node's namespace
        # must not depend on where that node keeps its copies.
        assert ns.namespace == one_socket.for_node(node, 4).namespaces[1].namespace


def test_release_manager_policy_sets_group_resume_geometry():
    cfg = _Config(
        [
            _release_group(
                "FullAttentionManager", {"mla": MLAAttentionSpec(1408, 811008)}, sharded=True
            ),
            _release_group(
                "MambaManager", {"kda": MambaSpec(1408, 915456)}, enable_prefix_caching=True
            ),
            _release_group(
                "DFlashSlidingWindowManager", {"draft": FullAttentionSpec(1408, 720896)}
            ),
        ],
        hash_block_size=1408,
    )
    layout = build_layout(cfg, Parallel(8, 1, 8), {})
    assert layout.groups == [
        sem.Group(sem.FULL, 11264),
        sem.Group(sem.CHECKPOINT, 1408),
        sem.Group(sem.WINDOW, 1408, 2047, window_at_request_end=True),
    ]
    # With TP8/DCP8 every DCP lane holds distinct MLA bytes, including
    # the four lanes on the second node after its slot IDs are made local.
    mla = layout.namespaces[0]
    assert mla.roles == tuple((lane, True) for lane in range(8))
    halves = [layout.for_node(node, 4).namespaces[0] for node in (0, 1)]
    assert halves[0].namespace != halves[1].namespace
    for part in halves:
        assert part.roles == tuple((slot, True) for slot in range(4))
        assert part.hash_scale == 8 and part.group == mla.group


@pytest.mark.parametrize(
    "prompt,stored_draft,expected_hit,expected_draft",
    [
        (33, [], 12, []),  # The hit ends before the drafter's read window.
        (17, [2], 12, [2]),  # Only positions [10, 12) contribute to the hit.
        (17, [], 8, []),  # Fall back below the missing draft page.
    ],
)
def test_dflash_queries_and_loads_only_the_request_tail(
    prompt, stored_draft, expected_hit, expected_draft
):
    full = _release_group("FullAttentionManager", {"full": AttentionSpec(4, 16)})
    draft = _release_group("DFlashSlidingWindowManager", {"draft": AttentionSpec(4, 16)})
    full.block_size = draft.block_size = 4
    draft.sliding_window_reach = 7
    layout = build_layout(_Config([full, draft], hash_block_size=4), Parallel(), {})
    hashes = _hashes(prompt // 4)
    full_ns, draft_ns = layout.namespaces
    rpc = FakeRpc(
        {(full_ns.namespace, key) for key in hashes[:3]}
        | {(draft_ns.namespace, hashes[i]) for i in stored_draft}
    )
    s = Scheduler(layout, rpc, "i")
    req = Req("r", prompt, hashes)
    try:
        assert s.get_num_new_matched_tokens(req, 0) == (expected_hit, True)
        draft_blocks = [0, 0, 3]  # vLLM leaves the earlier draft positions null.
        s.update_state_after_alloc(req, ([1, 2, 3], draft_blocks), expected_hit)
        (load,) = s.take_plan().loads
        assert not load.fail
        assert [key for i, key, _ in load.blocks if i == 1] == [hashes[i] for i in expected_draft]
    finally:
        s.shutdown()


def test_mixed_pages_survive_scheduler_spec_collapse_and_round_trip():
    mla, index = MLAAttentionSpec(4, 64), MLAAttentionSpec(4, 16)
    group = _Group(["mla", "index"], SimpleNamespace(kv_cache_specs={"index": index, "mla": mla}))
    cfg = _Config(
        [group],
        kv_cache_tensors=[
            SimpleNamespace(layers=["mla"], layer_stride=64),
            SimpleNamespace(layers=["index"], layer_stride=16),
        ],
    )
    cfg.kv_cache_layout = "BLHNC"
    layout = build_layout(cfg, Parallel(), {})
    group.kv_cache_spec = index
    assert build_layout(cfg, Parallel(), {}) == layout
    (ns,) = layout.namespaces
    assert ns.packed_spans == (("index", 16), ("mla", 64))
    assert ns.role(0)["slice_bytes"] == 80
    assert len(ns.role(0)["layer_names"]) == 1
    rpc = _Rpc()
    w = Worker(layout, rpc, "inst", 0, 0, lambda: _State(1), _Ready)
    views = {"mla": Region(b"h" * 64, 4096, 320), "index": Region(b"h" * 64, 4096, 8)}
    strides = {"mla": 256, "index": 128}
    try:
        with pytest.raises(Unsupported, match="layer index has no KV cache"):
            w.register({"mla": views["mla"]}, strides, lambda t: t)
        w.register(views, strides, lambda t: t)
        blocks = [(0, b"k" * 32, 2)]
        w.save(StepPlan(step=1, saves=blocks))
        w.start(StepPlan(loads=[LoadPlan("r", [(0, b"lease")], blocks)]))
        assert w.poll() == ({"r"}, set())
    finally:
        w.shutdown()
    assert rpc.loaded_objects == rpc.saved[0]
    assert struct.unpack("<4Q", rpc.loaded_objects[0][2]) == (264, 16, 832, 64)


@pytest.mark.parametrize("order", ["BHLNC", "LHBNC", "BLHNC", "BLNHC", "LBHNC", "LBNHC"])
def test_worker_round_trips_layer_views(order):
    dims = {"B": 4, "L": 2, "H": 2, "N": 2, "C": 4}
    raw = np.arange(128, dtype=np.uint8)
    cache = raw.reshape([dims[d] for d in order]).transpose([order.index(d) for d in "BLHNC"])
    views = {"a": cache[:, 0], "b": cache[:, 1]}

    def share(view):
        return Region(
            b"h" * 64,
            raw.nbytes,
            view.ctypes.data - raw.ctypes.data,
            view.shape[1],
            view.strides[1],
        )

    layout = build_layout(_Config([_Group(["a", "b"], FullAttentionSpec(4, 16))]), Parallel(), {})
    rpc = _Rpc()
    w = Worker(layout, rpc, "inst", 0, 0, lambda: _State(1), _Ready)
    key = b"k" * 32
    try:
        w.register(views, {name: v.strides[0] for name, v in views.items()}, share)
        w.save(StepPlan(step=1, saves=[(0, key, 1)]))
        w.start(StepPlan(loads=[LoadPlan("r", [(0, b"lease")], [(0, key, 2)])]))
    finally:
        w.shutdown()

    ((_, _, saved),) = rpc.saved[0]
    ((_, _, loaded),) = rpc.loaded_objects
    payload = b"".join(raw[at : at + n].tobytes() for at, n in struct.iter_unpack("<QQ", saved))
    original = cache[1].copy()
    raw.fill(0)
    cursor = 0
    for at, n in struct.iter_unpack("<QQ", loaded):
        raw[at : at + n] = np.frombuffer(payload, dtype=np.uint8, count=n, offset=cursor)
        cursor += n
    np.testing.assert_array_equal(cache[2], original)
    assert not cache[[0, 1, 3]].any()
    if order in ("BHLNC", "LHBNC"):
        assert payload == original.tobytes()


def test_worker_registers_one_region_and_packs_spans():
    layout = Layout((NsSpec(0, FULL4, 1, ("a", "b"), b"N" * 32, 64, 1, ((0, True),)),))
    rpc = _Rpc()
    w = Worker(layout, rpc, "inst", 0, 3, object, _Ready)
    regions = {"a": Region(b"h" * 64, 10_000, 100), "b": Region(b"h" * 64, 10_000, 5_000)}
    w.register({"a": "A", "b": "B"}, {"a": 64, "b": 128}, lambda t: regions[t.lower()])
    device, roles, regs, backend = rpc.registered
    assert (device, len(regs), backend) == (3, 1, "direct")
    assert (roles[0]["group"], roles[0]["save"], roles[0]["slice_bytes"]) == (0, True, 64)
    # Two requests of one step computed the same block: one write.
    w.save(type("P", (), {"saves": [(0, b"k" * 32, 2), (0, b"k" * 32, 2)], "step": 0})())
    w.shutdown()
    ((key, region, spans),) = rpc.saved[0]
    assert key == (b"N" * 32, b"k" * 32) and region == 0
    assert struct.unpack("<4Q", spans) == (100 + 2 * 64, 64, 5_000 + 2 * 128, 64)
    assert w.saved_through() == 0


class _State:
    def __init__(self, state: int, ready: bool = True):
        self.state = state
        self.ready = ready

    def shm_name(self):
        return "shm"

    def is_ready(self):
        return self.ready

    def get_state(self):
        return self.state


def test_worker_loads_a_step_in_one_rpc_and_fails_it_as_a_whole():
    layout = Layout((NsSpec(0, FULL4, 1, ("a",), b"N" * 32, 64, 1, ((0, True),)),))
    rpc = _Rpc()
    states = [_State(1), _State(-1)]
    w = Worker(layout, rpc, "inst", 0, 0, lambda: states.pop(0), _Ready)
    w.register({"a": "A"}, {"a": 64}, lambda t: Region(b"h" * 64, 10_000, 0))
    step = StepPlan(
        loads=[
            LoadPlan("r1", [(0, b"l1"), (1, b"peer")], [(0, b"x" * 32, 1)]),
            LoadPlan("r2", [(0, b"l2")], [(0, b"y" * 32, 2), (0, b"z" * 32, 3)]),
            LoadPlan("r3", fail=True),
        ]
    )
    w.start(step)
    assert rpc.loaded == [(3, [b"l1", b"l2"])]
    assert w.poll() == ({"r1", "r2", "r3"}, {"r3"})
    w.start(StepPlan(loads=[LoadPlan("r4", [(0, b"l4")], [(0, b"w" * 32, 4)])]))
    assert w.poll() == ({"r4"}, {"r4"})
    # A load that never completes fails once it times out.
    states.append(_State(0, ready=False))
    w.start(StepPlan(loads=[LoadPlan("r5", [(0, b"l5")], [(0, b"v" * 32, 5)])]))
    assert w.poll() == (set(), set())
    w.LOAD_TIMEOUT_S = -1.0
    assert w.poll() == ({"r5"}, {"r5"})
    stats = w.take_stats()
    assert stats["load_blocks"] == [3, 1, 1]
    assert (stats["load_success_count"], stats["load_failure_count"]) == (1, 2)
    assert w.block_errors() == set()
    w.shutdown()


def test_worker_reports_failed_loads_by_block_with_one_group():
    layout = Layout((NsSpec(0, FULL4, 1, ("a",), b"N" * 32, 64, 1, ((0, True),)),))
    w = Worker(layout, _Rpc(), "inst", 0, 0, lambda: _State(-1), _Ready, block_errors=True)
    w.register({"a": "A"}, {"a": 64}, lambda t: Region(b"h" * 64, 10_000, 0))
    w.start(
        StepPlan(
            loads=[
                LoadPlan("r1", [(0, b"l1")], [(0, b"x" * 32, 1), (0, b"y" * 32, 2)]),
                LoadPlan("r2", fail=True),  # nothing written: a failed receive
            ]
        )
    )
    assert w.poll() == ({"r1", "r2"}, {"r2"})
    assert w.block_errors() == {1, 2} and w.block_errors() == set()
    w.shutdown()


def test_worker_raises_on_fatal_unconfirmed_dma_load_without_recompute_blocks():
    layout = Layout((NsSpec(0, FULL4, 1, ("a",), b"N" * 32, 64, 1, ((0, True),)),))
    w = Worker(layout, _Rpc(), "inst", 0, 0, lambda: _State(-2), _Ready, block_errors=True)
    w.register({"a": "A"}, {"a": 64}, lambda t: Region(b"h" * 64, 10_000, 0))
    w.start(
        StepPlan(
            loads=[
                LoadPlan("r1", [(0, b"l1")], [(0, b"x" * 32, 1), (0, b"y" * 32, 2)]),
            ]
        )
    )
    with pytest.raises(RuntimeError, match="fatal load error"):
        w.poll()
    assert w.block_errors() == set()
    w.shutdown()


# --------------------------------------------------------- prefix eviction
def test_eviction_alpha_parsing_and_keep_step_derivation():
    assert parse_eviction_alpha(None) == DEFAULT_EVICTION_ALPHA
    assert parse_eviction_alpha("0") == 0.0
    assert parse_eviction_alpha(0.2) == 0.2
    for bad in (-0.1, "nan", "inf", True, "bad"):
        with pytest.raises(ValueError):
            parse_eviction_alpha(bad)

    # Pure full model -> keep_step_tokens == 0 (refresh still runs, no demotion)
    pure_full = Layout(
        (NsSpec(0, sem.Group(sem.FULL, 128), 1, ("f0",), b"F" * 32, 1024, 1, ((0, True),)),)
    )
    assert compute_keep_step_tokens(pure_full, 0.15) == 0

    # Qwen3.5-like hybrid: full 20 MiB/640 tok, 3 ckpt groups x 20 MiB = 60 MiB -> E = 1920 tok -> 12800 tok
    qwen_layout = Layout(
        (
            NsSpec(3, sem.Group(sem.FULL, 640), 5, ("f0",), b"F" * 32, 20 << 20, 1, ((0, True),)),
            NsSpec(
                0, sem.Group(sem.CHECKPOINT, 640), 5, ("c0",), b"A" * 32, 20 << 20, 1, ((0, True),)
            ),
            NsSpec(
                1, sem.Group(sem.CHECKPOINT, 640), 5, ("c1",), b"B" * 32, 20 << 20, 1, ((0, True),)
            ),
            NsSpec(
                2, sem.Group(sem.CHECKPOINT, 640), 5, ("c2",), b"C" * 32, 20 << 20, 1, ((0, True),)
            ),
        )
    )
    assert compute_keep_step_tokens(qwen_layout, 0.15) == 12800
    assert compute_keep_step_tokens(qwen_layout, 0.0) == 0
    # Tiny positive alpha must clamp cleanly to u32 max instead of raising OverflowError.
    assert 0 < compute_keep_step_tokens(qwen_layout, 1e-308) <= (1 << 32) - 1

    # Gemma-4-E4B-it layout: 7 full layers (bt=128, 2x head_dim -> 2*page) + 35 SWA layers
    # (bt=256, W=511 -> 2 blocks/window, 2x page per 256-tok block).
    # full/tok = 14*page/128; anchor_bytes = 35 * (2*page) * 2 = 140*page.
    # E = 140 / (14/128) = 1280 tok; 1280 / 0.15 = 8533.3 -> aligned to lcm(128, 256)=256 -> 8448 tok.
    gemma_layout = Layout(
        (
            NsSpec(
                0,
                sem.Group(sem.FULL, 128),
                1,
                tuple(f"f{i}" for i in range(7)),
                b"F" * 32,
                2048,
                1,
                ((0, True),),
            ),
            NsSpec(
                1,
                sem.Group(sem.WINDOW, 256, 511),
                2,
                tuple(f"w{i}" for i in range(35)),
                b"W" * 32,
                2048,
                1,
                ((0, True),),
            ),
        )
    )
    assert compute_keep_step_tokens(gemma_layout, 0.15) == 8448


def test_cross_node_refresh_uses_each_servers_namespace_and_packed_slot_bytes():
    page = 1408
    roles = tuple((r, True) for r in range(8))
    full = NsSpec(
        3,
        sem.Group(sem.FULL, page),
        1,
        ("index",),
        b"F" * 32,
        24 * (811_008 + 95_744),
        1,
        ((0, True),) + ((0, False),) * 7,
    )
    checkpoints = tuple(
        NsSpec(
            i,
            sem.Group(sem.CHECKPOINT, page),
            1,
            tuple(f"k{j}" for j in range(23)),
            bytes([i]) * 32,
            915_456,
            8,
            roles,
        )
        for i in range(3)
    )
    window = NsSpec(
        4,
        sem.Group(sem.WINDOW, page, 2047, window_at_request_end=True),
        1,
        tuple(f"w{j}" for j in range(5)),
        b"W" * 32,
        720_896,
        8,
        roles,
    )
    layout = Layout((full, *checkpoints, window))
    a, b = (layout.for_node(node, 4) for node in range(2))
    assert compute_keep_step_tokens(a) == 86 * page
    left, right = FakeRpc(set()), FakeRpc(set())
    scheduler = Scheduler(a, left, "inst", [(b, right)])
    hashes = _hashes(3)
    try:
        req = Req("r", page * 3, hashes)
        scheduler.get_num_new_matched_tokens(req, 0)
        scheduler.request_finished(req.request_id)
        for part, rpc in ((a, left), (b, right)):
            ((_, prefix, members, points, split, demote),) = rpc.refreshes
            assert prefix == [(part.namespaces[0].namespace, hashes, page)]
            assert members == [(part.namespaces[i].namespace, hashes, page) for i in (4, 1, 2, 3)]
            assert split == 1 and demote
            # The draft window starts at page 1 for every candidate.
            assert points == [
                ([(1, 1), (3, 4), (6, 7), (9, 10)], 1, 0),
                ([(1, 2), (4, 5), (7, 8), (10, 11)], 2, 0),
                ([(1, 3), (5, 6), (8, 9), (11, 12)], 3, 0),
            ]
        assert a.namespaces[0].namespace != b.namespaces[0].namespace
    finally:
        scheduler.shutdown()


def test_refresh_skips_request_without_a_joint_boundary():
    full, ckpt = _layout(sem.Group(sem.FULL, 16), CKPT4).namespaces
    full = replace(full, hash_scale=4)
    rpc = FakeRpc(set())
    scheduler = Scheduler(Layout((full, ckpt)), rpc, "inst")
    req = Req("short", 12, _hashes(3))
    scheduler.get_num_new_matched_tokens(req, 0)
    scheduler.request_finished(req.request_id)
    assert not rpc.refreshes


def test_refresh_counts_mixed_prefix_widths_and_maps_overlapping_windows_once():
    groups = [FULL4, sem.Group(sem.FULL, 8), WIN, sem.Group(sem.CHECKPOINT, 8)]
    keys = [_hashes(n) for n in (6, 3, 6, 3)]
    plan = plan_refresh(groups, keys, 24, 16)
    assert plan.prefix_groups == [(0, keys[0], 4), (1, keys[1], 8)]
    assert plan.member_groups == [(2, keys[2], 4), (3, keys[3], 8)]
    assert plan.candidates == [
        ([(0, 2), (6, 7)], 3, 0),
        ([(2, 4), (7, 8)], 6, 0),
        ([(4, 6), (8, 9)], 9, 1),
    ]


def test_refresh_window_only_keeps_fallbacks_for_partial_saves():
    keys = [_hashes(5)] * 2
    plan = plan_refresh([FULL4, WIN], keys, 20, 16)
    assert plan.candidates == [
        ([(0, 1)], 1, None),
        ([(0, 2)], 2, 8),
        ([(1, 3)], 3, None),
        ([(2, 4)], 4, 16),
        ([(3, 5)], 5, None),
    ]
    disabled = plan_refresh([FULL4, WIN], keys, 20, 0)
    assert not disabled.demote and not disabled.candidates
    assert disabled.prefix_groups == [(0, keys[0], 4)]
    assert disabled.member_groups == [(1, keys[1], 4)]


def test_refresh_off_step_window_and_tail_beyond_last_candidate():
    groups = [sem.Group(sem.FULL, 8), sem.Group(sem.WINDOW, 4, 12), sem.Group(sem.WINDOW, 4, 4)]
    plan = plan_refresh(groups, [_hashes(2), _hashes(4), _hashes(4)], 16, 16)
    assert plan.candidates == [
        ([(0, 2), (5, 6)], 1, None),
        ([(0, 3), (6, 7)], 2, 12),
        ([(1, 4), (7, 8)], 2, 16),
    ]
    groups = [FULL4, WIN, CKPT4, sem.Group(sem.CHECKPOINT, 8)]
    keys = [_hashes(n) for n in (3, 3, 3, 1)]
    plan = plan_refresh(groups, keys, 12, 16)
    # The unused tails of both the window and the first checkpoint occupy slots.
    assert plan.member_groups == [(1, keys[1], 4), (2, keys[2], 4), (3, keys[3], 8)]
    assert plan.candidates == [([(0, 2), (4, 5), (6, 7)], 2, 0)]


def test_scheduler_refreshes_prefix_immediately_or_after_pending_saves():
    full_layout = _layout(FULL4)
    rpc_full = FakeRpc(set())
    sched_full = Scheduler(full_layout, rpc_full, "inst-full")
    req = Req("r1", 12, _hashes(3))
    sched_full.get_num_new_matched_tokens(req, 0)
    sched_full.request_finished("r1")
    prefix = [(full_layout.namespaces[0].namespace, req.block_hashes, 4)]
    assert rpc_full.refreshes == [("inst-full", prefix, [], [], 0, False)]

    # Short prompt (< 1 block) sends no refresh.
    req_short = Req("r-short", 2, _hashes(1))
    sched_full.get_num_new_matched_tokens(req_short, 0)
    sched_full.request_finished("r-short")
    assert len(rpc_full.refreshes) == 1

    # Hybrid Full + SWA with pending save defers refresh_prefix until THAT request's save step,
    # while an unrelated finished request with no saves fires immediately.
    swa_layout = _layout(FULL4, WIN)
    rpc_swa = FakeRpc(set())
    sched_swa = Scheduler(swa_layout, rpc_swa, "inst-swa", eviction_alpha=0.15)
    unpinned: list[object] = []
    sched_swa.bind_pins(lambda ids: tuple(ids), unpinned.append)
    req2 = Req("r2", 16, _hashes(4))
    req_nosave = Req("r-nosave", 16, _hashes(4))
    sched_swa.get_num_new_matched_tokens(req2, 0)
    sched_swa.get_num_new_matched_tokens(req_nosave, 0)
    sched_swa.plan_saves([("r2", 0, 16)], lambda _: [[1, 2, 3, 4], [5, 6, 7, 8]])
    sched_swa.request_finished("r2")
    assert rpc_swa.refreshes == []  # deferred while r2's own save step 0 is still pinned
    sched_swa.request_finished("r-nosave")
    assert len(rpc_swa.refreshes) == 1  # unrelated request with no saves fires immediately
    sched_swa.on_saved_through(0)
    assert len(rpc_swa.refreshes) == 2
    inst, prefix, members, points, split, demote = rpc_swa.refreshes[1]
    assert (inst, len(prefix), len(members), split, demote) == ("inst-swa", 1, 1, 1, True)
    assert points[-1][:2] == ([(2, 4)], 4)

    # shutdown() drops any unsent pending refreshes cleanly.
    req3 = Req("r3", 16, _hashes(4))
    sched_swa.get_num_new_matched_tokens(req3, 0)
    sched_swa.plan_saves([("r3", 0, 16)], lambda _: [[1, 2, 3, 4], [5, 6, 7, 8]])
    sched_swa.request_finished("r3")
    sched_swa.shutdown()
    sched_swa.on_saved_through(1)
    assert len(rpc_swa.refreshes) == 2


def test_refresh_waits_for_a_checkpoint_offered_after_the_last_full_save():
    rpc = FakeRpc(set())
    scheduler = Scheduler(_layout(FULL4, CKPT4), rpc, "inst")
    scheduler.bind_pins(tuple, lambda _: None)
    req = Req("r", 8, _hashes(2))
    scheduler.get_num_new_matched_tokens(req, 0)
    scheduler.plan_saves([("r", 0, 8)], lambda _: [[1, 2]])
    scheduler.plan_saves([], lambda _: None, offers={"r": [(1, 3, 8)]})
    scheduler.request_finished("r")
    scheduler.on_saved_through(0)
    assert not rpc.refreshes
    scheduler.on_saved_through(1)
    assert len(rpc.refreshes) == 1
