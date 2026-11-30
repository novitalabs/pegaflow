"""Connector v2 local contracts: resume rules, query planning, save pins, spans.

No vLLM, torch, native extension or server: the server is a fake.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field, replace

import pytest

from pegaflow.connector_v2 import semantics as sem
from pegaflow.connector_v2.layout import Layout, NsSpec, Parallel, Unsupported, build_layout
from pegaflow.connector_v2.policy import (
    DEFAULT_EVICTION_ALPHA,
    Policy,
    compute_keep_step_tokens,
    parse_eviction_alpha,
)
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


class Loading:
    pass


class FakeRpc:
    """Holds a set of (namespace, prefix) keys; leases are counters."""

    def __init__(self, stored: set[tuple[bytes, bytes]]):
        self.stored = stored
        self.loading = 0  # answer Loading this many times first
        self.members_loading = 0  # same, for membership queries only
        self.leases: set[bytes] = set()
        self.queries: list[tuple[bool, int]] = []
        self.query_ids: list[str] = []
        self.refreshes: list[tuple[str, list, list, list, int]] = []

    def query_object(self, instance_id, keys, prefix, query_id):
        self.queries.append((prefix, len(keys)))
        self.query_ids.append(query_id)
        query_id = query_id or f"q{len(self.query_ids)}"
        if self.loading:
            self.loading -= 1
            return query_id, Loading()
        if not prefix and self.members_loading:
            self.members_loading -= 1
            return query_id, Loading()
        hits = [i for i, k in enumerate(keys) if k in self.stored]
        if prefix:
            n = 0
            while n < len(keys) and keys[n] in self.stored:
                n += 1
            hits = list(range(n))
        lease = f"lease{len(self.leases)}".encode() if hits else b""
        if lease:
            self.leases.add(lease)
        return query_id, Ready(len(hits), lease, [] if prefix else hits)

    def release(self, lease):
        self.leases.discard(lease)

    def refresh_prefix(
        self, instance_id, full_groups, checkpoint_groups, window_groups, keep_step_tokens
    ):
        self.refreshes.append(
            (instance_id, full_groups, checkpoint_groups, window_groups, keep_step_tokens)
        )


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


def test_window_with_a_hole_asks_again_below_it():
    layout = _layout(FULL4, WIN)
    full, win = layout.namespaces
    hashes = _hashes(6)
    # Full blocks back 20 tokens; the window holds only blocks 1 and 2, the
    # window of p = 12 ([(12-7)//4, 3) = {1, 2}), far below the top point.
    stored = {(full.namespace, h) for h in hashes[:5]} | {(win.namespace, h) for h in hashes[1:3]}
    rpc = FakeRpc(stored)
    s = Scheduler(layout, rpc, "inst")
    assert s.get_num_new_matched_tokens(Req("r", 25, hashes), 0) == (12, True)
    # Block 3 of the top window [3, 5) misses: ask again at 12, the highest
    # point whose window ends at or below block 3.
    assert rpc.queries == [(True, 6), (True, 2), (True, 2)] and len(rpc.leases) == 2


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
    # After the prefix (top = 20), one membership ask each over the points
    # up to 20 only; 8 is the highest point both hold.
    assert rpc.queries == [(True, 6), (False, 5), (False, 5)]
    assert len(rpc.leases) == 3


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


def test_loading_namespaces_of_a_pass_wait_together():
    layout = _layout(FULL4, CKPT4, CKPT4, CKPT4)
    hashes = _hashes(6)
    full = layout.namespaces[0]
    stored = {(full.namespace, h) for h in hashes[:5]}
    stored |= {(ns.namespace, hashes[3]) for ns in layout.namespaces[1:]}
    rpc = FakeRpc(stored)
    rpc.members_loading = 3  # each checkpoint namespace starts a fetch
    s = Scheduler(layout, rpc, "inst")
    req = Req("r", 25, hashes)
    # All three fetches start in one step, so the hit comes one step later.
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


def test_block_aligned_prompt_loads_its_last_block():
    layout = _layout(FULL4)
    rpc = FakeRpc({(layout.namespaces[0].namespace, h) for h in _hashes(2)})
    s = Scheduler(layout, rpc, "inst")
    req = Req("r", 8, _hashes(2))
    assert s.get_num_new_matched_tokens(req, 0) == (7, True)
    s.update_state_after_alloc(req, ([5, 6],), 7)
    (lp,) = s.take_plan().loads
    assert not lp.fail and [gpu for _, _, gpu in lp.blocks] == [5, 6]


def test_unloadable_plan_fails_and_never_loads_again():
    layout = _layout(FULL4)
    rpc = FakeRpc({(layout.namespaces[0].namespace, h) for h in _hashes(4)})
    s = Scheduler(layout, rpc, "inst")
    req = Req("r", 17, _hashes(4))
    assert s.get_num_new_matched_tokens(req, 0) == (16, True)
    # vLLM handed a null block where a full block must load: plan fails.
    s.update_state_after_alloc(req, ([1, 2, 0, 4],), 16)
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
        self.loaded.append((len(objects), sorted(leases)))


class _Ready:
    def synchronize(self):
        pass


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
            LoadPlan("r1", [b"l1"], [(0, b"x" * 32, 1)]),
            LoadPlan("r2", [b"l2"], [(0, b"y" * 32, 2), (0, b"z" * 32, 3)]),
            LoadPlan("r3", fail=True),
        ]
    )
    w.start(step)
    assert rpc.loaded == [(3, [b"l1", b"l2"])]
    assert w.poll() == ({"r1", "r2", "r3"}, {"r3"})
    w.start(StepPlan(loads=[LoadPlan("r4", [b"l4"], [(0, b"w" * 32, 4)])]))
    assert w.poll() == ({"r4"}, {"r4"})
    # A load that never completes fails once it times out.
    states.append(_State(0, ready=False))
    w.start(StepPlan(loads=[LoadPlan("r5", [b"l5"], [(0, b"v" * 32, 5)])]))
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
                LoadPlan("r1", [b"l1"], [(0, b"x" * 32, 1), (0, b"y" * 32, 2)]),
                LoadPlan("r2", fail=True),  # nothing written: a failed receive
            ]
        )
    )
    assert w.poll() == ({"r1", "r2"}, {"r2"})
    assert w.block_errors() == {1, 2} and w.block_errors() == set()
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


def test_scheduler_refreshes_prefix_immediately_or_after_pending_saves():
    # Pure full model also sends refresh_prefix with keep_step_tokens=0.
    full_layout = _layout(FULL4)
    rpc_full = FakeRpc(set())
    sched_full = Scheduler(full_layout, rpc_full, "inst-full")
    req = Req("r1", 12, _hashes(3))
    sched_full.get_num_new_matched_tokens(req, 0)
    sched_full.request_finished("r1")
    assert len(rpc_full.refreshes) == 1
    inst, fgs, cgs, wgs, step = rpc_full.refreshes[0]
    assert (inst, len(fgs), len(cgs), len(wgs), step) == ("inst-full", 1, 0, 0, 0)
    assert len(fgs[0][1]) == 3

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
    inst, fgs, cgs, wgs, step = rpc_swa.refreshes[1]
    assert (inst, len(fgs), len(cgs), len(wgs)) == ("inst-swa", 1, 0, 1)
    assert step > 0 and wgs[0][3] == WIN.window_tokens

    # shutdown() drops any unsent pending refreshes cleanly.
    req3 = Req("r3", 16, _hashes(4))
    sched_swa.get_num_new_matched_tokens(req3, 0)
    sched_swa.plan_saves([("r3", 0, 16)], lambda _: [[1, 2, 3, 4], [5, 6, 7, 8]])
    sched_swa.request_finished("r3")
    sched_swa.shutdown()
    sched_swa.on_saved_through(1)
    assert len(rpc_swa.refreshes) == 2
