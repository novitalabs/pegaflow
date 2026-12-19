"""vLLM scheduler-side connector for RPC V2.

Query FULL first, then all window and checkpoint groups at aligned candidate
endpoints. Each server leases one complete endpoint. Only a common endpoint
can be loaded by all tensor-parallel shards. While a FULL fetch runs, the
second query is sent ahead, at the end the server planned for the fetch.

Loads are asynchronous. An invalid destination block fails the receive
and vLLM applies its ``kv_load_failure_policy``. Under ``recompute`` the
request never loads again.

Saves: every block a step completes is pinned in vLLM's block pool from the
step that plans it until every worker reports that step saved
(``on_saved_through``), so vLLM never reuses a block a save still reads. That
also covers preemption, where v1 waits for the request's saves in
``handle_preemptions``.

Stats: a lookup that waited on Loading is one prefetch, as in v1
(``take_stats``).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Container, Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from itertools import chain
from typing import Any

from . import semantics as sem
from .layout import Layout
from .policy import DEFAULT_EVICTION_ALPHA, compute_keep_step_tokens
from .refresh import plan_refresh
from .tp_shards import Lease, QueryLoading, QueryState, TpShardQueries

logger = logging.getLogger(__name__)

# Bounded pending refresh queue waiting for in-flight saves to seal.
_MAX_PENDING_REFRESHES = 256
_RefreshPayload = tuple[list[list[bytes]], int]  # complete keys per namespace, request tokens


@dataclass
class LoadPlan:
    """One request's load, run by every worker.

    ``blocks``: (namespace index, object prefix, GPU block id).
    ``fail``: report the request as a failed receive without loading.
    """

    req_id: str
    leases: list[Lease] = field(default_factory=list)
    blocks: list[tuple[int, bytes, int]] = field(default_factory=list)
    fail: bool = False


@dataclass
class StepPlan:
    loads: list[LoadPlan] = field(default_factory=list)
    # (namespace index, object prefix, GPU block id)
    saves: list[tuple[int, bytes, int]] = field(default_factory=list)
    step: int = -1


@dataclass
class _Hit:
    p: int
    local: int
    present: list[frozenset[int]]  # per namespace, local blocks included
    keys: list[list[bytes]]  # per namespace
    leases: dict[int, tuple[Lease, ...]]  # namespace index -> lease
    n_tokens: int


@dataclass
class _Req:
    request: Any
    queries: QueryState = field(default_factory=QueryState)
    hit: _Hit | None = None
    saved_upto: int | None = None
    last_save_step: int | None = None  # plan step of this request's latest save
    junction: int = 0  # where the stored full-attention prefix ends
    member_reported: bool = False
    no_load: bool = False  # a load failed: if vLLM recomputes, never load again
    loading: frozenset[int] = frozenset()  # GPU blocks of the load in flight


class Scheduler:
    def __init__(
        self,
        layout: Layout,
        rpc: Any,
        instance_id: str,
        peers: Sequence[tuple[Layout, Any]] = (),
        *,
        eviction_alpha: float = DEFAULT_EVICTION_ALPHA,
    ):
        self._layout = layout
        self._shards = TpShardQueries(((layout, rpc), *peers), instance_id)
        self._reqs: dict[str, _Req] = {}
        self._plan = StepPlan()
        self._steps = 0
        self._pin: Callable[[list[int]], Any] | None = None
        self._unpin: Callable[[Any], None] | None = None
        self._pins: dict[int, tuple[Any, int]] = {}  # plan step -> (pin token, blocks)
        self._pending_refreshes: dict[int, list[_RefreshPayload]] = {}
        self._pending_refresh_count = 0
        self._dropped_refreshes = 0
        self._reported_pinned: int | None = None
        self._resume_step = sem.step_of(layout.groups)
        self._has_checkpoint = any(ns.group.kind == sem.CHECKPOINT for ns in layout.namespaces)
        # Resume points coarser than a checkpoint group's pages (DCP widens
        # the attention pages): see ``_hint_junction``.
        self._hint_last_resume = any(
            g.kind == sem.CHECKPOINT and g.block_tokens < self._resume_step for g in layout.groups
        )
        self._keep_step_tokens = compute_keep_step_tokens(layout, eviction_alpha)
        self._prefetching: dict[str, float] = {}  # req id -> first Loading answer
        self._stats: dict[str, Any] = {}
        logger.info(
            "[PegaKVConnectorV2] prefix refresh: eviction_alpha=%s keep_step_tokens=%d",
            eviction_alpha,
            self._keep_step_tokens,
        )

    # ------------------------------------------------------------------ hits
    def _rec(self, request: Any) -> _Req:
        rec = self._reqs.get(request.request_id)
        if rec is None:
            rec = self._reqs[request.request_id] = _Req(request)
        return rec

    def get_num_new_matched_tokens(self, request: Any, local: int) -> tuple[int | None, bool]:
        rec = self._rec(request)
        hit = rec.hit
        # vLLM asks again while the request waits for blocks: reuse the leased
        # hit as long as the request has not moved, instead of querying again.
        if hit is not None and hit.local == local and hit.n_tokens == request.num_tokens:
            return hit.p - local, True
        self._drop_hit(rec)
        if rec.no_load or getattr(request, "skip_reading_prefix_cache", False):
            return 0, False
        try:
            hit = self._lookup(rec, local)
        except QueryLoading:
            self._prefetching.setdefault(request.request_id, time.perf_counter())
            return None, False
        except Exception:
            logger.warning(
                "[PegaKVConnectorV2] lookup failed req=%s", request.request_id, exc_info=True
            )
            self._prefetching.pop(request.request_id, None)  # cancelled, as v1
            hit = None
        # The lookup is over: release every answer the hit does not keep.
        kept = set(chain.from_iterable(hit.leases.values())) if hit is not None else set()
        self._shards.drop_asks(rec.queries, kept)
        self._hint_junction(request, hit.p if hit is not None else local, rec.junction)
        since = self._prefetching.pop(request.request_id, None)
        if since is not None:
            blocks = sum(map(len, (self._wanted(hit, hit.p) or {}).values())) if hit else 0
            self._stats.setdefault("prefetch_duration", []).append(
                (time.perf_counter() - since) * 1000
            )
            self._stats.setdefault("prefetch_blocks", []).append(blocks)
        if hit is None:
            return 0, False
        rec.hit = hit
        return hit.p - local, True

    def _lookup(self, rec: _Req, local: int) -> _Hit | None:
        request = rec.request
        layout = self._layout
        nss = layout.namespaces
        groups = layout.groups
        n_tokens = request.num_tokens
        rec.junction = 0
        # vLLM computes at least the last prompt token: blocks past it are never
        # needed. Without a checkpoint the block holding it loads too (as v1)
        # and vLLM recomputes the token over it.
        cap = max(n_tokens - 1, 0)
        keys = []
        for ns in nss:
            bt = ns.group.block_tokens
            n = cap // bt if self._has_checkpoint else -(-cap // bt)
            keys.append(ns.keys(request.block_hashes)[:n])
        top = sem.prefix_bound(groups, keys, cap, n_tokens)
        if self._has_checkpoint:
            top -= top % self._resume_step
        if top <= local:
            return None  # even a store holding everything cannot beat vLLM

        leases: dict[int, tuple[Lease, ...]] = {}
        present: list[frozenset[int]] = [frozenset()] * len(nss)
        members = [i for i, ns in enumerate(nss) if ns.group.kind != sem.FULL]
        # The shortest FULL result or plan bounds the recovery point. A
        # pending fetch without a plan cannot yet promise any external pages.
        loading = False
        queries = rec.queries
        for i, group in enumerate(groups):
            if group.kind != sem.FULL:
                continue
            start = local // group.block_tokens
            blocks = 0
            if start < len(keys[i]):
                try:
                    hits, lease = self._shards.query(queries, [(i, k) for k in keys[i][start:]])
                    blocks = len(hits)
                    if lease:
                        leases[i] = lease
                except QueryLoading as fetch:
                    loading = True
                    blocks = fetch.planned or 0
            top = min(top, (start + blocks) * group.block_tokens)
            if not loading:
                present[i] = frozenset(range(start + blocks))
        if loading:
            if self._has_checkpoint:
                top -= top % self._resume_step
            if members and queries.early_top is None and top > local:
                queries.early_top = top
                self._count("early_member_query_count")
            if queries.early_top is not None and not queries.early_done:
                with suppress(QueryLoading):
                    self._ask_members(rec, keys, queries.early_top, local)
                    # Avoid rebuilding the range table on every remaining FULL poll.
                    queries.early_done = True
            raise QueryLoading
        if self._has_checkpoint:
            rec.junction = top
        if top <= local:
            return None
        p = top
        if members:
            # Reuse an early lease only within the completed FULL prefix.
            asked, point = queries.early_top, None
            if asked is not None:
                point = self._ask_members(rec, keys, asked, local)
                if point is not None and point[0] > top:
                    self._count("early_member_requery_count")
                    asked = None
            if asked is None or (point is None and asked < top):
                # A retry can itself return Loading. Poll only that query from now on.
                queries.early_top = None
                queries.member_outcome = None
                point = self._ask_members(rec, keys, top, local)
            if queries.member_outcome and not rec.member_reported:
                logger.info(
                    "Cross-node member query req=%s outcome=%s",
                    request.request_id,
                    queries.member_outcome,
                )
                rec.member_reported = True
            if point is None:
                return None
            p, lease = point
            for i in members:
                on_gpu = local // groups[i].block_tokens
                need = sem.needed(groups[i], p, n_tokens)
                if need and need.stop > on_gpu:
                    leases[i] = lease
                present[i] = frozenset(range(on_gpu)).union(need)

        hit = _Hit(p, local, present, keys, leases, n_tokens)
        if not self._wanted(hit, p):
            return None
        return hit

    def _ask_members(
        self, rec: _Req, keys: list[list[bytes]], top: int, local: int
    ) -> tuple[int, tuple[Lease, ...]] | None:
        """Lease the rightmost recovery point in ``(local, top]`` whose member
        pages are all stored: the point and its lease, or None."""
        groups = self._layout.groups
        n_tokens = rec.request.num_tokens
        points = [p for p in sem.candidates(groups, top, n_tokens) if p > local]
        if not points:
            return None
        # Each group appends its pages once. Neighboring candidates can
        # share sliding-window pages through ranges into the same key table.
        member_keys = []
        candidates: list[list[tuple[int, int]]] = [[] for _ in points]
        for i, group in enumerate(groups):
            if group.kind == sem.FULL:
                continue
            on_gpu = local // group.block_tokens
            through = on_gpu
            for column in reversed(range(len(points))):
                need = sem.needed(group, points[column], n_tokens)
                start = max(need.start, on_gpu)
                stop = max(need.stop, start)
                member_keys.extend((i, k) for k in keys[i][max(through, start) : stop])
                if stop > start:
                    end = len(member_keys)
                    candidates[column].append((end - (stop - start), end))
                through = stop
        hits, lease = self._shards.query(rec.queries, member_keys, candidates)
        if not hits:
            return None
        (column,) = hits
        return points[column], lease

    def _count(self, stat: str) -> None:
        self._stats[stat] = self._stats.get(stat, 0) + 1

    def _hint_junction(self, request: Any, resumable: int, junction: int) -> None:
        """As v1: when the stored full-attention prefix runs past the resume
        point, ask vLLM to end a prefill chunk at its end
        (``Request.shared_prefix_boundary``). vLLM then commits the checkpoint
        state there and offers it for saving, so the next request sharing the
        prefix resumes from its end instead of an earlier checkpoint.

        vLLM keeps the state near the end of a prompt on a checkpoint page of
        its own choice. Where resume points are coarser than those pages, that
        state is rarely on one, so a request with no stored prefix to mark asks
        for its own last resume point: its next turn resumes there."""
        if not hasattr(request, "shared_prefix_boundary"):
            return
        n_tokens = request.num_tokens
        if self._hint_last_resume and not resumable < junction < n_tokens:
            junction = (n_tokens - 1) // self._resume_step * self._resume_step
        if resumable < junction < n_tokens and junction > request.shared_prefix_boundary:
            request.shared_prefix_boundary = junction

    def _wanted(self, hit: _Hit, p: int) -> dict[int, list[int]] | None:
        """Blocks to load per namespace for a hit at ``p``; None if not backed."""
        out: dict[int, list[int]] = {}
        for i, ns in enumerate(self._layout.namespaces):
            need = sem.needed(ns.group, p, hit.n_tokens)
            if not hit.present[i].issuperset(need):
                return None
            blocks = [b for b in need if b * ns.group.block_tokens >= hit.local]
            if blocks:
                if i not in hit.leases:
                    return None
                out[i] = blocks
        return out or None

    def get_loaded_group_ids(self, req_id: str) -> tuple[int, ...]:
        """vLLM groups the pending hit writes into (vLLM skips zeroing them)."""
        rec = self._reqs.get(req_id)
        if rec is None or rec.hit is None:
            return ()
        wanted = self._wanted(rec.hit, rec.hit.p) or {}
        return tuple(sorted(self._layout.namespaces[i].gid for i in wanted))

    def update_state_after_alloc(
        self, request: Any, block_ids: Sequence[Sequence[int]], num_external: int
    ) -> None:
        rec = self._reqs.get(request.request_id)
        if rec is None or rec.hit is None:
            return
        hit, rec.hit = rec.hit, None
        if num_external == 0:
            self._shards.release(set(chain.from_iterable(hit.leases.values())))
            return
        plan = LoadPlan(request.request_id)
        p = hit.local + num_external
        # A checkpoint lease covers exactly the selected boundary.
        wanted = self._wanted(hit, p) if not self._has_checkpoint or p == hit.p else None
        if wanted is not None:
            for i, blocks in wanted.items():
                gpu = block_ids[self._layout.namespaces[i].gid]
                for b in blocks:
                    if b >= len(gpu) or gpu[b] == 0:  # 0 is vLLM's null block
                        wanted = None
                        break
                    plan.blocks.append((i, hit.keys[i][b], gpu[b]))
                if wanted is None:
                    break
        if wanted is None:
            logger.warning(
                "[PegaKVConnectorV2] req=%s cannot load %d external tokens: load failed",
                request.request_id,
                num_external,
            )
            plan.fail, plan.blocks = True, []
            rec.no_load = True
            self._shards.release(set(chain.from_iterable(hit.leases.values())))
        else:
            keep = {lease for i in wanted for lease in hit.leases[i]}
            self._shards.release(set(chain.from_iterable(hit.leases.values())) - keep)
            plan.leases = sorted(keep)
            rec.saved_upto = p  # the loaded prefix is in the store already
            rec.loading = frozenset(gpu for _, _, gpu in plan.blocks)
        self._plan.loads.append(plan)

    def on_loads_done(
        self, finished: Iterable[str], failed: Iterable[str], bad_blocks: Container[int] = ()
    ) -> None:
        """Requests whose load failed, as a receive or by a GPU block in
        ``bad_blocks``, never load again if vLLM recomputes them."""
        failed = set(failed)
        for rec in self._reqs.values():
            if rec.loading and any(b in bad_blocks for b in rec.loading):
                rec.no_load = True
        for req_id in set(finished) | failed:
            rec = self._reqs.get(req_id)
            if rec is not None:
                rec.loading = frozenset()
                rec.no_load |= req_id in failed

    # ----------------------------------------------------------------- saves
    def bind_pins(self, pin: Callable[[list[int]], Any], unpin: Callable[[Any], None]) -> None:
        self._pin, self._unpin = pin, unpin

    def plan_saves(
        self,
        scheduled: Iterable[tuple[str, int, int]],
        block_ids_of: Callable[[str], Sequence[Sequence[int]] | None],
        offers: Mapping[str, Sequence[tuple[int, int, int]]] | None = None,
    ) -> None:
        """``scheduled``: (req_id, num_computed_before, num_scheduled_tokens).
        ``offers``: req_id -> [(gid, GPU block id, boundary tokens)] of
        checkpoint states vLLM hands out (``boundary_state_offloads``)."""
        step = self._steps
        self._steps += 1
        self._plan.step = step
        if self._pin is None:
            return  # no block pool bound: saves would be unsafe
        nss = self._layout.namespaces
        saves: list[tuple[int, bytes, int]] = []
        for req_id, computed, n_sched in scheduled:
            rec = self._reqs.get(req_id)
            if rec is None or n_sched <= 0:
                continue
            request = rec.request
            before = computed if rec.saved_upto is None else min(computed, rec.saved_upto)
            # Only tokens vLLM knows have hashes (no drafts, no unsampled ones).
            after = min(computed + n_sched, request.num_tokens)
            if after <= before:
                continue
            ranges = [
                (i, sem.saveable(ns.group, before, after))
                for i, ns in enumerate(nss)
                if ns.group.kind in (sem.FULL, sem.WINDOW)
            ]
            if any(r for _, r in ranges):
                block_ids = block_ids_of(req_id)
                if block_ids is None:
                    rec.saved_upto = before  # offered again next step
                    continue
                before_len = len(saves)
                for i, blocks in ranges:
                    keys = nss[i].keys(request.block_hashes)
                    gpu = block_ids[nss[i].gid]
                    saves.extend(
                        (i, keys[b], gpu[b])
                        for b in blocks
                        if b < len(keys) and b < len(gpu) and gpu[b] != 0
                    )
                if len(saves) > before_len:
                    rec.last_save_step = step
            rec.saved_upto = after
        by_gid = {ns.gid: i for i, ns in enumerate(nss) if ns.group.kind == sem.CHECKPOINT}
        for req_id, states in (offers or {}).items():
            rec = self._reqs.get(req_id)
            if rec is None or not by_gid:
                continue
            for gid, block_id, boundary in states:
                i = by_gid.get(gid)
                if i is None or block_id == 0 or boundary <= 0 or boundary % self._resume_step:
                    continue
                bt = nss[i].group.block_tokens
                keys = nss[i].keys(rec.request.block_hashes)
                b = boundary // bt - 1
                if b < len(keys):
                    saves.append((i, keys[b], block_id))
                    rec.last_save_step = step
        if saves:
            self._pins[step] = (self._pin([block_id for _, _, block_id in saves]), len(saves))
            self._plan.saves = saves

    def on_saved_through(self, step: int) -> None:
        """Every worker finished the saves of plans up to ``step``: unpin them."""
        for s in [s for s in self._pins if s <= step]:
            assert self._unpin is not None
            self._unpin(self._pins.pop(s)[0])
            for keys, tokens in self._pending_refreshes.pop(s, ()):
                self._pending_refresh_count -= 1
                self._refresh(keys, tokens)

    def has_pending_saves(self) -> bool:
        return bool(self._pins)

    def take_plan(self) -> StepPlan:
        plan, self._plan = self._plan, StepPlan()
        return plan

    # ------------------------------------------------------------- lifecycle
    def request_finished(self, req_id: str) -> None:
        rec = self._reqs.pop(req_id, None)
        self._prefetching.pop(req_id, None)
        if rec is not None:
            self._drop_hit(rec)
            self._shards.drop_asks(rec.queries)
            self._schedule_refresh(rec)

    def _schedule_refresh(self, rec: _Req) -> None:
        step = rec.last_save_step
        if step in self._pins and self._pending_refresh_count >= _MAX_PENDING_REFRESHES:
            self._dropped_refreshes += 1
            dropped = self._dropped_refreshes
            if dropped & (dropped - 1) == 0:
                logger.warning(
                    "[PegaKVConnectorV2] pending refresh queue full, dropped %d hints total",
                    dropped,
                )
            return
        request = rec.request
        tokens = request.num_tokens
        # Keep empty groups: even a group with zero complete pages bounds recovery.
        keys = [
            ns.keys(request.block_hashes)[: tokens // ns.group.block_tokens]
            for ns in self._layout.namespaces
        ]
        if not any(keys):
            return
        if step is not None and step in self._pins:
            self._pending_refreshes.setdefault(step, []).append((keys, tokens))
            self._pending_refresh_count += 1
        else:
            self._refresh(keys, tokens)

    def _refresh(self, keys: list[list[bytes]], tokens: int) -> None:
        plan = plan_refresh(self._layout.groups, keys, tokens, self._keep_step_tokens)
        if any(pages for _, pages, _ in plan.prefix_groups + plan.member_groups):
            self._shards.refresh_prefix(plan)

    def take_stats(self) -> dict[str, Any]:
        """Stats since the last call, as ``PegaKVConnectorStats`` data."""
        stats, self._stats = self._stats, {}
        if self._prefetching:
            stats["pending_prefetches"] = len(self._prefetching)
        # GPU blocks held for unfinished saves. Reported on change only, so
        # the drop to 0 reaches the gauge too.
        pinned = sum(n for _, n in self._pins.values())
        if pinned != self._reported_pinned:
            stats["pinned_save_blocks"] = self._reported_pinned = pinned
        return stats

    def shutdown(self) -> None:
        for rec in self._reqs.values():
            self._drop_hit(rec)
            self._shards.drop_asks(rec.queries)
        self._pending_refreshes.clear()
        self._pending_refresh_count = 0
        self._shards.release(lease for lp in self._plan.loads for lease in lp.leases)
        self._plan.loads.clear()
        self._shards.shutdown()

    def _drop_hit(self, rec: _Req) -> None:
        if rec.hit is not None:
            hit, rec.hit = rec.hit, None
            self._shards.release(set(chain.from_iterable(hit.leases.values())))
