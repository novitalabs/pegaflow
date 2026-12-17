"""Coordinate RPC V2 object queries and their node-local leases across TP shards."""

from __future__ import annotations

import logging
from collections.abc import Container, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any

from .layout import Layout

logger = logging.getLogger(__name__)

QueryKeys = list[tuple[int, bytes]]
Candidates = list[list[tuple[int, int]]]
Lease = tuple[int, bytes]  # server index and its opaque lease


@dataclass
class _Ask:
    """One prefix or candidate query; ``hits`` is None while Loading."""

    keys: QueryKeys
    candidates: Candidates | None
    query_id: str = ""
    hits: list[int] | None = None
    lease: Lease | None = None


@dataclass
class QueryState:
    # Per (node, FULL namespace index, -1 for members or -2 for their realign
    # query), the answer of the lookup in progress.
    asks: dict[tuple[int, int], _Ask] = field(default_factory=dict)
    member_outcome: str | None = None
    # Where the prefix was planned to end when the members were asked ahead
    # of its fetch.
    early_top: int | None = None
    early_done: bool = False


class QueryLoading(Exception):
    """A namespace query is still fetching from SSD or peers.

    ``planned`` is the number of hits a prefix query should end with, once
    every server fetching for it has a plan.
    """

    def __init__(self, planned: int | None = None):
        super().__init__()
        self.planned = planned


class TpShardQueries:
    def __init__(self, servers: Sequence[tuple[Layout, Any]], instance_id: str):
        self._servers = servers
        self._instance_id = instance_id
        self._pool = ThreadPoolExecutor(len(servers)) if len(servers) > 1 else None

    def shutdown(self) -> None:
        if self._pool is not None:
            self._pool.shutdown()

    def query(
        self, rec: QueryState, keys: QueryKeys, candidates: Candidates | None = None
    ) -> tuple[list[int], tuple[Lease, ...]]:
        if self._pool is None:
            hits, lease = self._query_node(rec, 0, keys, candidates)
            return hits, (lease,) if lease else ()
        answers = self._ask(rec, range(len(self._servers)), keys, candidates)
        hits = [positions for positions, _ in answers]
        if candidates is None:
            common = min(hits, key=len)
            leases = []
            for node, (positions, lease) in enumerate(answers):
                if len(positions) > len(common):
                    i = keys[0][0]
                    lease = self._narrow_prefix(node, i, rec.asks[node, i], common)
                if lease and common:
                    leases.append(lease)
            return common, tuple(leases)
        if all(h == hits[0] for h in hits):
            rec.member_outcome = "same_hit" if hits[0] else "both_miss"
            common = hits[0]
        elif not all(hits):
            rec.member_outcome = "one_miss"
            common = []
        else:
            answers, common = self._realign(rec, keys, candidates, answers)
            rec.member_outcome = "realigned_hit" if common else "different_positive"
        leases = tuple(lease for _, lease in answers if lease and common)
        return common, leases

    def _narrow_prefix(self, node: int, i: int, ask: _Ask, common_hits: list[int]) -> Lease | None:
        # Keep the original pin until the exact replacement has been acquired.
        replacement = None
        common = len(common_hits)
        if common:
            layout, rpc = self._servers[node]
            ns = layout.namespaces[i].namespace
            _, answer = rpc.query_object(
                self._instance_id, [(ns, key) for _, key in ask.keys[:common]], True, ""
            )
            if getattr(answer, "num_hit_blocks", None) != common or not answer.lease:
                if lease := getattr(answer, "lease", None):
                    self.release([(node, lease)])
                raise RuntimeError(
                    f"TP shard {node} could not lease the common {common}-object prefix"
                )
            replacement = (node, answer.lease)
        if ask.lease:
            self.release([ask.lease])
        ask.hits, ask.lease = common_hits, replacement
        return replacement

    def _ask(
        self,
        rec: QueryState,
        nodes: Iterable[int],
        keys: QueryKeys,
        candidates: Candidates | None,
        realign: bool = False,
    ) -> list[tuple[list[int], Lease | None]]:
        assert self._pool is not None
        futures = [
            self._pool.submit(self._query_node, rec, node, keys, candidates, realign)
            for node in nodes
        ]
        wait(futures)
        # Every node is asked before the pass waits. A prefix ends where the
        # shortest node does, by its answer or its plan.
        answers = []
        plans: list[int | None] = []
        for future in futures:
            try:
                answers.append(future.result())
                plans.append(len(answers[-1][0]))
            except QueryLoading as fetch:
                plans.append(fetch.planned)
        if len(answers) < len(plans):
            planned = None if None in plans else min(p for p in plans if p is not None)
            raise QueryLoading(planned)
        return answers

    def _realign(
        self,
        rec: QueryState,
        keys: QueryKeys,
        candidates: Candidates,
        answers: list[tuple[list[int], Lease | None]],
    ) -> tuple[list[tuple[list[int], Lease | None]], list[int]]:
        """Ask the nodes that answered with other points for the leftmost one, once.

        Every node answers with its rightmost complete point, so no point right
        of the leftmost answer is complete on all of them.
        """
        column = max(positions[0] for positions, _ in answers)
        point_keys = [key for start, end in candidates[column] for key in keys[start:end]]
        others = [node for node, (positions, _) in enumerate(answers) if positions != [column]]
        if point_keys:
            again = self._ask(rec, others, point_keys, [[(0, len(point_keys))]], realign=True)
        else:
            again = [([0], None)] * len(others)  # the point needs none of these keys
        for node, answer in zip(others, again, strict=True):
            # The first answer pins a point that will not load.
            first = rec.asks[node, -1]
            if first.lease:
                self.release([first.lease])
                first.lease = None
            answers[node] = answer
        return answers, [column] if all(positions for positions, _ in again) else []

    def _query_node(
        self,
        rec: QueryState,
        node: int,
        keys: QueryKeys,
        candidates: Candidates | None,
        realign: bool = False,
    ) -> tuple[list[int], Lease | None]:
        slot = node, keys[0][0] if candidates is None else -1 - realign
        ask = rec.asks.get(slot)
        if ask and ask.hits is not None and (ask.keys, ask.candidates) != (keys, candidates):
            self.release([ask.lease] if ask.lease else [])
            ask = None
        if ask is None:
            ask = rec.asks[slot] = _Ask(keys, candidates)
        if ask.hits is None:
            layout, rpc = self._servers[node]
            node_keys = [(layout.namespaces[i].namespace, page) for i, page in ask.keys]
            ask.query_id, answer = rpc.query_object(
                self._instance_id, node_keys, ask.candidates is None, ask.query_id, ask.candidates
            )
            if not hasattr(answer, "num_hit_blocks"):
                same_request = (ask.keys, ask.candidates) == (keys, candidates)
                raise QueryLoading(answer.planned_hit_blocks if same_request else None)
            hits = (
                list(range(answer.num_hit_blocks))
                if ask.candidates is None
                else list(answer.hit_positions)
            )
            if answer.num_hit_blocks and not answer.lease:
                raise RuntimeError(f"TP shard {node} returned hits without a lease")
            ask.hits, ask.lease = hits, ((node, answer.lease) if answer.lease else None)
        if (ask.keys, ask.candidates) != (keys, candidates):
            return self._query_node(rec, node, keys, candidates, realign)
        return ask.hits, ask.lease

    def drop_asks(self, rec: QueryState, kept: Container[Lease] = ()) -> None:
        asks, rec.asks = rec.asks, {}
        rec.early_top = None
        rec.early_done = False
        rec.member_outcome = None
        self.release(a.lease for a in asks.values() if a.lease and a.lease not in kept)

    def release(self, leases: Iterable[Lease]) -> None:
        for node, lease in leases:
            try:
                self._servers[node][1].release(lease)
            except Exception:
                # Unreleased leases expire on the server.
                logger.warning("[PegaKVConnectorV2] lease release failed", exc_info=True)
