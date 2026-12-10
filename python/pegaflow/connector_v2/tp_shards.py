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
    """One namespace query of a lookup; ``hits`` is None while Loading."""

    keys: QueryKeys
    candidates: Candidates | None
    query_id: str = ""
    hits: list[int] | None = None
    lease: Lease | None = None


@dataclass
class QueryState:
    # Per (node, FULL namespace index or -1 for members), the answer of the lookup in progress.
    asks: dict[tuple[int, int], _Ask] = field(default_factory=dict)
    member_outcome: str | None = None


class QueryLoading(Exception):
    """A namespace query is still fetching from SSD or peers."""


class QueryPass:
    """Asks every namespace of a lookup pass: ``with`` swallows ``QueryLoading``,
    ``wait`` raises it once the whole pass was asked."""

    loading = False

    def __enter__(self) -> None:
        return None

    def __exit__(self, kind: Any, exc: Any, tb: Any) -> bool:
        if kind is QueryLoading:
            self.loading = True
            return True
        return False

    def wait(self) -> None:
        if self.loading:
            raise QueryLoading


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
        futures = [
            self._pool.submit(self._query_node, rec, node, keys, candidates)
            for node in range(len(self._servers))
        ]
        wait(futures)
        answers = []
        pending = QueryPass()
        for future in futures:
            with pending:
                answers.append(future.result())
        pending.wait()
        hits = [positions for positions, _ in answers]
        if candidates is None:
            common = min(hits, key=len)
        else:
            same = all(h == hits[0] for h in hits)
            if same:
                rec.member_outcome = "same_hit" if hits[0] else "both_miss"
            else:
                rec.member_outcome = "different_positive" if all(hits) else "one_miss"
            common = hits[0] if same else []
        leases = tuple(lease for _, lease in answers if lease and common)
        return common, leases

    def _query_node(
        self, rec: QueryState, node: int, keys: QueryKeys, candidates: Candidates | None
    ) -> tuple[list[int], Lease | None]:
        slot = node, keys[0][0] if candidates is None else -1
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
                raise QueryLoading
            hits = (
                list(range(answer.num_hit_blocks))
                if candidates is None
                else list(answer.hit_positions)
            )
            if answer.num_hit_blocks and not answer.lease:
                raise RuntimeError(f"TP shard {node} returned hits without a lease")
            ask.hits, ask.lease = hits, ((node, answer.lease) if answer.lease else None)
        if (ask.keys, ask.candidates) != (keys, candidates):
            return self._query_node(rec, node, keys, candidates)
        return ask.hits, ask.lease

    def drop_asks(self, rec: QueryState, kept: Container[Lease] = ()) -> None:
        asks, rec.asks = rec.asks, {}
        self.release(a.lease for a in asks.values() if a.lease and a.lease not in kept)

    def release(self, leases: Iterable[Lease]) -> None:
        for node, lease in leases:
            try:
                self._servers[node][1].release(lease)
            except Exception:
                # Unreleased leases expire on the server.
                logger.warning("[PegaKVConnectorV2] lease release failed", exc_info=True)
