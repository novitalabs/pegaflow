"""Coordinate RPC V2 object queries and their node-local leases across TP shards."""

from __future__ import annotations

import logging
import time
from collections.abc import Container, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any

from .layout import Layout, Unsupported

logger = logging.getLogger(__name__)

Lease = tuple[int, bytes]  # server index and its opaque lease


@dataclass
class _Ask:
    """One namespace query of a lookup; ``hits`` is None while Loading."""

    keys: list[bytes]
    prefix: bool
    query_id: str = ""
    hits: list[int] | None = None
    lease: Lease | None = None


@dataclass
class QueryState:
    # Per (node, namespace index, phase), the answer of the lookup in progress.
    asks: dict[tuple[int, int, int], _Ask] = field(default_factory=dict)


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


def require_registered(node: int, layout: Layout, rpc: Any, instance_id: str) -> None:
    """Fail unless the server of ``node`` holds every namespace of ``layout``.

    The ranks of a node derive their namespaces from the CPU sockets its GPUs
    sit on. A node unlike the scheduler's registers other namespaces, and
    every lookup on it would fail. Asks each namespace for a key no request
    has; a server that looks it up on SSD or peers is polled to the end (a
    second at most), so no query is left behind."""
    for ns in layout.namespaces:
        query_id = ""
        for _ in range(100):
            try:
                query_id, answer = rpc.query_object(
                    instance_id, [(ns.namespace, bytes(32))], True, query_id
                )
            except ValueError as e:
                raise Unsupported(
                    f"node {node} does not serve the namespace of cache group {ns.gid}; "
                    f"its GPUs may sit on other CPU sockets than the scheduler's node: {e}"
                ) from e
            if hasattr(answer, "num_hit_blocks"):
                break
            time.sleep(0.01)


class TpShardQueries:
    def __init__(self, servers: Sequence[tuple[Layout, Any]], instance_id: str):
        self._servers = servers
        self._instance_id = instance_id
        self._pool = ThreadPoolExecutor(len(servers)) if len(servers) > 1 else None

    def shutdown(self) -> None:
        if self._pool is not None:
            self._pool.shutdown()

    def query(
        self, rec: QueryState, i: int, keys: list[bytes], prefix: bool, phase: int = 0
    ) -> tuple[list[int], tuple[Lease, ...]]:
        if self._pool is None:
            hits, lease = self._query_node(rec, 0, i, keys, prefix, phase)
            return hits, (lease,) if lease else ()
        futures = [
            self._pool.submit(self._query_node, rec, node, i, keys, prefix, phase)
            for node in range(len(self._servers))
        ]
        # Finish every call before the scheduler retries or frees per-node leases.
        wait(futures)
        answers = []
        pending = QueryPass()
        for future in futures:
            with pending:
                answers.append(future.result())
        pending.wait()
        if prefix:
            common_hits = min((positions for positions, _ in answers), key=len)
        else:
            common = set(answers[0][0])
            for positions, _ in answers[1:]:
                common.intersection_update(positions)
            common_hits = sorted(common)

        leases = []
        for node, (positions, lease) in enumerate(answers):
            if prefix and len(positions) > len(common_hits):
                lease = self._narrow_prefix(node, i, rec.asks[node, i, phase], common_hits)
            if lease and common_hits:
                leases.append(lease)
        return common_hits, tuple(leases)

    def _narrow_prefix(self, node: int, i: int, ask: _Ask, common_hits: list[int]) -> Lease | None:
        # Keep the original pin until the exact replacement has been acquired.
        replacement = None
        common = len(common_hits)
        if common:
            layout, rpc = self._servers[node]
            ns = layout.namespaces[i].namespace
            _, answer = rpc.query_object(
                self._instance_id, [(ns, key) for key in ask.keys[:common]], True, ""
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

    def _query_node(
        self, rec: QueryState, node: int, i: int, keys: list[bytes], prefix: bool, phase: int
    ) -> tuple[list[int], Lease | None]:
        """Hit positions into ``keys`` and the lease; raises ``QueryLoading``.

        A kept answer for the same keys is reused. A query still loading for
        other keys is polled with its own keys first (the server answers
        positions of the keys it was asked), then discarded, as v1 drops a
        drifted probe.
        """
        ask = rec.asks.get((node, i, phase))
        if ask is not None and ask.hits is not None and (ask.keys, ask.prefix) != (keys, prefix):
            self.release([ask.lease] if ask.lease else [])
            ask = None
        if ask is None:
            ask = rec.asks[(node, i, phase)] = _Ask(list(keys), prefix)
        if ask.hits is None:
            layout, rpc = self._servers[node]
            ns = layout.namespaces[i].namespace
            ask.query_id, answer = rpc.query_object(
                self._instance_id,
                [(ns, k) for k in ask.keys],
                ask.prefix,
                ask.query_id,
            )
            if not hasattr(answer, "num_hit_blocks"):  # QueryLoading
                raise QueryLoading
            hits = (
                list(answer.hit_positions) if not ask.prefix else list(range(answer.num_hit_blocks))
            )
            if hits and not answer.lease:
                raise RuntimeError(f"namespace {i}: {len(hits)} hits without a lease")
            ask.hits, ask.lease = hits, ((node, answer.lease) if answer.lease else None)
        if (ask.keys, ask.prefix) != (keys, prefix):
            return self._query_node(rec, node, i, keys, prefix, phase)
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
