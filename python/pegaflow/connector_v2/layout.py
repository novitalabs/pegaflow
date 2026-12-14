"""vLLM ``KVCacheConfig`` -> RPC V2 namespaces, one per transferable cache group.

The scheduler and every worker build the same ``Layout`` from the same config,
so they agree on namespaces, kinds and block sizes without talking.

Duck-typed over vLLM objects (spec classes are matched by name) so the default
unit gate builds layouts from stubs without importing vLLM.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from . import semantics as sem


class Unsupported(RuntimeError):
    """The model's KV cache layout is outside what connector v2 handles."""


@dataclass(frozen=True)
class Parallel:
    """vLLM's TP x PCP grid of one instance, and DCP over it.

    Rank ``(t, p)`` is world rank ``p * tp_size + t`` (vLLM puts TP
    innermost). PCP replicates the KV cache; DCP shards it by token over
    groups that span PCP first, then TP.
    """

    tp_size: int = 1
    pcp_size: int = 1
    dcp_size: int = 1
    # CPU socket next to each world rank's GPU, given when the policy keeps a
    # copy per socket; empty: one copy of each part.
    sockets: tuple[int, ...] = ()

    @property
    def world_size(self) -> int:
        return self.tp_size * self.pcp_size

    def world_rank(self, tp_rank: int, pcp_rank: int = 0) -> int:
        return pcp_rank * self.tp_size + tp_rank

    def dcp_rank(self, world_rank: int) -> int:
        """vLLM's DCP rank of a world rank: its DCP groups are
        ``arange(world).view(pcp, tp).T.reshape(-1, dcp)``."""
        t, p = world_rank % self.tp_size, world_rank // self.tp_size
        return (t * self.pcp_size + p) % self.dcp_size


@dataclass(frozen=True)
class NsSpec:
    """One cache group stored as one RPC V2 namespace."""

    gid: int  # vLLM kv_cache_group index
    group: sem.Group
    hash_scale: int  # group block_size // vLLM hash_block_size
    layers: tuple[str, ...]
    namespace: bytes  # 32-byte digest
    page_bytes: int  # bytes per registered slot on one saving rank
    num_groups: int  # slot groups of an object: one per (part, socket)
    roles: tuple[tuple[int, bool], ...]  # (group, save) of each world rank

    # Physical spans of one compound slot, sorted by layer name on every rank.
    packed_spans: tuple[tuple[str, int], ...] = ()

    def keys(self, block_hashes: Sequence[bytes]) -> list[bytes]:
        """32-byte object prefixes of this group's blocks."""
        k = self.hash_scale
        return [_digest(h) for h in block_hashes[k - 1 :: k]]

    def role(self, rank: int) -> dict[str, Any]:
        """``NamespaceRole`` of world rank ``rank`` for ``register_context_v2``."""
        group, save = self.roles[rank]
        return {
            "namespace": self.namespace,
            "layer_names": list(self.layers),
            "slice_bytes": self.page_bytes,
            "num_groups": self.num_groups,
            "world_size": len(self.roles),
            "group": group,
            "save": save,
        }


@dataclass(frozen=True)
class Layout:
    namespaces: tuple[NsSpec, ...]  # full groups first

    @property
    def groups(self) -> list[sem.Group]:
        return [ns.group for ns in self.namespaces]

    def for_node(self, node: int, ranks_per_node: int) -> Layout:
        """Register just the slots held by this node, in local CUDA rank order.

        As v1, a node's namespace is the instance's plus its place among the
        nodes (``tp-shard-<node>-of-<nodes>``). Like the single-node digest it
        leaves out the parallel layout and where the copies sit, so the
        scheduler, which sees the GPUs of its own node only, names every
        node's namespaces as their workers do."""
        start = node * ranks_per_node
        namespaces = []
        for ns in self.namespaces:
            groups = [g for g, _ in ns.roles[start : start + ranks_per_node]]
            shard = f":tp-shard-{node}-of-{len(ns.roles) // ranks_per_node}".encode()
            namespaces.append(
                dataclasses.replace(
                    ns,
                    namespace=hashlib.sha256(ns.namespace + shard).digest(),
                    num_groups=len(set(groups)),
                    roles=_roles(groups, (0,) * ranks_per_node),
                )
            )
        return Layout(tuple(namespaces))


def full_attention_kv_heads(vllm_config: Any) -> int | None:
    """A model-wide head count is usable only when it also describes the draft and all layers."""
    counts = set()
    draft = getattr(vllm_config.speculative_config, "draft_model_config", None)
    for model in (vllm_config.model_config, draft):
        if model is None:
            continue
        counts.add(model.get_total_num_kv_heads())
        arch = getattr(model, "model_arch_config", None)
        for override in getattr(arch, "per_layer_overrides", None) or ():
            if "total_num_kv_heads" in override:
                counts.add(override["total_num_kv_heads"])
    return counts.pop() if len(counts) == 1 else None


def _content(spec: Any, par: Parallel, gid: int, kv_heads: int | None) -> tuple[int, ...]:
    """Per world rank, which part of a layer it holds: its head shard over TP
    and, for a DCP-sharded spec, its DCP rank. Ranks with equal values hold
    the same bytes. ``kv_heads``: the model's total KV heads; with fewer than
    TP, vLLM replicates each head on ``tp // kv_heads`` adjacent ranks. Used
    for full attention only: other attention layers (e.g. sliding windows)
    may have their own head count, so their ranks stay distinct, which is
    always correct at the cost of extra copies."""
    name = type(spec).__name__
    tp = par.tp_size
    if name == "MLAAttentionSpec":
        heads = 1
    elif name == "MambaSpec":
        heads = 1 if getattr(spec, "tp_replicated", False) else tp
    else:
        replicas = kv_heads if name in ("FullAttentionSpec", "AttentionSpec") else None
        heads = min(tp, getattr(spec, "max_tp_shards", None) or replicas or tp)
    if tp % heads:
        raise Unsupported(f"group {gid}: tp_size {tp} is not a multiple of {heads} shards")
    # vLLM's default: attention specs are DCP-sharded, Mamba states are not.
    dcp = par.dcp_size if getattr(spec, "dcp_sharded", name != "MambaSpec") else 1
    per_head = tp // heads
    return tuple(
        (r % tp) // per_head * dcp + (par.dcp_rank(r) if dcp > 1 else 0)
        for r in range(par.world_size)
    )


def _roles(content: Sequence[int], sockets: Sequence[int]) -> tuple[tuple[int, bool], ...]:
    """``(group, save)`` of each world rank: one slot group per (part, CPU
    socket), so a load reads a copy on its own socket; the lowest world rank
    of each group saves it."""
    keys = sorted({(c, s) for c, s in zip(content, sockets, strict=True)})
    group = {k: g for g, k in enumerate(keys)}
    seen: set[int] = set()
    out = []
    for c, s in zip(content, sockets, strict=True):
        g = group[(c, s)]
        out.append((g, g not in seen))
        seen.add(g)
    return tuple(out)


# Spec fields that follow the parallel layout (heads, state and page sizes
# per TP rank; tokens per DCP rank). The digest leaves them out so every
# TP/PCP/DCP layout of one model gets the same namespaces; the group's token
# span goes in through ``kind``. Model identity already fixes their values.
_PER_RANK = frozenset(
    {
        "block_size",
        "num_kv_heads",
        "num_head_slots",
        "num_heads",
        "page_size_bytes",
        "page_size_padded",
        "shapes",
    }
)


def _spec_doc(spec: Any) -> Any:
    """``spec`` as JSON-able data without its per-rank fields."""
    per_layer = getattr(spec, "kv_cache_specs", None)  # UniformTypeKVCacheSpecs
    if isinstance(per_layer, dict):
        return {name: _spec_doc(s) for name, s in sorted(per_layer.items())}
    fields = (
        {f.name: getattr(spec, f.name) for f in dataclasses.fields(spec)}
        if dataclasses.is_dataclass(spec)
        else dict(vars(spec))
    )
    return [type(spec).__name__, {k: v for k, v in fields.items() if k not in _PER_RANK}]


def _digest(h: bytes) -> bytes:
    return h if len(h) == 32 else hashlib.sha256(h).digest()


def _layer_specs(spec: Any, layer_names: Sequence[str]) -> list[Any]:
    per_layer = getattr(spec, "kv_cache_specs", None)  # UniformTypeKVCacheSpecs
    if per_layer is None:
        return [spec] * len(layer_names)
    return [per_layer[name] for name in layer_names]


def _kind(spec: Any, gid: int, dcp_size: int) -> sem.Group:
    name = type(spec).__name__
    # One vLLM block spans block_size tokens per DCP rank (resolve_dcp_kv_block_size).
    sharded = getattr(spec, "dcp_sharded", name != "MambaSpec")
    bt = int(spec.block_size) * (dcp_size if sharded else 1)
    if name in ("FullAttentionSpec", "MLAAttentionSpec"):
        if getattr(spec, "sliding_window", None) or getattr(spec, "attention_chunk_size", None):
            raise Unsupported(f"group {gid}: {name} with a window or chunk is not supported")
        if getattr(spec, "non_causal", False):
            raise Unsupported(f"group {gid}: non-causal attention is not prefix-reusable")
        return sem.Group(sem.FULL, bt)
    if name == "SlidingWindowSpec":
        extra = int(getattr(spec, "extra_retained_tokens", 0) or 0)
        return sem.Group(sem.WINDOW, bt, int(spec.sliding_window) - 1 + extra)
    if name == "MambaSpec":
        mode = getattr(spec, "mamba_cache_mode", None)
        if mode != "align":
            raise Unsupported(f"group {gid}: MambaSpec mamba_cache_mode={mode!r}, need 'align'")
        if getattr(spec, "num_speculative_blocks", 0):
            raise Unsupported(f"group {gid}: MambaSpec with speculative blocks")
        return sem.Group(sem.CHECKPOINT, bt)
    raise Unsupported(f"group {gid}: no connector v2 support for {name}")


def build_layout(
    kv_cache_config: Any,
    par: Parallel,
    identity: dict[str, Any],
    kv_heads: int | None = None,
) -> Layout:
    """Raises ``Unsupported`` for layouts connector v2 cannot store.
    ``kv_heads``: the model's total KV heads (``get_total_num_kv_heads``)."""
    hash_bs = getattr(kv_cache_config, "hash_block_size", None)
    gids = getattr(kv_cache_config, "prefix_cacheable_group_ids", None)
    if gids is None:
        gids = range(len(kv_cache_config.kv_cache_groups))
    # vLLM collapses UniformTypeKVCacheSpecs to one representative on the
    # scheduler. BLHNC tensor placement retains the actual per-layer page sizes.
    placed_pages = {
        name: tensor.layer_stride
        for tensor in getattr(kv_cache_config, "kv_cache_tensors", ())
        if getattr(kv_cache_config, "kv_cache_layout", None) == "BLHNC"
        for name in tensor.layers
    }
    found = []
    for gid in gids:
        kv_group = kv_cache_config.kv_cache_groups[gid]
        layers = tuple(kv_group.layer_names)
        # Since vLLM 0.35 the allocation policy is stored on KVCacheGroup,
        # independently of the per-layer physical representation.
        if not layers:
            continue
        manager = getattr(kv_group, "manager_config", None)
        if manager is None:
            spec = kv_group.kv_cache_spec
            specs = _layer_specs(spec, layers)
            groups = {_kind(s, gid, par.dcp_size) for s in specs}
            per_layer = getattr(spec, "kv_cache_specs", None)
            # Older schedulers retain only the first spec in this group.
            if placed_pages and per_layer:
                spec = next(iter(per_layer.values()))
        else:
            spec = kv_group
            per_layer = kv_group.kv_cache_specs
            specs = [per_layer[name] for name in layers]
            span = kv_group.block_size * (par.dcp_size if kv_group.dcp_sharded else 1)
            policy = manager.manager_cls.__name__
            if policy == "FullAttentionManager":
                groups = {sem.Group(sem.FULL, span)}
            elif policy in ("SlidingWindowManager", "DFlashSlidingWindowManager"):
                groups = {
                    sem.Group(
                        sem.WINDOW,
                        span,
                        kv_group.sliding_window_reach,
                        window_at_request_end=policy == "DFlashSlidingWindowManager",
                    )
                }
            elif policy == "MambaManager" and manager.params.enable_prefix_caching:
                groups = {sem.Group(sem.CHECKPOINT, span)}
            else:
                raise Unsupported(f"group {gid}: unsupported prefix cache manager {policy}")
        sizes = tuple(
            placed_pages.get(name, int(s.page_size_bytes))
            for name, s in zip(layers, specs, strict=True)
        )
        if per_layer and any(
            size != s.page_size_bytes for size, s in zip(sizes, specs, strict=True)
        ):
            raise Unsupported(f"group {gid}: BLHNC placement differs from per-layer page sizes")
        pages = set(sizes)
        model_heads = kv_heads if all(g.kind == sem.FULL for g in groups) else None
        contents = {_content(s, par, gid, model_heads) for s in specs}
        if len(groups) != 1 or len(contents) != 1:
            raise Unsupported(f"group {gid}: layers differ in kind or rank split")
        (group,), (content,) = groups, contents
        packed_spans = ()
        if len(pages) == 1:
            (page,) = pages
        else:
            # Register one RPC slot per rank. Its spans gather all physical
            # layers, which need not be contiguous or have the same stride.
            if not all(name in placed_pages for name in layers):
                raise Unsupported(f"group {gid}: mixed page sizes need BLHNC tensor placement")
            packed_spans = tuple(sorted(zip(layers, sizes, strict=True)))
            layers = (packed_spans[0][0],)
            page = sum(size for _, size in packed_spans)
        bt = group.block_tokens
        hbs = hash_bs or bt
        if bt % hbs:
            raise Unsupported(f"group {gid}: block_size {bt} is not a multiple of hash {hbs}")
        found.append((gid, _spec_doc(spec), layers, group, page, content, bt // hbs, packed_spans))
    sockets = par.sockets or (0,) * par.world_size
    out: list[NsSpec] = []
    for gid, spec_doc, layers, group, page, content, hash_scale, packed_spans in found:
        roles = _roles(content, sockets)
        # The collapsed scheduler spec and worker must identify the same bytes.
        doc = {
            **identity,
            "gid": gid,
            "spec": spec_doc,
            "kind": [group.kind, group.block_tokens, group.window_tokens],
            "kv_cache_layout": getattr(kv_cache_config, "kv_cache_layout", None),
        }
        if doc["kv_cache_layout"] == "BHLNC":
            # Old writers treated interleaved layer pages as contiguous.
            doc["page_format"] = "per-head-spans"
        if packed_spans:
            doc["packed_spans"] = packed_spans
        blob = json.dumps(doc, sort_keys=True, default=str).encode()
        out.append(
            NsSpec(
                gid=gid,
                group=group,
                hash_scale=hash_scale,
                layers=layers,
                namespace=hashlib.sha256(blob).digest(),
                page_bytes=page,
                num_groups=max(g for g, _ in roles) + 1,
                roles=roles,
                packed_spans=packed_spans,
            )
        )
    out.sort(key=lambda ns: ns.group.kind != sem.FULL)
    if not out or out[0].group.kind != sem.FULL:
        raise Unsupported("connector v2 needs a full-attention group to anchor prefix queries")
    return Layout(tuple(out))
