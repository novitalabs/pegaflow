"""Choices inside what the semantics allow, made once per model.

- Copies: a pure-attention model (full and MLA groups only) keeps one copy
  of each part, as v1 does. A hybrid model (any window or checkpoint group)
  keeps one per CPU socket, so a load reads a copy on its own socket.
- Transfer backend: as v1 ``resolve_transfer_backend``, the kernel for MLA
  models (many small slots, one launch beats one copy per slot) and direct
  copies for everything else; ``pegaflow.transfer_backend`` overrides.

Pure Python, so the default unit gate tests it without vLLM.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from . import semantics as sem

if TYPE_CHECKING:
    from .layout import Layout

TRANSFER_BACKENDS = ("direct", "kernel")
DEFAULT_EVICTION_ALPHA = 0.15


def parse_eviction_alpha(raw: object | None) -> float:
    """Parse ``eviction_alpha`` from env/config (`0` disables intermediate demotion)."""
    if raw is None:
        return DEFAULT_EVICTION_ALPHA
    if isinstance(raw, bool):
        raise ValueError(
            f"Unsupported pegaflow.eviction_alpha {raw!r}; expected non-negative float"
        )
    try:
        alpha = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Unsupported pegaflow.eviction_alpha {raw!r}; expected non-negative float"
        ) from exc
    if not math.isfinite(alpha) or alpha < 0.0:
        raise ValueError(f"Unsupported pegaflow.eviction_alpha {raw!r}; expected finite float >= 0")
    return alpha


def compute_keep_step_tokens(layout: Layout, alpha: float = DEFAULT_EVICTION_ALPHA) -> int:
    """Compute the fixed absolute token interval for retaining intermediate anchors.

    ``alpha`` is the target ratio of retained intermediate anchor bytes (checkpoints
    and/or SWA anchor windows) to full-attention KV bytes along a prefix:
      E = anchor_bytes / full_bytes_per_token
      keep_step_tokens = align(E / alpha, step_of(groups))

    Returns 0 for pure full-attention models or when ``alpha == 0`` (demotion off,
    right-to-left in-class refresh still active).
    """
    if alpha <= 0.0:
        return 0
    full_bytes_per_token = 0.0
    anchor_bytes = 0.0
    for ns in layout.namespaces:
        obj_bytes = ns.page_bytes * ns.num_groups * len(ns.layers)
        g = ns.group
        if g.kind == sem.FULL:
            full_bytes_per_token += obj_bytes / g.block_tokens
        elif g.kind == sem.CHECKPOINT:
            anchor_bytes += obj_bytes
        elif g.kind == sem.WINDOW:
            win_blocks = -(-g.window_tokens // g.block_tokens)
            anchor_bytes += obj_bytes * win_blocks
    if anchor_bytes <= 0.0 or full_bytes_per_token <= 0.0:
        return 0
    step_unit = sem.step_of(layout.groups)
    if step_unit <= 0:
        return 0
    max_u32 = (1 << 32) - 1
    raw_step = (anchor_bytes / full_bytes_per_token) / alpha
    if not math.isfinite(raw_step) or raw_step >= max_u32:
        return (max_u32 // step_unit) * step_unit or max_u32
    units = max(1, round(raw_step / step_unit))
    return min(units * step_unit, max_u32)


@dataclass(frozen=True)
class Policy:
    copy_per_socket: bool = False
    transfer_backend: str = "direct"
    eviction_alpha: float = DEFAULT_EVICTION_ALPHA

    @classmethod
    def of(
        cls,
        groups: Sequence[sem.Group],
        is_mla: bool,
        override: str | None = None,
        eviction_alpha: object | None = None,
    ) -> Policy:
        """``is_mla``: v1 ``detect_mla`` (the model config has ``kv_lora_rank``)."""
        backend = "kernel" if is_mla else "direct"
        if override is not None:
            backend = override.strip().lower()
            if backend not in TRANSFER_BACKENDS:
                raise ValueError(
                    f"Unsupported pegaflow.transfer_backend {override!r}; "
                    f"expected one of: {', '.join(TRANSFER_BACKENDS)}"
                )
        alpha = parse_eviction_alpha(eviction_alpha)
        hybrid = any(g.kind != sem.FULL for g in groups)
        return cls(copy_per_socket=hybrid, transfer_backend=backend, eviction_alpha=alpha)
