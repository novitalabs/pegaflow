"""Turn a finished request into shard-independent page ranges for RefreshPrefix."""

from __future__ import annotations

from dataclasses import dataclass, field

from . import semantics as sem

KeyGroup = tuple[int, list[bytes], int]  # namespace index, prefix digests, tokens per page
RefreshCandidate = tuple[list[tuple[int, int]], int, int | None]


@dataclass
class RefreshPlan:
    prefix_groups: list[KeyGroup]
    member_groups: list[KeyGroup]
    prefix_position: int
    candidates: list[RefreshCandidate] = field(default_factory=list)
    demote: bool = False


def plan_refresh(
    groups: list[sem.Group], keys: list[list[bytes]], tokens: int, interval: int
) -> RefreshPlan:
    """Each point covers a prefix of the FULL pages and a slice of each member group."""

    def by_kind(kind: str) -> list[KeyGroup]:
        return [(i, keys[i], g.block_tokens) for i, g in enumerate(groups) if g.kind == kind]

    full = by_kind(sem.FULL)
    windows = by_kind(sem.WINDOW)
    checkpoints = by_kind(sem.CHECKPOINT)
    plan = RefreshPlan(full, windows, len(windows))
    if not checkpoints and (not windows or not interval):
        return plan

    step = sem.step_of(groups)
    bound = sem.prefix_bound(groups, keys, tokens, tokens)
    points = list(range(step, bound + 1, step))
    if checkpoints:
        if not points:
            return plan
        plan.member_groups.extend(checkpoints)
    else:
        # Attention can resume at the first complete window even off a joint boundary.
        first = max(-(-groups[i].window_tokens // bt) * bt for i, _, bt in windows)
        if first <= bound and first % step:
            points.insert(first // step, first)

    plan.demote = bool(interval)
    for p in points:
        prefix_end = sum(-(-p // bt) for _, _, bt in full)
        keep_group = None
        if checkpoints:
            keep_group = (p - 1) // interval if interval else None
        elif p == first or (p > first and p % interval == 0):
            keep_group = p
        ranges = []
        base = 0
        for i, pages, _ in plan.member_groups:
            need = sem.needed(groups[i], p, tokens)
            # A draft window can start beyond the current point.
            end = min(need.stop, len(pages))
            ranges.append((base + min(need.start, end), base + end))
            base += len(pages)
        plan.candidates.append((ranges, prefix_end, keep_group))
    return plan
