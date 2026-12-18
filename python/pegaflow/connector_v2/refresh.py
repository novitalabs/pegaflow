"""Turn a finished request into shard-independent page ranges for RefreshPrefix."""

from __future__ import annotations

from dataclasses import dataclass, field

from . import semantics as sem

PageKeys = list[tuple[int, bytes]]  # namespace index, prefix digest
RefreshCandidate = tuple[list[tuple[int, int]], int, int | None, bool]


@dataclass
class RefreshPlan:
    prefix: PageKeys
    members: PageKeys = field(default_factory=list)
    candidates: list[RefreshCandidate] = field(default_factory=list)
    prefix_position: int = 0
    demote: bool = False
    page_order: list[int] = field(default_factory=list)


def plan_refresh(
    groups: list[sem.Group], keys: list[list[bytes]], tokens: int, interval: int
) -> RefreshPlan:
    """Each point covers a prefix of the FULL table and a slice of each member sequence."""
    full = [i for i, g in enumerate(groups) if g.kind == sem.FULL]
    windows = [i for i, g in enumerate(groups) if g.kind == sem.WINDOW]
    checkpoints = [i for i, g in enumerate(groups) if g.kind == sem.CHECKPOINT]
    step = sem.step_of(groups)
    bound = sem.prefix_bound(groups, keys, tokens, tokens)
    if bound < step or not checkpoints and (not windows or not interval):
        # Without candidates, send only the desired recency order.
        if len(full) == 1 and not windows:
            return RefreshPlan([(full[0], k) for k in keys[full[0]]])
        pages = [
            ((b + 1) * groups[i].block_tokens, i, key)
            for i in reversed(windows + full)
            for b, key in enumerate(keys[i])
        ]
        pages.sort(key=lambda page: page[0])
        return RefreshPlan([(i, key) for _, i, key in pages])

    points = list(range(step, bound + 1, step))
    # Window-only layouts also keep the first complete window. It need
    # not be a joint boundary, so it may only precede a deeper tip.
    first = 0
    if not checkpoints:
        first = max(
            -(-groups[i].window_tokens // groups[i].block_tokens) * groups[i].block_tokens
            for i in windows
        )
        if first < points[-1] and first % step:
            points.insert(first // step, first)

    # Merging by start makes every prefix_end a single count even with
    # multiple FULL page widths. End order also covers fallback and gaps.
    pages = [
        (b * groups[i].block_tokens, i, key)
        for i in reversed(full)
        for b, key in enumerate(keys[i])
    ]
    if len(full) > 1:
        pages.sort(key=lambda page: page[0])
    plan = RefreshPlan(
        [(i, k) for _, i, k in pages], prefix_position=len(windows), demote=bool(interval)
    )
    ordered = bool(windows) or len(full) > 1
    if ordered:
        plan.page_order = [start + groups[i].block_tokens for start, i, _ in pages]
    for p in points:
        end = sum(-(-p // groups[i].block_tokens) for i in full)
        bucket = None
        if checkpoints:
            bucket = (p - 1) // interval if interval else None
        elif p == first or (p > first and p % interval == 0):
            bucket = p
        plan.candidates.append(([], end, bucket, p % step != 0))

    tails = []
    for i in windows + checkpoints:
        base = len(plan.members)
        group = groups[i]
        for p, (ranges, _, _, _) in zip(points, plan.candidates, strict=True):
            need = sem.needed(group, p, tokens)
            # A draft window can start beyond the current point.
            end = min(need.stop, len(keys[i]))
            ranges.append((base + min(need.start, end), base + end))
        plan.members.extend((i, k) for k in keys[i][:end])
        if ordered:
            plan.page_order.extend(b * group.block_tokens for b in range(1, end + 1))
        if group.kind == sem.WINDOW:
            tails.append((i, end))
    # These pages participate only in the fallback if no point is complete.
    for i, start in tails:
        plan.members.extend((i, k) for k in keys[i][start:])
        plan.page_order.extend(
            b * groups[i].block_tokens for b in range(start + 1, len(keys[i]) + 1)
        )
    return plan
