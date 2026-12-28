"""What a looped model runs: which of the original's blocks it keeps, which of them run several times and in what order.

A looped model executes a list of blocks in which several entries share their large matrices. For every stack of blocks of
a model (most have one, the two-stream models have 'double' and 'single') the plan is that list, one Execution an entry:

    block    the original block whose place the weights take: executions with the same `block` share them
    source   the first original block the execution stands for
    until    the last one, or None where the next execution still stands for the same block (more passes than blocks)
    segment  the entry of [loop] segments it comes from, None for a block that runs once outside of them
    turn     the how-manieth execution of its block this is, from 0
    turns    how often its block runs in all
    rank     the rank of its own LoRA on the shared matrices; 0: it has none

`keep` numbers the original's blocks, `segments` number the kept ones, both from 0 and with both ends included. A segment
stands for the original's blocks from its first kept block up to the next kept block after it, dropped ones included, and its
executions divide them evenly in order. So `keep = [0, 1, 14, ..., 33]` with `{blocks = 1, times = 13}` is one block that runs
13 times in place of blocks 1 to 13.

Free of training-stack imports.
"""

import dataclasses

from tools.comfyui_looped.looped import (  # noqa: F401
    ADDED,
    VERSION,
    Execution,
    LoopPlan,
    describe_order,
    holders_of,
)

ORDERS = ('group', 'each')


@dataclasses.dataclass(frozen=True)
class Segment:
    first: int              # among the kept blocks
    last: int               # included
    times: int
    rank: int = 0
    order: str = 'group'    # 'group': 2 3 4 2 3 4; 'each': 2 2 3 3 4 4
    stack: str | None = None

    @property
    def blocks(self):
        """The kept blocks in the order they run."""
        run = list(range(self.first, self.last + 1))
        if self.order == 'each':
            return [b for b in run for _ in range(self.times)]
        return run * self.times


def stack_executions(count, keep, segments, name=''):
    """The executions of one stack of `count` blocks. `segments`: (index in the config, Segment) pairs."""
    where = f' of stack {name!r}' if name else ''
    keep = list(range(count)) if keep is None else list(keep)
    if not keep:
        raise ValueError(f'[loop] keep{where} is empty: at least one block has to stay')
    if keep != sorted(set(keep)):
        raise ValueError(f'[loop] keep{where} has to list each block once, in increasing order, got {keep}')
    if keep[0] < 0 or keep[-1] >= count:
        raise ValueError(f'[loop] keep{where} names block {keep[0] if keep[0] < 0 else keep[-1]}, and the model has blocks 0 to {count - 1}')
    segments = sorted(segments, key=lambda s: (s[1].first, s[1].last))
    for _, s in segments:
        if s.last >= len(keep):
            raise ValueError(f'[loop] segment blocks = [{s.first}, {s.last}]{where} goes past the last kept block: '
                             f'{len(keep)} are kept, numbered 0 to {len(keep) - 1}')
    for (_, a), (_, b) in zip(segments, segments[1:]):
        if b.first <= a.first or b.last <= a.last:
            raise ValueError(f'[loop] segments [{a.first}, {a.last}] and [{b.first}, {b.last}]{where}: one lies inside the other. '
                             'Segments may share blocks at their ends ([2, 4] and [4, 6]), and each has to start and end after the '
                             'one before it.')

    def end(k):
        """The last original block the kept block k stands for."""
        return (keep[k + 1] if k + 1 < len(keep) else count) - 1

    # The original's blocks each segment stands for. Two that overlap divide the common ones.
    spans = [[keep[s.first], end(s.last)] for _, s in segments]
    for i in range(len(segments) - 1):
        lo, hi = spans[i + 1][0], spans[i][1]
        if lo <= hi:
            if lo == hi:
                continue    # one block in both: each has it
            middle = lo + (hi - lo + 1) // 2
            spans[i][1], spans[i + 1][0] = middle - 1, middle

    runs = []   # (kept block, source, until, segment index, rank, ends_group)
    k = 0
    for (index, s), (start, stop) in zip(segments, spans):
        while k < s.first:
            runs.append((k, keep[k], end(k), None, 0, end(k) > keep[k]))
            k += 1
        order, length = s.blocks, stop - start + 1
        for j, b in enumerate(order):
            source = start + j * length // len(order)
            until = start + (j + 1) * length // len(order) - 1
            last_of_group = (j + 1 == len(order)) if s.order == 'group' else (j + 1) % s.times == 0
            runs.append((b, source, until if until >= source else None, index, s.rank, last_of_group))
        k = max(k, s.last + 1)
    while k < len(keep):
        runs.append((k, keep[k], end(k), None, 0, end(k) > keep[k]))
        k += 1

    # Two segments with a block in common can both end a group at it: the later pass is the one that has to have the original's states.
    ending = {until: j for j, (*_, until, _, _, ends) in enumerate(runs) if ends and until is not None}
    total, seen, executions = {}, {}, []
    for b, *_ in runs:
        total[b] = total.get(b, 0) + 1
    for j, (b, source, until, index, rank, _) in enumerate(runs):
        turn = seen.get(b, 0)
        seen[b] = turn + 1
        executions.append(Execution(block=keep[b], source=source, until=until, segment=index, turn=turn, turns=total[b],
                                    rank=rank if total[b] > 1 else 0, ends_group=until is not None and ending.get(until) == j))
    return executions


