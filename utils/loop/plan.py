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
import json

VERSION = 1
ORDERS = ('group', 'each')
# What a pass of a block has that the block has not: the two factors of its LoRA on a matrix, its embedding.
ADDED = ('loop_down', 'loop_up', 'loop_pass')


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


@dataclasses.dataclass(frozen=True)
class Execution:
    block: int
    source: int
    until: int | None = None
    segment: int | None = None
    turn: int = 0
    turns: int = 1
    rank: int = 0
    # Whether a group of the original's blocks ends here: where the hidden states are compared with the original's.
    ends_group: bool = False

    @property
    def shared(self):
        return self.turns > 1

    @property
    def position(self):
        """The original block whose place in the network this is, for a model whose blocks read something by their number
        (Chroma's modulation, HiDream's text layers): with a LoRA of its own an execution starts as `source`, without one it
        is its block again."""
        return self.source if self.rank or not self.shared else self.block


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

    total, seen, executions = {}, {}, []
    for b, *_ in runs:
        total[b] = total.get(b, 0) + 1
    for b, source, until, index, rank, ends in runs:
        turn = seen.get(b, 0)
        seen[b] = turn + 1
        executions.append(Execution(block=keep[b], source=source, until=until, segment=index, turn=turn, turns=total[b],
                                    rank=rank if total[b] > 1 else 0, ends_group=bool(ends and until is not None)))
    return executions


class LoopPlan:
    """The executions of every stack of a model, and what the file of a looped model says about itself."""

    def __init__(self, model_type, counts, stacks, pass_embedding=False):
        self.model_type = model_type
        self.counts = dict(counts)      # stack name -> how many blocks the original has
        self.stacks = {name: list(executions) for name, executions in stacks.items()}
        self.pass_embedding = bool(pass_embedding)

    @property
    def loops(self):
        return any(e.shared for executions in self.stacks.values() for e in executions)

    def unique_blocks(self, name):
        return sorted({e.block for e in self.stacks[name]})

    def as_dict(self):
        return {'version': VERSION, 'model': self.model_type, 'pass_embedding': self.pass_embedding,
                'stacks': {name: {'blocks': self.counts[name],
                                  'executions': [dataclasses.asdict(e) for e in executions]}
                           for name, executions in self.stacks.items()}}

    def to_json(self):
        return json.dumps(self.as_dict(), separators=(',', ':'))

    @classmethod
    def from_dict(cls, data):
        if data.get('version') != VERSION:
            raise ValueError(f'this looped model was written in version {data.get("version")!r} of the format, and this code reads {VERSION}')
        return cls(data['model'], {n: s['blocks'] for n, s in data['stacks'].items()},
                   {n: [Execution(**e) for e in s['executions']] for n, s in data['stacks'].items()}, data['pass_embedding'])

    @classmethod
    def from_json(cls, text):
        return cls.from_dict(json.loads(text))

    def __eq__(self, other):
        return isinstance(other, LoopPlan) and self.as_dict() == other.as_dict()

    def differences(self, other):
        """What two plans disagree on, in words; empty when they run the same."""
        if self.model_type != other.model_type:
            return [f'the model type ({self.model_type} and {other.model_type})']
        out = []
        if self.pass_embedding != other.pass_embedding:
            out.append(f'pass_embedding ({self.pass_embedding} and {other.pass_embedding})')
        for name in sorted(set(self.stacks) | set(other.stacks)):
            mine, theirs = self.stacks.get(name), other.stacks.get(name)
            if mine != theirs or self.counts.get(name) != other.counts.get(name):
                out.append(f'the blocks of {name!r} ({describe_order(mine)} and {describe_order(theirs)})')
        return out

    def describe(self):
        lines = []
        for name, executions in self.stacks.items():
            unique = len(self.unique_blocks(name))
            lines.append(f'{name}: {self.counts[name]} blocks in the original, {unique} kept, {len(executions)} executions: '
                         f'{describe_order(executions)}')
        return lines


def holders_of(executions, own):
    """For every execution {name of a weight: the execution under whose number the file has it}. `own`: per execution, the names the
    file has under its number: a shared weight is there once, under the first pass that uses it."""
    first, first_plain, out = {}, {}, []
    for i, e in enumerate(executions):
        first.setdefault(e.block, i)
        if not e.rank:
            first_plain.setdefault(e.block, i)
        holders = {}
        if e.shared and e.rank:
            holders = {f'{name[:-len(".loop_down")]}.weight': first[e.block] for name in own[i] if name.endswith('.loop_down')}
        elif e.shared:
            for j in (first[e.block], first_plain[e.block]):
                holders.update({name: j for name in own[j] if not name.endswith(ADDED)})
        out.append({**holders, **{name: i for name in own[i]}})
    return out


def describe_order(executions):
    """'0, 1 x13 (rank 512), 14-33': the runs of a stack in short, by the original's block numbers."""
    if executions is None:
        return 'none'
    parts, i = [], 0
    while i < len(executions):
        e = executions[i]
        j = i
        while j + 1 < len(executions) and executions[j + 1].segment == e.segment:
            j += 1
        run = [x.block for x in executions[i:j + 1]]
        if e.segment is None:
            parts.append(_ranges(run))
        else:
            blocks = list(dict.fromkeys(run))
            times = len(run) // len(blocks)
            how = '' if len(blocks) == 1 else ' each' if times > 1 and run[0] == run[1] else ' as a group'
            parts.append(f'({_ranges(blocks)}) x{times}{how}' + (f' rank {e.rank}' if e.rank else ''))
        i = j + 1
    return ', '.join(parts)


def _ranges(numbers):
    out, i = [], 0
    while i < len(numbers):
        j = i
        while j + 1 < len(numbers) and numbers[j + 1] == numbers[j] + 1:
            j += 1
        out.append(str(numbers[i]) if i == j else f'{numbers[i]}-{numbers[j]}' if j > i + 1 else f'{numbers[i]}, {numbers[j]}')
        i = j + 1
    return ', '.join(out)
