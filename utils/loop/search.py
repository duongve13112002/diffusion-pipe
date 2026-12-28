"""Which blocks to loop, from what single segments cost (utils/loop/measure.py): segments that do not touch each other's blocks are put
together, and the errors of their outputs are added. That sum is a guess; the plans that come out are measured as a whole."""

import dataclasses
import json

import toml


@dataclasses.dataclass(frozen=True)
class Choice:
    """Blocks [first, first + length) of the original in one segment: `size` kept blocks run `times` times each."""
    stack: str
    first: int
    size: int
    times: int
    rank: int
    error: float = 0.0
    saved: float = 0.0      # part of the model's parameters

    @property
    def length(self):
        return self.size * self.times

    @property
    def key(self):
        return f'{self.stack}:{self.first}:{self.size}x{self.times}:r{self.rank}'


def _ranges(numbers):
    """'0-1, 14-33'"""
    out = []
    for n in numbers:
        if out and out[-1][1] == n - 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return ', '.join(str(a) if a == b else f'{a}-{b}' for a, b in out)


def loop_table(choices, counts, several=None):
    """The [loop] table that makes these segments of a model with `counts` blocks in its stacks. `several`: whether models of its type have
    more than one stack, where this one may not."""
    several = len(counts) > 1 if several is None else several
    keep, segments = {}, []
    for stack, count in counts.items():
        here = sorted((c for c in choices if c.stack == stack), key=lambda c: c.first)
        dropped = {i for c in here for i in range(c.first + c.size, c.first + c.length)}
        kept = [i for i in range(count) if i not in dropped]
        if dropped:
            keep[stack] = _ranges(kept)
        for c in here:
            at = kept.index(c.first)
            segment = {'blocks': at if c.size == 1 else [at, at + c.size - 1], 'times': c.times, 'rank': c.rank}
            if several:
                segment['stack'] = stack
            segments.append(segment)
    return {'keep': keep if several else next(iter(keep.values()), f'0-{sum(counts.values()) - 1}'), 'segments': segments}


def table_of(path):
    """What makes the model in the [loop] table of a TOML file, which may have its keys without the header. Of its training: nothing."""
    found = json.loads(json.dumps(toml.load(path)))
    found = found.get('loop', found)
    if not found.get('segments'):
        raise ValueError(f'{path} has no [loop] table with segments')
    return {k: v for k, v in found.items() if k in ('keep', 'segments', 'rank', 'order', 'pass_embedding')}


def without_the_loops(table):
    """The same blocks without a second pass: what is lost when the others are only taken out."""
    return {'keep': table['keep'], 'segments': []}


def combine(choices, counts, targets, steps=2000):
    """{target: [Choice]}: for each part of the parameters to save the segments with the smallest sum of errors that save it. A target
    that no combination reaches is left out."""
    offsets, total = {}, 0
    for stack, count in counts.items():
        offsets[stack] = total
        total += count
    starting = {}
    for c in choices:
        if c.saved > 0:
            starting.setdefault(offsets[c.stack] + c.first, []).append(c)
    # position -> {parameters saved, in steps: (sum of errors, what is saved, the segments as a linked list)}
    best = [{} for _ in range(total + 1)]
    best[0][0] = (0.0, 0.0, None)

    def offer(at, error, saved, chain):
        bucket = int(saved * steps)
        if bucket not in best[at] or error < best[at][bucket][0]:
            best[at][bucket] = (error, saved, chain)

    for at in range(total):
        # One that saves less for a larger error leads nowhere.
        smallest, useful = float('inf'), []
        for bucket in sorted(best[at], reverse=True):
            if best[at][bucket][0] < smallest:
                smallest = best[at][bucket][0]
                useful.append(best[at][bucket])
        for error, saved, chain in useful:
            offer(at + 1, error, saved, chain)
            for c in starting.get(at, ()):
                offer(at + c.length, error + c.error, saved + c.saved, (c, chain))
        best[at] = {}
    found = {}
    for target in targets:
        fitting = [entry for entry in best[total].values() if entry[1] >= target]
        if fitting:
            _, _, chain = min(fitting, key=lambda entry: (entry[0], -entry[1]))
            chosen = []
            while chain is not None:
                c, chain = chain
                chosen.append(c)
            found[target] = chosen[::-1]
    return found


def toml_of(table, notes=()):
    """The [loop] table as text, segments one a line."""
    def value(v):
        if isinstance(v, list):
            return '[' + ', '.join(map(value, v)) + ']'
        if isinstance(v, dict):
            return '{' + ', '.join(f'{k} = {value(x)}' for k, x in v.items()) + '}'
        return f"'{v}'" if isinstance(v, str) else str(v)
    lines = [f'# {note}' for note in notes] + ['[loop]', f'keep = {value(table["keep"])}', 'segments = [']
    return '\n'.join(lines + [f'  {value(s)},' for s in table['segments']] + [']']) + '\n'
