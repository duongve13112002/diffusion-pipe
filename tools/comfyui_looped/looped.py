"""What a looped model's file says about itself, and its weights by the names an ordinary model gives them. The training code
(utils/loop) uses the same functions; needs PyTorch alone, so that this folder works inside of ComfyUI.

The file has every tensor under the number of the block that runs, from 0 in the order they run. A tensor several passes share is
there once, under the first of them; a pass's own LoRA on the matrix `x.weight` is `x.loop_down` (rank, in) and `x.loop_up`
(out, rank). The metadata has two entries: 'loop', the plan (utils/loop/plan.py explains its fields), and 'loop_blocks', where
the blocks of each stack are in the file and what the argument with their timestep is called.
"""

import dataclasses
import inspect
import json
import re

import torch

PLAN, BLOCKS = 'loop', 'loop_blocks'
PLAN_FILE = 'loop_plan.json'    # beside an adapter of a looped model, and in a training checkpoint
VERSION = 1
# What a pass of a block has that the block has not: the two factors of its LoRA on a matrix, its embedding.
ADDED = ('loop_down', 'loop_up', 'loop_pass')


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
        return self.source if self.rank else self.block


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

    def dropped(self, name):
        """'5-18': the original's blocks that are neither kept nor stood for by a segment; '' if there are none."""
        there, groups = set(), {}
        for e in self.stacks[name]:
            there.add(e.block)
            if e.segment is not None:
                groups.setdefault(e.segment, []).append(e)
        for passes in groups.values():
            there.update(range(min(e.source for e in passes), max(e.until for e in passes if e.until is not None) + 1))
        return _ranges([i for i in range(self.counts[name]) if i not in there])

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
    passes = {}
    for i, e in enumerate(executions):
        passes.setdefault(e.block, []).append(i)
    # block -> {a matrix that passes share with LoRAs of their own: the first of them, or the first without any LoRA}. A pass whose
    # rank is not worth it for a matrix has a matrix of its own, also where another pass of the block shares that one.
    sharing = {}
    for block, indices in passes.items():
        names = {name.removesuffix('.loop_down') for i in indices for name in own[i] if name.endswith('.loop_down')}
        sharing[block] = {f'{name}.weight': next(i for i in indices if not executions[i].rank or f'{name}.loop_down' in own[i]) for name in names}
    out = []
    for i, e in enumerate(executions):
        holders = {}
        if e.shared and e.rank:
            holders = {name: j for name, j in sharing[e.block].items() if f'{name.removesuffix(".weight")}.loop_down' in own[i]}
        elif e.shared:
            plain = next(j for j in passes[e.block] if not executions[j].rank)
            holders = {**{name: plain for name in own[plain] if not name.endswith(ADDED)}, **sharing[e.block]}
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


def add_pass(value, embedding, at):
    """(where the next tensor's part begins, `value` with its part of the embedding added)."""
    if torch.is_tensor(value):
        rest = embedding.numel() - at
        if not rest:
            return at, value    # Qwen-Image 2.1 hands a tensor of zeros along with its modulation
        width = value.shape[-1]
        # A row for each of its shifts and scales (Wan's (batch, 1, 6, width)): as many as are left.
        shape = (value.shape[-2], width) if value.ndim > 3 and value.shape[-2] * width == rest else (width,)
        size = width * (shape[0] if len(shape) == 2 else 1)
        if size > rest:
            raise RuntimeError(f'[loop]: the condition of the block is wider than its pass embedding of {embedding.numel()}')
        return at + size, value + embedding[at:at + size].view(shape).to(value.dtype)
    if value is None or isinstance(value, (int, float)):
        return at, value
    if dataclasses.is_dataclass(value):
        fields = {}
        for field in dataclasses.fields(value):
            at, fields[field.name] = add_pass(getattr(value, field.name), embedding, at)
        return at, dataclasses.replace(value, **fields)
    done = []
    for item in value:
        at, item = add_pass(item, embedding, at)
        done.append(item)
    return at, tuple(done) if isinstance(value, tuple) else done


class AddsPass:
    """The forward pre-hook of a block that has a PassEmbedding: finds the condition among the arguments by its name."""

    def __init__(self, names):
        self.names = names

    def __call__(self, block, args, kwargs):
        for name in self.names:
            if name in kwargs:
                return args, {**kwargs, name: block.loop_embedding(kwargs[name])}
        parameters = list(inspect.signature(type(block).forward).parameters)[1:]
        for name in self.names:
            if name in parameters and parameters.index(name) < len(args):
                i = parameters.index(name)
                return (*args[:i], block.loop_embedding(args[i]), *args[i + 1:]), kwargs
        raise RuntimeError(f'[loop]: {type(block).__name__} was called without {" / ".join(self.names)}, which its pass embedding goes on')


@dataclasses.dataclass
class Unrolled:
    """The file of a looped model, a block a pass."""
    weights: dict       # {name: tensor}, one object for what several passes share, without their LoRAs
    holders: dict       # {name: the name in the file} of every tensor of a block
    loras: dict         # {name of a Linear: (down, up)}
    embeddings: dict    # {name of a block: its pass embedding}
    executions: dict    # {name of a block: its Execution}

    def merged(self, name):
        value, lora = self.weights[name], self.loras.get(name.removesuffix('.weight')) if name.endswith('.weight') else None
        if lora is None:
            return value
        down, up = lora
        return (value.float() + up.float() @ down.float()).to(value.dtype)


def unroll(state_dict, plan, paths):
    """`paths`: {stack name: the name of its list of blocks in the file}."""
    out, blocks, words = Unrolled({}, {}, {}, {}, {}), {}, {}
    # Cosmos numbers its blocks block0, block1, ...
    parts = re.compile('(' + '|'.join(re.escape(p) for p in set(paths.values())) + r')\.(block)?(\d+)\.(.+)', re.DOTALL)
    for key, value in state_dict.items():
        found = parts.fullmatch(key)
        if found is None:
            out.weights[key] = value
        else:
            path, word, number, rest = found.groups()
            words[path] = word or ''
            blocks.setdefault(path, {}).setdefault(int(number), {})[rest] = value
    if missing := set(paths.values()) - set(blocks):
        raise ValueError(f'no weight of the file is of a block of {sorted(missing)}')
    at = {}     # path -> where the blocks of its next stack begin (the two kinds of an Iris lie in one list)
    for name, executions in plan.stacks.items():
        path = paths[name]
        offset = at.get(path, 0)
        at[path] = offset + len(executions)
        own = [blocks[path].get(offset + i, {}) for i in range(len(executions))]
        for i, holders in enumerate(holders_of(executions, own)):
            block = f'{path}.{words[path]}{offset + i}'
            out.executions[block] = executions[i]
            for key, j in holders.items():
                if key.endswith('.loop_down'):
                    linear = key.removesuffix('.loop_down')
                    out.loras[f'{block}.{linear}'] = own[i][key], own[i][f'{linear}.loop_up']
                elif key.endswith('.loop_pass'):
                    out.embeddings[block] = own[i][key]
                elif not key.endswith(ADDED):
                    out.weights[f'{block}.{key}'] = own[j][key]
                    out.holders[f'{block}.{key}'] = f'{path}.{words[path]}{offset + j}.{key}'
    return out


def expand(state_dict, plan, paths):
    """The weights of the ordinary model that computes the same: every pass a block with matrices of its own, the LoRAs added.
    Pass embeddings cannot be written that way: a model with them (rank 0, pass_embedding) stays a looped one."""
    unrolled = unroll(state_dict, plan, paths)
    if held := [name for name, value in unrolled.embeddings.items() if value.any()]:
        raise ValueError(f'the passes of this model are told apart by {len(held)} pass embeddings ({held[0]}), which an ordinary model has '
                         'no place for')
    return {name: unrolled.merged(name) for name in unrolled.weights}
