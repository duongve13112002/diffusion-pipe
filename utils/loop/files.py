"""The file of a looped model: one safetensors with the names the parameters have in the pipeline's network, every shared matrix
once (under the first pass that has it), and the plan in the metadata."""

import re
from pathlib import Path

import safetensors
import safetensors.torch
import torch

from utils.loop.convert import looped_blocks, roots_of
from utils.loop.plan import ADDED, LoopPlan, holders_of

FILE = 'model.safetensors'
METADATA = 'loop'
PLAN_FILE = 'loop_plan.json'    # in a training checkpoint


def buffers_of(pipeline, plan):
    """The buffers the networks save: ComfyUI recognises some models by them (MiniMax-H3)."""
    found = {}
    for root in roots_of(pipeline, plan.model_type):
        trained = {name for name, _ in root.named_parameters(remove_duplicate=False)}
        found.update({name: b for name, b in root.state_dict().items() if name not in trained and torch.is_tensor(b)})
    return found


def save(pipeline, plan, save_dir, state_dict):
    tensors = {name: b.detach().cpu().contiguous().clone() for name, b in buffers_of(pipeline, plan).items() if name not in state_dict}
    tensors.update({name: t.contiguous() for name, t in state_dict.items()})
    safetensors.torch.save_file(tensors, Path(save_dir) / FILE, metadata={'format': 'pt', METADATA: plan.to_json()})


def file_of(path):
    """The safetensors `path` is or lies in."""
    path = Path(path)
    if path.is_dir():
        path = path / FILE
    if not path.is_file():
        raise FileNotFoundError(f'[loop] path: {path} does not exist')
    return path


def read_plan(path):
    """The plan of a looped model's file; None when it is not one."""
    with safetensors.safe_open(str(file_of(path)), framework='pt') as f:
        text = (f.metadata() or {}).get(METADATA)
    return LoopPlan.from_json(text) if text else None


def named_weights(pipeline, plan):
    """{name: Parameter} of the networks, a shared one once."""
    return {p.original_name: p for root in roots_of(pipeline, plan.model_type) for p in root.parameters()}


@torch.no_grad()
def load(pipeline, plan, path):
    """Fills a model converted by `plan` with the weights of the file. Every weight of the looped blocks has to be there, in its
    shape; one outside of them that is not keeps what the original model gave it."""
    path = file_of(path)
    weights = named_weights(pipeline, plan)
    inside = {id(p) for _, _, block in looped_blocks(pipeline, plan.model_type) for p in block.parameters()}
    known = set(buffers_of(pipeline, plan))
    with safetensors.safe_open(str(path), framework='pt') as f:
        there = set(f.keys())
        missing = sorted(name for name, p in weights.items() if id(p) in inside and name not in there)
        unknown = sorted(there - set(weights) - known)
        if missing or unknown:
            raise ValueError(f'[loop] {path} does not hold this looped model: '
                             + '; '.join(([f'{len(missing)} weights are missing ({", ".join(missing[:3])}...)'] if missing else [])
                                         + ([f'{len(unknown)} are not of it ({", ".join(unknown[:3])}...)'] if unknown else [])))
        for name in sorted(there & set(weights)):
            value, p = f.get_tensor(name), weights[name]
            if value.shape != p.shape:
                raise ValueError(f'[loop] {path}: {name} has the shape {tuple(value.shape)}, and the model {tuple(p.shape)}')
            p.copy_(value)
    return sorted(set(weights) - there)


def expand(state_dict, plan, prefixes):
    """The weights of the ordinary model that computes the same: every execution a block with matrices of its own, the LoRAs added.
    `prefixes`: {stack name: the name of its list of blocks in the file}. Pass embeddings cannot be written that way: a model
    with them (rank 0, pass_embedding) stays a looped one."""
    if held := [name for name in state_dict if name.endswith('.loop_pass') and state_dict[name].any()]:
        raise ValueError(f'the passes of this model are told apart by {len(held)} pass embeddings ({held[0]}), which an ordinary model has '
                         'no place for')
    out, blocks, words = {}, {}, {}
    # Cosmos numbers its blocks block0, block1, ...
    parts = re.compile('(' + '|'.join(re.escape(p) for p in set(prefixes.values())) + r')\.(block)?(\d+)\.(.+)', re.DOTALL)
    for key, value in state_dict.items():
        found = parts.fullmatch(key)
        if found is None:
            out[key] = value
        else:
            prefix, word, number, rest = found.groups()
            words[prefix] = word or ''
            blocks.setdefault(prefix, {}).setdefault(int(number), {})[rest] = value
    if missing := set(prefixes.values()) - set(blocks):
        raise ValueError(f'no weight of the file is of a block of {sorted(missing)}')
    at = {}     # prefix -> where the blocks of its next stack begin (the two kinds of an Iris lie in one list)
    for name, executions in plan.stacks.items():
        prefix = prefixes[name]
        offset = at.get(prefix, 0)
        at[prefix] = offset + len(executions)
        own = [blocks.get(prefix, {}).get(offset + i, {}) for i in range(len(executions))]
        for i, holders in enumerate(holders_of(executions, own)):
            for key, j in holders.items():
                if key.endswith(ADDED):
                    continue
                value = own[j][key]
                linear = key.removesuffix('.weight')
                if f'{linear}.loop_down' in own[i]:
                    value = (value.float() + own[i][f'{linear}.loop_up'].float() @ own[i][f'{linear}.loop_down'].float()).to(value.dtype)
                out[f'{prefix}.{words[prefix]}{offset + i}.{key}'] = value
    return out


def write_plan(directory, plan):
    from utils.common import write_atomic
    write_atomic(Path(directory) / PLAN_FILE, plan.to_json().encode())


def check_checkpoint(directory, plan):
    """A training checkpoint numbers the blocks as they run: loaded into another plan its weights would land in the wrong ones
    without an error. `plan` None: the run has no [loop]."""
    file = Path(directory) / PLAN_FILE
    saved = LoopPlan.from_json(file.read_text()) if file.is_file() else None
    if saved is None and plan is None:
        return
    if saved is None or plan is None:
        raise ValueError(f'The checkpoint {directory} is of a run {"with" if saved else "without"} [loop], and this config is '
                         f'{"without" if saved else "with"} it. Start a new run' + ('.' if plan is None else ', or remove [loop].'))
    if different := saved.differences(plan):
        raise ValueError(f'The checkpoint {directory} is of another looped model than this config makes; they differ in '
                         f'{"; ".join(different)}. Put [loop] back as it was, or start a new run (with [loop] path = the '
                         'saved model to go on from its weights).')
