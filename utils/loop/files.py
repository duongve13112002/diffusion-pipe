"""The file of a looped model: one safetensors with the names the parameters have in the pipeline's network, every shared matrix
once (under the first pass that has it), and the plan in the metadata. tools/comfyui_looped/looped.py describes it."""

import json
from pathlib import Path

import safetensors
import safetensors.torch
import torch
from torch import nn

from tools.comfyui_looped.looped import BLOCKS, PLAN, PLAN_FILE, LoopPlan, expand  # noqa: F401
from utils.loop.convert import looped_blocks, roots_of
from utils.loop.stacks import canonical, stacks_of

FILE = 'model.safetensors'


def buffers_of(pipeline, plan):
    """The buffers the networks save: ComfyUI recognises some models by them (MiniMax-H3)."""
    found = {}
    for root in roots_of(pipeline, plan.model_type):
        trained = {name for name, _ in root.named_parameters(remove_duplicate=False)}
        found.update({name: b for name, b in root.state_dict().items() if name not in trained and torch.is_tensor(b)})
    return found


def places_of(pipeline, plan):
    """Where the file has the blocks, and the argument their pass embedding goes on: for code that knows no Stack (the ComfyUI
    node). By the names of the network: the path of a Stack may go through a shorter one (Beers)."""
    lists = {id(child): path for root in roots_of(pipeline, plan.model_type) for path, module in root.named_modules()
             if isinstance(module, (nn.ModuleList, nn.ModuleDict)) for child in module.children()}
    return {s.name: {'path': lists[id(s.get(pipeline)[0])], 'condition': list(s.condition)} for s in stacks_of(plan.model_type) if s.name in plan.stacks}


def save(pipeline, plan, save_dir, state_dict):
    if hasattr(pipeline, 'save_beside'):
        # What the pipeline writes to a file of its own (Iris's REPA projector).
        state_dict = pipeline.save_beside(save_dir, state_dict)
    tensors = {name: b.detach().cpu().contiguous().clone() for name, b in buffers_of(pipeline, plan).items()
               if name not in state_dict and name in pipeline.loop_tensors}
    # What no layer of the run holds keeps the value it was loaded with. The layers hold all of the blocks: a weight missing there is a
    # mistake, and stays missing for the one who loads the file to see.
    inside = {id(p) for _, _, block in looped_blocks(pipeline, plan.model_type) for p in block.parameters()}
    tensors.update({name: p.detach().cpu().contiguous().clone() for name, p in named_weights(pipeline, plan).items()
                    if name not in state_dict and name in pipeline.loop_tensors and not p.is_meta and id(p) not in inside})
    tensors.update({name: t.contiguous() for name, t in state_dict.items()})
    metadata = {'format': 'pt'}
    if hasattr(pipeline, 'exported'):
        tensors, metadata = pipeline.exported(tensors)
    safetensors.torch.save_file(tensors, Path(save_dir) / FILE,
                                metadata={**metadata, PLAN: plan.to_json(), BLOCKS: json.dumps(places_of(pipeline, plan))})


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
        text = (f.metadata() or {}).get(PLAN)
    return LoopPlan.from_json(text) if text else None


def named_weights(pipeline, plan):
    """{name: Parameter} of the networks, a shared one once."""
    return {p.original_name: p for root in roots_of(pipeline, plan.model_type) for p in root.parameters()}


@torch.no_grad()
def load(pipeline, plan, path):
    """Fills a model converted by `plan` with the weights of the file. Every weight of the looped blocks has to be there, in its
    shape; one outside of them that is not keeps what the original model gave it."""
    path = file_of(path)
    if hasattr(pipeline, 'prepare_for_weights'):
        with safetensors.safe_open(str(path), framework='pt') as f:
            pipeline.prepare_for_weights(set(f.keys()))
    weights = named_weights(pipeline, plan)
    inside = {id(p) for _, _, block in looped_blocks(pipeline, plan.model_type) for p in block.parameters()}
    known = set(buffers_of(pipeline, plan))
    with safetensors.safe_open(str(path), framework='pt') as f:
        there = set(f.keys())
        # `save` writes them too where no layer has them.
        pipeline.loop_tensors |= there & set(weights)
        missing = sorted(name for name, p in weights.items() if id(p) in inside and name not in there)
        unknown = sorted(there - set(weights) - known)
        if missing or unknown:
            raise ValueError(f'[loop] {path} does not hold this looped model: '
                             + '; '.join(([f'{len(missing)} weights are missing ({", ".join(missing[:3])}...)'] if missing else [])
                                         + ([f'{len(unknown)} are not of it ({", ".join(unknown[:3])}...)'] if unknown else [])))
        for name in sorted(there & set(weights)):
            value, p = f.get_tensor(name), weights[name]
            if hasattr(pipeline, 'from_exported'):
                value = pipeline.from_exported(name, value)
            if value.shape != p.shape:
                raise ValueError(f'[loop] {path}: {name} has the shape {tuple(value.shape)}, and the model {tuple(p.shape)}')
            p.copy_(value)
    return sorted(set(weights) - there)


def load_looped(pipeline, path):
    """Turns a pipeline that has loaded the original model into the looped one of the file."""
    from utils.loop.convert import convert
    plan = read_plan(path)
    if plan is None:
        raise ValueError(f'{file_of(path)} is not a looped model: its metadata has no plan')
    if (kind := canonical(pipeline.model_config['type'])) != plan.model_type:
        raise ValueError(f'{file_of(path)} is a looped {plan.model_type}, and this is a {kind}')
    convert(pipeline, plan, start=False)
    load(pipeline, plan, path)
    return plan


def write_plan(directory, plan):
    from utils.common import write_atomic
    write_atomic(Path(directory) / PLAN_FILE, plan.to_json().encode())


def adapter_is_of_the_original(plan, source):
    """Whether the adapter file `source` numbers the blocks as the original model does, where the run has the looped model of `plan` (None:
    an ordinary one). A run on a looped model writes the plan beside its adapters. Raises on an adapter of another model than the run's."""
    file = Path(source)
    file = (file if file.is_dir() else file.parent) / PLAN_FILE
    saved = LoopPlan.from_json(file.read_text()) if file.is_file() else None
    if plan is None and saved is None:
        return False
    if plan is None:
        raise ValueError(f'{source} is an adapter of a looped model ({"; ".join(saved.describe())}), whose blocks this model does not have. '
                         "Name that model in [loop] path.")
    if saved is None:
        return True
    if different := saved.differences(plan):
        raise ValueError(f'{source} is an adapter of another looped model; the two differ in {"; ".join(different)}')
    return False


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


def refuse_looped_files(config):
    """[model] and [teacher] name ordinary models. A looped one there would load as a model of as many blocks as it runs, with most of
    their weights missing, or fail with a list of names."""
    named = [(f'[{table}] {key}', value) for table in ('model', 'teacher', 'turbo') if isinstance(config.get(table), dict)
             for key, value in config[table].items() if key.endswith(('path', 'model')) and isinstance(value, str)]
    for where, value in named:
        path = Path(value)
        path = path / FILE if path.is_dir() else path
        if path.suffix != '.safetensors' or not path.is_file():
            continue
        try:
            with safetensors.safe_open(str(path), framework='pt') as f:
                looped = PLAN in (f.metadata() or {})
        except (OSError, safetensors.SafetensorError):
            continue        # for the one who loads it to report
        if looped:
            raise ValueError(f'{where} is a looped model ({path}). Name the original model it was made from there, and the looped one in [loop]: '
                             'path = that file. tools/loop_expand.py turns it into an ordinary model.')
