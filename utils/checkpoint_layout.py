"""Resume checks on a DeepSpeed pipeline checkpoint, kept free of training-stack imports so they
can be unit-tested on CPU."""

import re
from pathlib import Path

LAYER_FILE = re.compile(r'layer_(\d+)-.*model_states\.pt$')
# One per pipeline stage: DeepSpeed's model-parallel rank is the stage of a PipelineModule. The
# optimizer state sits in it (or, with ZeRO, in zero_pp_rank_<dp>_mp_rank_<stage>_* files).
STAGE_FILE = re.compile(r'(?:zero_pp_rank_\d+_)?mp_rank_(\d+)_model_states\.pt$')
ZERO_MODEL_FILE = re.compile(r'(?:zero_pp_rank_(\d+)_)?mp_rank_00_model_states\.pt$')
ZERO_SHARD_MODEL_FILE = re.compile(r'zero_pp_rank_(\d+)_mp_rank_00_model_states\.pt$')
ZERO_OPTIMIZER_FILE = re.compile(r'(?:bf16_|fp16_)?zero_pp_rank_(\d+)_mp_rank_00_optim_states\.pt$')


def check_checkpoint_files(run_dir, tag, pipeline_stages, loads_optimizer=True):
    """Refuse, before anything is loaded or cached, a checkpoint this run cannot resume from by its
    files alone: none of its layer files, an empty file (a save that did not finish writing), or
    other pipeline stages than `pipeline_stages`. DeepSpeed would otherwise get as far as
    load_checkpoint, after caching and loading the model, and fail there on a missing
    mp_rank_<stage> file or an optimizer state of other parameters. What needs the model's layers
    (check_checkpoint_layers) or the optimizer is checked when those exist. loads_optimizer
    False (--reset_optimizer) leaves another number of stages to DeepSpeed, as before: the
    optimizer state is what each stage's file holds that the other layout cannot use.
    """
    directory = Path(run_dir) / tag
    files = [path for path in directory.iterdir() if path.is_file()]
    if not any(LAYER_FILE.match(path.name) for path in files):
        if saved_zero_stage(files) is not None:
            raise RuntimeError(f'The checkpoint {directory} was saved by a run with [zero] stage = {saved_zero_stage(files)}: '
                               'its optimizer state is sharded by GPU, which a run without [zero] cannot load. Add the same '
                               '[zero] table, or start a new run from its saved model (transformer_path, or [adapter] '
                               'init_from_existing).')
        raise RuntimeError(f'The checkpoint {directory} has no layer files (layer_<index>-*model_states.pt): '
                           'its save did not finish, or it is not a diffusion-pipe training checkpoint')
    if empty := sorted(path.name for path in files if path.name.endswith('.pt') and path.stat().st_size == 0):
        raise RuntimeError(f'The checkpoint {directory} has empty files, so its save did not finish: '
                           f'{", ".join(empty[:5])}{" ..." if len(empty) > 5 else ""}. Resume from an earlier '
                           'checkpoint (--resume_from_checkpoint <run>, after pointing its `latest` at one)')
    stages = {int(match.group(1)) for path in files if (match := STAGE_FILE.match(path.name))}
    if loads_optimizer and stages != set(range(pipeline_stages)):
        saved = f'{max(stages) + 1} pipeline stage(s)' if stages == set(range(len(stages))) and stages \
            else f'stage files {describe(stages)}'
        raise RuntimeError(f'The checkpoint {directory} was saved with {saved}; this run has pipeline_stages = '
                           f'{pipeline_stages}. Each stage keeps its own optimizer state, so a checkpoint resumes '
                           'only with the pipeline_stages it was saved with. Set it back, resume with '
                           '--reset_optimizer (a fresh optimizer state), or start a new run from its saved '
                           'model (transformer_path, or [adapter] init_from_existing).')


def check_checkpoint_layers(run_dir, layers, added_in_front=0, tag=None):
    """Refuse a checkpoint saved from another pipeline layout than `layers`; returns how many
    layers to shift its files by when loading (0, or added_in_front).

    DeepSpeed saves each layer that has a state dict as layer_<index>-*model_states.pt and loads
    each layer from the file of its index, and train.py loads non-strictly. A layout with a layer
    added or removed in front would load every layer from its neighbour's file: blocks with the
    same keys take each other's weights without an error. added_in_front: the model put that many
    layers without parameters in front of its old layout, so a checkpoint of the old layout loads
    shifted by that many (its optimizer state, which follows the parameters, is unaffected).
    Reads checkpoint `tag`, by default the one `latest` names; an OSError is left to propagate (a
    volume problem, not a mismatch).
    """
    run_dir = Path(run_dir)
    if tag is None:
        latest = run_dir / 'latest'
        if not latest.exists():
            return 0
        tag = latest.read_text().strip()
    found = set()
    for path in (run_dir / tag).iterdir():
        if match := LAYER_FILE.match(path.name):
            found.add(int(match.group(1)))
    expected = {i for i, layer in enumerate(layers) if has_file(layer)}
    if found == expected:
        return 0
    front = layers[:added_in_front]
    if (added_in_front and all(next(layer.parameters(), None) is None for layer in front)
            and found == {i - added_in_front for i in expected if i >= added_in_front}):
        return added_in_front
    names = [type(layer).__name__ for layer in layers]
    raise RuntimeError(
        f'The checkpoint {run_dir / tag} was saved from another pipeline layout: it holds layer '
        f'files {describe(found)}, this run builds layers {describe(expected)} ({names[0]} first, '
        f'{len(names)} in all). Loading it would put layers\' weights into their neighbours. Was '
        'it saved with other settings that change the layers (another number of blocks, a part '
        'switched on or off) or by other code? Restore them, or start a new run from its saved '
        'model (transformer_path, or [adapter] init_from_existing).')


def has_file(layer):
    """Whether DeepSpeed saves a file for this entry of the layer list: modules do, and a
    LayerSpec, which is built into one; plain functions and a TiedLayerSpec with a forward_fn
    (which becomes a function) do not."""
    kind = type(layer).__name__
    if kind == 'TiedLayerSpec':
        return layer.forward_fn is None
    return kind == 'LayerSpec' or hasattr(layer, 'state_dict')


def shift_checkpoint_layers(pipeline_module, shift):
    """Load layer i from the file of layer i - shift (the first layers, without parameters, from
    the first file, whose keys they ignore), until restored with the returned function."""
    original = pipeline_module.ckpt_layer_path_list

    def shifted(ckpt_dir, local_layer_idx):
        start = pipeline_module._local_start
        return original(ckpt_dir, max(local_layer_idx + start - shift, 0) - start)

    pipeline_module.ckpt_layer_path_list = shifted
    return lambda: delattr(pipeline_module, 'ckpt_layer_path_list')


def describe(indices):
    if not indices:
        return 'none'
    indices = sorted(indices)
    if indices == list(range(indices[0], indices[-1] + 1)):
        return f'{indices[0]}-{indices[-1]}'
    return ', '.join(map(str, indices))


def saved_zero_stage(files):
    """2 or 3 from the file names of a ZeRO checkpoint (stage 2 keeps the weights in one mp_rank_00 file, stage 3 in one
    file per GPU), None for a checkpoint that is not one."""
    names = [path.name for path in files]
    if any(ZERO_OPTIMIZER_FILE.match(name) or ZERO_SHARD_MODEL_FILE.match(name) for name in names):
        return 3 if any(ZERO_SHARD_MODEL_FILE.match(name) for name in names) else 2
    return None


def check_zero_checkpoint_files(run_dir, tag, stage, world_size, loads_optimizer=True):
    """The same refusal for a [zero] run, before anything is loaded or cached: a checkpoint without the model state of
    its stage, an empty file (a save that did not finish), one saved by a pipeline run (layer files: its optimizer
    state is per pipeline stage and is no use to ZeRO), or by another number of GPUs (each rank keeps a shard of the
    optimizer state, and of the weights with stage 3)."""
    directory = Path(run_dir) / tag
    files = [path for path in directory.iterdir() if path.is_file()]
    if any(LAYER_FILE.match(path.name) for path in files):
        raise RuntimeError(f'The checkpoint {directory} was saved by a run without [zero] (it holds layer files): its '
                           'optimizer state is per pipeline stage, which ZeRO cannot load. Resume it without [zero], '
                           'or start a new run from its saved model (transformer_path, or [adapter] init_from_existing).')
    if empty := sorted(path.name for path in files if path.name.endswith('.pt') and path.stat().st_size == 0):
        raise RuntimeError(f'The checkpoint {directory} has empty files, so its save did not finish: '
                           f'{", ".join(empty[:5])}{" ..." if len(empty) > 5 else ""}. Resume from an earlier '
                           'checkpoint (--resume_from_checkpoint <run>, after pointing its `latest` at one)')
    saved = saved_zero_stage(files)
    if saved is not None and saved != stage:
        raise RuntimeError(f'The checkpoint {directory} was saved with [zero] stage = {saved}; this run has stage = {stage}. '
                           'The two stages keep the weights in different files. Set the stage back, or start a new run '
                           'from its saved model (transformer_path, or [adapter] init_from_existing).')
    models = {int(m.group(1) or 0) for path in files if (m := ZERO_MODEL_FILE.match(path.name))}
    if not models:
        raise RuntimeError(f'The checkpoint {directory} has no model state file (mp_rank_00_model_states.pt): its save '
                           'did not finish, or it is not a diffusion-pipe training checkpoint')
    if stage == 3 and models != set(range(world_size)):
        raise RuntimeError(f'The checkpoint {directory} holds the weight shards of {describe(models)}; this run has '
                           f'{world_size} GPUs and [zero] stage = 3 shards the weights across them. Resume it on '
                           'the number of GPUs it was saved with.')
    ranks = {int(m.group(1)) for path in files if (m := ZERO_OPTIMIZER_FILE.match(path.name))}
    if stage == 3 and not loads_optimizer and ranks != set(range(world_size)):
        # DeepSpeed's stage 3 restores the float32 weights from the optimizer files, with a fresh optimizer too.
        raise RuntimeError(f'The checkpoint {directory} holds the optimizer files of {describe(ranks)}; this run has '
                           f'{world_size} GPUs. [zero] stage = 3 keeps the weights in them, so it needs every rank\'s '
                           'file even with --reset_optimizer: the save did not finish, or it was made on another '
                           'number of GPUs.')
    if loads_optimizer and ranks != set(range(world_size)):
        raise RuntimeError(f'The checkpoint {directory} holds the optimizer state of {describe(ranks)}; this run has '
                           f'{world_size} GPUs, and each keeps a shard of it. Resume on the number of GPUs it was saved '
                           'with, or with --reset_optimizer (a fresh optimizer state).')


def zero_optimizer_ranks(run_dir, tag):
    """The data-parallel ranks whose optimizer state files the ZeRO checkpoint `tag` holds."""
    return {int(m.group(1)) for path in (Path(run_dir) / tag).iterdir() if (m := ZERO_OPTIMIZER_FILE.match(path.name))}


PARAM_GROUPS_FILE = 'zero_param_groups.json'


def check_zero_param_groups(run_dir, tag, current, stage, loads_optimizer):
    """Refuse a ZeRO checkpoint saved from other optimizer param groups than this run builds. ZeRO keeps the float32
    copies of the weights in the optimizer's flat partitions, which are tied to the groups by position: stage 3 puts
    them back into the weights even with --reset_optimizer, and any stage does with the optimizer state, so groups that
    hold other parameters (a learning rate setting that splits or merges them, lora_plus_ratio) would put each group's
    values into another's parameters, or fail in DeepSpeed with a size error that does not say why.
    `current`: the parameter names of each group, in order (zero_engine.param_group_layout). A checkpoint without the
    record (saved before it existed) is not checked."""
    if stage != 3 and not loads_optimizer:
        return
    path = Path(run_dir) / tag / PARAM_GROUPS_FILE
    if not path.is_file():
        return
    import json
    saved = json.loads(path.read_text())
    if saved == current:
        return
    if len(saved) != len(current):
        what = f'{len(saved)} param group(s), this run builds {len(current)}'
    else:
        index = next(i for i, (a, b) in enumerate(zip(saved, current)) if a != b)
        what = (f'a param group {index} of {len(saved[index])} parameter(s) (first: '
                f'{saved[index][0] if saved[index] else "none"}), this run builds one of {len(current[index])} '
                f'(first: {current[index][0] if current[index] else "none"})')
    raise RuntimeError(f'The checkpoint {Path(run_dir) / tag} was saved with {what}. ZeRO ties its float32 weights to the '
                       'groups by position, so this would put weights into the wrong parameters. Was a setting that '
                       'changes the groups edited (per-component learning rates, a zero learning rate, lora_plus_ratio, '
                       'the optimizer type)? Restore it'
                       + ('' if stage == 3 else ', or resume with --reset_optimizer (a fresh optimizer state)')
                       + '.')
