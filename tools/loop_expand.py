"""Turns a looped model of a [loop] run into an ordinary one: every pass becomes a block of its own, with its LoRA added to its matrices.

    python tools/loop_expand.py --looped /runs/x/epoch10/model.safetensors --out /models/expanded.safetensors

It computes what the looped model computes and is as large as a model of that many blocks, for programs that know nothing of loops.
ComfyUI needs it for no model: its node (tools/comfyui_looped) does the same as it loads, with memory = 'expanded'. What counts the blocks
in the file reads the result; what has their number written down has to be told it.

Iris-3B: --out is a folder. The config.yaml beside the looped model (or --config) is written next to the weights with the new number of
blocks, as iris3b.sampling and tools/iris_merge_adapter.py read it.

Not for a model whose passes are told apart by pass embeddings (rank = 0 with pass_embedding): an ordinary block has no place for one. Nor for
Chroma and HiDream, unless as many blocks run as the original has and in its order: their blocks read something by their number.
"""

import argparse
import json
import sys
from pathlib import Path

import safetensors
import safetensors.torch

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.comfyui_looped.looped import BLOCKS, PLAN, LoopPlan, expand  # noqa: E402


def iris_config(source, plan):
    """The config.yaml `source`, of the looped model or the original, for the blocks that run."""
    from omegaconf import OmegaConf
    config = OmegaConf.load(source)
    double, single = (len(plan.stacks.get(name, ())) for name in ('double', 'single'))
    config.model.depth, config.model.dual_depth = double + single, double
    config.model.pixel.depth = len(plan.stacks.get('pixel', ()))
    return OmegaConf.to_yaml(config)


def goes_by_number(plan):
    """Whether an ordinary model would give the blocks other things than the looped one does: a Chroma block takes its row of the modulation
    by its number, and a HiDream block its layer of the text encoder."""
    return plan.model_type in ('chroma', 'hidream') and any(
        [e.position for e in executions] != list(range(plan.counts[name])) for name, executions in plan.stacks.items())


def ordinary_metadata(metadata, plan):
    out = {k: v for k, v in metadata.items() if k not in (PLAN, BLOCKS)}
    config = json.loads(out['config']) if plan.model_type in ('ltx2', 'ltx_video') and 'config' in out else {}
    if 'num_layers' in (config.get('transformer') or {}):
        # The number of blocks, which ComfyUI takes before what it counts.
        config['transformer']['num_layers'] = len(plan.stacks['blocks'])
        out['config'] = json.dumps(config)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--looped', type=Path, required=True, help='the model.safetensors of a [loop] run, or its folder')
    parser.add_argument('--out', type=Path, required=True, help='the file to write; a folder for Iris-3B')
    parser.add_argument('--config', type=Path, help='Iris-3B: a config.yaml other than the one beside the looped model')
    args = parser.parse_args(argv)
    source = args.looped / 'model.safetensors' if args.looped.is_dir() else args.looped
    with safetensors.safe_open(str(source), framework='pt') as f:
        metadata = f.metadata() or {}
    if PLAN not in metadata or BLOCKS not in metadata:
        raise SystemExit(f'{source} is not a looped model of diffusion-pipe: its metadata has no plan')
    plan = LoopPlan.from_json(metadata[PLAN])
    if plan.model_type != 'iris' and args.config is not None:
        raise SystemExit('--config is for Iris-3B alone')
    if plan.model_type == 'iris' and args.config is None:
        args.config = source.parent / 'config.yaml'
        if not args.config.is_file():
            raise SystemExit(f'{args.config} does not exist: give the config.yaml of the original Iris with --config')
    if goes_by_number(plan):
        raise SystemExit(f'{source}: a block of {plan.model_type} reads the condition by its number, and the blocks of an ordinary model with '
                         f'these passes would have other numbers than those they stand for ({"; ".join(plan.describe())}). ComfyUI runs it with '
                         "the node in tools/comfyui_looped, with memory = 'expanded' if every pass needs its own matrices.")
    target = args.out / 'model.safetensors' if plan.model_type == 'iris' else args.out
    if target.exists():
        raise SystemExit(f'{target} exists: give another --out')
    target.parent.mkdir(parents=True, exist_ok=True)
    places = json.loads(metadata[BLOCKS])
    try:
        weights = expand(safetensors.torch.load_file(source), plan, {name: place['path'] for name, place in places.items()})
    except ValueError as e:
        raise SystemExit(str(e)) from None
    # A matrix of a block that runs again as it is belongs to several names.
    weights = {name: value.contiguous().clone() for name, value in weights.items()}
    safetensors.torch.save_file(weights, target, metadata=ordinary_metadata(metadata, plan))
    if args.config is not None:
        (args.out / 'config.yaml').write_text(iris_config(args.config, plan))
    print(f'{target}: {sum(w.numel() for w in weights.values()) / 1e6:,.1f}M parameters; ' + '; '.join(plan.describe()))


if __name__ == '__main__':
    main()
