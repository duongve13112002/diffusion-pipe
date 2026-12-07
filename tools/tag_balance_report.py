"""What tag_balance would do to a dataset, before a training run: how many images are repeated and how often.

    python tools/tag_balance_report.py --dataset dataset.toml --model iris
    python tools/tag_balance_report.py --dataset dataset.toml --model iris --max-repeat 4 --max-growth 1.5

Reads the dataset.toml of a training run (every [[directory]], with its tag_balance_* settings; tag_balance itself is
taken as true here), scans the source captions the same way the run does (the source metadata snapshot of
reuse_metadata_cache = true, made now if the run has not made it yet and reused by the run afterwards), and prints
the report of each directory. The repeats are stored where the run reads them, so a run that starts with the same
settings does not compute them again. The options override the dataset.toml, to try other settings; a different
setting gives another stored table, nothing the run uses is changed.

--model is the cache directory name of the model that will train (the model's name, lowercase).
"""

import argparse
import copy
import sys
import time
from pathlib import Path

import toml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
# See tools/inherit_metadata_cache.py: pin diffusion-pipe's utils package before ComfyUI's can win the name.
import utils.captions  # noqa: E402,F401
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'submodules' / 'ComfyUI'))


def force_comfy_cpu_if_needed():
    import torch
    if torch.cuda.is_available():
        return
    try:
        import comfy.cli_args
    except ImportError:
        return
    comfy.cli_args.args.cpu = True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', required=True, help='The dataset.toml of the run.')
    parser.add_argument('--model', required=True, help="Cache directory name of the model that trains (e.g. 'iris').")
    parser.add_argument('--round-to-multiple', type=int, default=16, help="The model's pixel rounding multiple.")
    parser.add_argument('--framerate', type=int, default=None, help="The model's framerate (video models).")
    parser.add_argument('--max-repeat', type=float, default=None)
    parser.add_argument('--min-tag-count', type=int, default=None)
    parser.add_argument('--target-percentile', type=float, default=None)
    parser.add_argument('--max-growth', type=float, default=None)
    args = parser.parse_args(argv)
    if not Path(args.dataset).is_file():
        parser.error(f'--dataset {args.dataset!r}: no such file; pass the dataset .toml')
    with open(args.dataset) as f:
        dataset_config = toml.load(f)

    print('importing torch, datasets and ComfyUI (can take a minute on network storage)', file=sys.stderr, flush=True)
    force_comfy_cpu_if_needed()
    from utils import tag_balance
    from utils.dataset import DirectoryDataset

    overrides = {'tag_balance_max_repeat': args.max_repeat, 'tag_balance_min_tag_count': args.min_tag_count,
                 'tag_balance_target_percentile': args.target_percentile, 'tag_balance_max_growth': args.max_growth}
    failed = False
    for directory in dataset_config['directory']:
        if 'path' not in directory:
            continue
        config = copy.deepcopy(directory)
        config['tag_balance'] = True
        config.update({key: value for key, value in overrides.items() if value is not None})
        ds = DirectoryDataset(config, copy.deepcopy(dataset_config), args.model, framerate=args.framerate,
                              round_to_multiple=args.round_to_multiple, skip_dataset_validation=True,
                              caches_text_embeddings=False, augment=False)
        if ds.tag_balance is None:
            print(f'{directory["path"]}: tag_balance does not apply (see the warning above).')
            failed = True
            continue
        print(f'{directory["path"]}: reading the captions', file=sys.stderr, flush=True)
        start = time.time()
        snapshot = ds._load_source_snapshot()
        path = ds._tag_repeats_path(snapshot)
        table = ds._compute_tag_repeats(snapshot)
        table.report['seconds'] = time.time() - start
        table.save(path)
        for warning, text in tag_balance.describe(directory['path'], table.report, ds.tag_balance):
            print(('WARNING: ' if warning else '') + text)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
