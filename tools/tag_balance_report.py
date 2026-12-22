"""What tag_balance would do to a dataset, before a training run: how many images are repeated and how often.

    python tools/tag_balance_report.py --dataset dataset.toml --model iris --round-to-multiple 16
    python tools/tag_balance_report.py --dataset dataset.toml --model iris --round-to-multiple 16 --max-repeat 4 --max-growth 1.5

Reads the dataset.toml of a training run (every [[directory]] with tag_balance = true, or every one when none has it, to
see what turning it on would do), with its tag_balance_* settings, scans the source captions the same way the run does
(the source metadata snapshot of reuse_metadata_cache = true, made now if the run has not made it yet and reused by the
run afterwards; with reuse_metadata_cache = false the metadata of the directory is made first, as the run makes it, and
the captions are read from the files again), and prints the report of each directory. The repeats are stored where the
run reads them, so a run that starts with the same settings does not compute them again. The options override the dataset.toml, to try other settings; a different
setting gives another stored table, nothing the run uses is changed.

--model is the cache directory name of the model that will train (the model's name, lowercase). --round-to-multiple
and --framerate must be the model's (see --help): the source snapshot, and the stored repeats with it, are kept per
value, and the run reads the ones of its own model.
"""

import argparse
import copy
import sys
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
    parser.add_argument('--round-to-multiple', type=int, required=True,
                        help="The model's pixels_round_to_multiple (models/<model>.py: 16 for most, 32 for Beers, "
                             'HunyuanImage, LTX-Video; Iris: its patch size). The snapshot and the tables are kept per '
                             'value, so a wrong one scans the dataset again for nothing.')
    parser.add_argument('--framerate', type=int, default=None,
                        help="The model's framerate (the `framerate` of its class in models/<model>.py) for a video "
                             'model; leave it out for an image model.')
    parser.add_argument('--max-repeat', type=int, default=None)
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
    import utils.dataset as dataset_module
    from utils.dataset import DirectoryDataset, load_tag_repeats, resolve_table_directories

    # No process group here: this process is the only one.
    dataset_module.is_main_process = lambda *a, **k: True
    overrides = {'tag_balance_max_repeat': args.max_repeat, 'tag_balance_min_tag_count': args.min_tag_count,
                 'tag_balance_target_percentile': args.target_percentile, 'tag_balance_max_growth': args.max_growth}
    # A table gets its path here, as in the run.
    resolve_table_directories(dataset_config)
    candidates = [d for d in dataset_config['directory'] if 'path' in d and 'conversations' not in d]
    enabled = [d for d in candidates if d.get('tag_balance', dataset_config.get('tag_balance', False)) is True]
    if enabled:
        for directory in candidates:
            if not any(directory is d for d in enabled):
                print(f'{directory["path"]}: left out, tag_balance is not true for it.')
    directories, failed = [], False
    for directory in enabled or candidates:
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
        if not ds.reuse_metadata_cache:
            # Its captions are the ones of the media the metadata keeps: the metadata is made first (the run makes it
            # too), and the counting of the tags is left to load_tag_repeats with the other directories.
            ds._tag_pool_owned = True
            ds.cache_metadata(trust_cache=True)
        directories.append(ds)
    print(f'geometry: round_to_multiple={args.round_to_multiple}, framerate={args.framerate}; reading the captions (the '
          'source scan of a directory the run has not scanned yet comes first)', file=sys.stderr, flush=True)
    load_tag_repeats(directories)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
