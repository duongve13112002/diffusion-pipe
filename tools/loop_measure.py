"""Finds out which blocks of a model can run in a loop, on the real model and the data of your training config. Any model but SDXL.

    python tools/loop_measure.py --config train.toml --out /volume/loop/search                      # which segments, which plans
    python tools/loop_measure.py --config train.toml --out /volume/loop/search --trial_steps 500    # and trains the best three of them
    python tools/loop_measure.py --config train.toml --out /volume/loop/mine --no-search --tables my_loop.toml   # a [loop] table of yours
    python tools/loop_measure.py --config train.toml --out /volume/loop/trained --no-search --looped /runs/x/epoch3/model.safetensors

The config is one for train.py: [model] and dataset are what counts, and an eval dataset is taken for the probes when there is one.
Everything a run puts on the model ([adapter], [teacher], [fp8_training], ...) is left out while it is measured.

1. Every segment of --lengths blocks, from every block on, is looped alone at every rank and compared with the original by the
   output of the whole model.
2. The segments that together save --savings of the parameters for the smallest error are put together, and measured as a whole.
3. With --trial_steps the best plans are trained that long by train.py as your config says, and measured again. What a plan is worth
   before training does not always say what it is worth after.

It writes report.txt, results.json and plan_01.toml, plan_02.toml, ... with [loop] tables to paste into a training config; with --no-search
compared.txt and compared.json. The trained plans are in trials/, those of a call with --no-search in compared_trials/. Every GPU takes a part of the work and holds the whole model (--num_gpus). A search that was stopped goes on
where it was with the same --out.
"""

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import toml

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from utils.loop.search import table_of  # noqa: E402


def visible_gpus():
    """CUDA_VISIBLE_DEVICES as a list, None without it."""
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    return [v.strip() for v in visible.split(',')] if visible else None


def train_py(arguments, gpus):
    """(the command that starts train.py on the first `gpus` GPUs of this machine that are visible, its environment)"""
    # The launcher deletes the variable and takes the GPUs from 0 on when it gets --num_gpus, and follows it without.
    visible = visible_gpus()
    environment = {**os.environ, 'CUDA_VISIBLE_DEVICES': ','.join(visible[:gpus])} if visible else dict(os.environ)
    with socket.socket() as free:
        free.bind(('127.0.0.1', 0))
        port = free.getsockname()[1]
    return [sys.executable, '-m', 'deepspeed.launcher.runner', *([] if visible else [f'--num_gpus={gpus}']), f'--master_port={port}',
            str(REPO / 'train.py'), '--deepspeed', *map(str, arguments)], environment


def start(arguments, gpus):
    command, environment = train_py(arguments, gpus)
    print('+', ' '.join(command), flush=True)
    code = subprocess.run(command, env=environment).returncode
    if code:
        raise SystemExit(f'train.py ended with status {code}')


def measure(config, out, gpus, options):
    out.mkdir(parents=True, exist_ok=True)
    file = out / 'options.json'
    file.write_text(json.dumps({'out': str(out), **options}))
    start(['--config', config, '--loop_measure', file], gpus)
    return json.loads((out / ('results.json' if options['search'] else 'compared.json')).read_text())


def chosen_plans(plans, count):
    """The plans to train: those with a smaller error than every plan that is not larger, evenly over their sizes."""
    front = []
    for p in sorted(plans, key=lambda p: (p['size'], p['error'])):
        if not front or p['error'] < front[-1]['error']:
            front.append(p)
    if len(front) <= count:
        return front
    if count == 1:
        return [front[len(front) // 2]]
    return [front[round(i * (len(front) - 1) / (count - 1))] for i in range(count)]


def trial_config(config, table, steps, folder):
    """The training config with [loop], for so many steps, that writes into `folder` and saves once."""
    config = json.loads(json.dumps(config))
    for key in [k for k in config if k.startswith(('save_every', 'checkpoint_every', 'keep_last'))] + [
            'adapter', 'rl', 'turbo', 'preview', 'monitoring', 'resume_from_checkpoint', 'eval_every_n_epochs', 'eval_every_n_steps',
            'eval_every_n_examples']:
        config.pop(key, None)
    # Past what any dataset needs: max_steps ends the run.
    config.update(output_dir=str(folder), max_steps=steps, epochs=10 ** 6, save_every_n_steps=steps, eval_before_first_step=False)
    config['loop'] = {**{k: v for k, v in config.get('loop', {}).items() if k in ('train', 'feature_weight', 'data_weight')}, **table}
    if config['loop'].get('train') == 'lora':
        from utils.loop.config import check_plan, parse
        if not check_plan(parse(config)):
            print("[loop] train = 'lora' is ignored in the trial of a plan with rank 0: its passes have nothing of their own to train. "
                  'All of its weights are trained.')
            del config['loop']['train']
    return config


def train_trial(config, folder, gpus):
    """The model file of a finished trial; one that an earlier start finished is taken as it is."""
    def saved():
        return sorted(folder.glob('run/*/step*/model.safetensors'))
    file = folder / 'config.toml'
    text = toml.dumps(config)
    if not (saved() and file.is_file() and file.read_text() == text):
        # Only what this tool wrote: an unfinished trial, or one of another plan.
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        file.write_text(text)
        start(['--config', file], gpus)
    # The checkpoint to go on from is several times the size of the model, and nobody goes on from a trial.
    for checkpoint in folder.glob('run/*/global_step*'):
        shutil.rmtree(checkpoint)
    if not saved():
        raise SystemExit(f'{folder}: the trial wrote no model.safetensors')
    return saved()[-1]


def numbers(kind):
    def parse(text):
        try:
            return [kind(v) for v in text.split(',') if v.strip()]
        except ValueError:
            raise argparse.ArgumentTypeError(f'{text!r} is not a list like 2,3,4')
    return parse


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', required=True, help='a training config of the model')
    parser.add_argument('--out', required=True, type=Path, help='folder for the results')
    parser.add_argument('--num_gpus', type=int, help='default: all that are visible')
    parser.add_argument('--samples', type=int, default=4, help='samples of the dataset for the single segments')
    parser.add_argument('--final_samples', type=int, default=16, help='samples for whole models')
    parser.add_argument('--levels', type=numbers(float), default=[0.1, 0.35, 0.65, 0.9], help='noise levels, as quantiles of what the config trains')
    parser.add_argument('--lengths', type=numbers(int), default=[2, 3, 4, 6, 8, 12, 16], help='how many blocks of the original a segment stands for')
    parser.add_argument('--sizes', type=numbers(int), default=[1], help='how many blocks a segment keeps: 1,2 also tries two that take turns')
    parser.add_argument('--ranks', type=numbers(int), help="of the passes' LoRAs, 0 for none. Default: 0 and a 32nd, a 16th and an 8th of the width")
    parser.add_argument('--limit', type=float, default=0.3, help='a segment past this error is not tried longer')
    parser.add_argument('--savings', type=numbers(float), default=[0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5], help='parts of the parameters to save')
    parser.add_argument('--no-search', dest='search', action='store_false', help='only what --tables and --looped name')
    parser.add_argument('--tables', nargs='*', default=[], help='TOML files with a [loop] table to measure as well. --trial_steps trains them with --no-search, else the plans it found')
    parser.add_argument('--looped', nargs='*', default=[], help='trained looped models (model.safetensors) to compare with the original')
    parser.add_argument('--trial_steps', type=int, default=0, help='train the best plans for so many steps and measure them again')
    parser.add_argument('--trials', type=int, default=3, help='how many plans --trial_steps trains')
    args = parser.parse_args(argv)
    if args.num_gpus is None:
        import torch
        args.num_gpus = torch.cuda.device_count()
    if args.num_gpus < 1:
        parser.error('no GPU is visible')
    if not all(v.isdecimal() for v in visible_gpus() or ()):
        parser.error("CUDA_VISIBLE_DEVICES names GPUs by an ID, and DeepSpeed's launcher takes numbers only")
    if min([args.samples, args.final_samples, *args.sizes]) < 1 or min(args.lengths, default=0) < 2 or not args.levels:
        parser.error('--samples, --final_samples and --sizes start at 1, --lengths at 2, and --levels needs one at least')
    if not all(0 < v < 1 for v in [*args.levels, *args.savings]):
        parser.error('--levels and --savings are between 0 and 1')
    if not args.search and not args.tables and not args.looped:
        parser.error('--no-search leaves nothing to measure without --tables or --looped')
    if missing := [p for p in [args.config, *args.tables, *args.looped] if not os.path.isfile(p)]:
        parser.error(f'no such file: {", ".join(map(str, missing))}')
    try:
        tables = [table_of(p) for p in args.tables]
    except ValueError as e:
        parser.error(str(e))
    config = toml.load(args.config)
    args.out = args.out.resolve()
    common = {'samples': args.samples, 'final_samples': args.final_samples, 'levels': args.levels}
    results = measure(args.config, args.out, args.num_gpus, {
        **common, 'lengths': args.lengths, 'sizes': args.sizes, 'ranks': args.ranks, 'limit': args.limit, 'savings': args.savings,
        'search': args.search, 'tables': [os.path.abspath(p) for p in args.tables], 'files': [os.path.abspath(p) for p in args.looped]})
    if not args.trial_steps:
        return
    chosen = chosen_plans(results['plans'], args.trials) or [
        {'table': table} for table in tables][:args.trials]
    if not chosen:
        raise SystemExit('no plan to train: no combination of segments saves what --savings asks for. See report.txt')
    # A search in the same folder keeps the trials of its own plans.
    trials = args.out / ('trials' if args.search else 'compared_trials')
    trained, tables = [], []
    for i, plan in enumerate(chosen, 1):
        folder = trials / str(i)
        trained.append(str(train_trial(trial_config(config, plan['table'], args.trial_steps, folder / 'run'), folder, args.num_gpus)))
        table = folder / 'loop.toml'
        table.write_text(toml.dumps({'loop': plan['table']}))
        tables.append(str(table))
    print(f'\nThe plans before training and after {args.trial_steps} steps:')
    measure(args.config, trials / 'measured', args.num_gpus, {**common, 'search': False, 'tables': tables, 'files': trained})


if __name__ == '__main__':
    main()
