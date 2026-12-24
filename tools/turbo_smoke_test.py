"""Do the [turbo] methods work on this machine? To run before a real run; nothing is downloaded and no model is saved.

Without --config: a tiny MOSS-Image with random weights and eight small pictures (half of them with reference images) goes
through the real train.py, on your GPUs. A few minutes. It checks that

  * pfm and piflow, with both of its policies, learn: what they lower falls, with a full fine-tune and with a LoRA;
  * dmd trains both of its networks, and the pictures of the few-step model stay in range;
  * two pipeline stages give the steps of one, where there are two GPUs;
  * a run goes on from its checkpoint.

    python tools/turbo_smoke_test.py
    python tools/turbo_smoke_test.py --num_gpus 8 --methods dmd
    python tools/turbo_smoke_test.py --cpu                                  # no GPU

With --config: your own model and dataset, a few optimizer steps of each method, stopped before anything is saved. It
checks the numbers of the first steps, and tells the time of a step and the peak GPU memory. A method the config was not
written for runs with that method's defaults. pfm needs its DINOv2 (downloaded once from Hugging Face, or [turbo] dino_model).

    python tools/turbo_smoke_test.py --config my_turbo.toml --methods dmd
    python tools/turbo_smoke_test.py --config my_turbo.toml                 # every method

A few steps on a real model show that it runs and fits, not that it gets better: for that look at the previews of a real
run. One node: on several, start train.py with your config and a small max_steps.

Exit status 0 when every check passed. The logs stay in --logs."""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from tools.rl_smoke_test import GpuMemory, main_with, step_lines, tiny_run, write_backbone  # noqa: E402

METHODS = ('dmd', 'pfm', 'piflow', 'gmflow')
# What each one lowers, and by how much of itself in LEARNING_STEPS; dmd has no such number.
LOWERS = {'pfm': 'loss', 'piflow': 'teacher_gap', 'gmflow': 'teacher_gap'}
LEARNING_STEPS = 40
LEAST_FALL = 0.05


def table_of(method):
    return {'method': 'piflow', 'policy': 'gmflow'} if method == 'gmflow' else {'method': method}


def problems_of(method, lines, whole=True):
    """What is wrong with the numbers of a run's steps."""
    if not lines:
        return ['no step was trained']
    problems = [f'step {line["step"]}: {key} is {value}' for line in lines for key, value in line.items() if not math.isfinite(value)]
    if not any(line.get('grad_norm', 0) > 0 for line in lines):
        problems.append('grad_norm is 0 in every step: nothing is trained')
    if problems or not whole:
        return problems
    if method == 'dmd':
        if not all(line.get('fake_loss', 0) > 0 for line in lines):
            problems.append('the auxiliary network is not trained: no fake_loss')
        first, last = lines[0]['x0_std'], lines[-1]['x0_std']
        if not first / 3 < last < first * 3:
            problems.append(f'the pictures leave their range: their standard deviation goes from {first:.3g} to {last:.3g}')
    elif len(lines) >= LEARNING_STEPS:
        first, last = ends(method, lines)
        if last > first * (1 - LEAST_FALL):
            problems.append(f'{LOWERS[method]} does not fall ({first:.4g} -> {last:.4g})')
    return problems


def ends(method, lines):
    values = [line[LOWERS[method]] for line in lines]
    some = max(1, len(values) // 5)
    return statistics.mean(values[:some]), statistics.mean(values[-some:])


def write_networks(folder):
    """What pfm compares pictures with, tiny and random."""
    import safetensors.torch
    import torch
    from utils.turbo.perceptual import VGG_CHANNELS
    torch.manual_seed(0)
    state, index, before = {}, 0, 3
    for stage, widths in enumerate(VGG_CHANNELS):
        index += stage > 0
        for width in widths:
            state[f'features.{index}.weight'] = torch.randn(width, before, 3, 3) * (2 / (9 * before)) ** 0.5
            state[f'features.{index}.bias'] = torch.zeros(width)
            index, before = index + 2, width
    safetensors.torch.save_file(state, Path(folder) / 'vgg.safetensors')
    write_backbone(Path(folder) / 'dino')


def tiny_options(method, updates, networks, turbo=None, **keys):
    table = {'steps': 2, **table_of(method)}
    if method == 'dmd':
        table |= {'fake_updates': 2, 'fake_warmup': 2}
    elif method == 'pfm':
        table |= {'lpips_model': str(Path(networks) / 'vgg.safetensors'), 'dino_model': str(Path(networks) / 'dino'), 'lpips_size': 64,
                  'dino_size': 56}
    elif method == 'gmflow':
        table |= {'components': 4, 'policy_substeps': 16}
    model = {'sample_uncond_skip_layers': [1], 'sample_slg_layers': [], **keys.pop('model', {})}
    return {'eval_datasets': [], 'eval_before_first_step': False, 'epochs': 1000, 'max_steps': updates, 'save_every_n_epochs': 100000,
            'checkpoint_every_n_epochs': 100000, 'micro_batch_size_per_gpu': 2, 'gradient_accumulation_steps': 2,
            'optimizer': {'type': 'adamw', 'lr': 1e-3}, 'turbo': {**table, **(turbo or {})}, 'model': model, **keys}


# Of the tiny model there is a full fine-tune and a LoRA, which needs a higher learning rate to get as far.
TRAINED = {'full': {}, 'lora': {'adapter': {'type': 'lora', 'rank': 8, 'dtype': 'float32'},
                                'optimizer': {'type': 'adamw', 'lr': 1e-2}}}


def tiny_checks(runner, folder):
    if 'pfm' in runner.args.methods:
        print(f'{"...":>7}  {"":<22} writing the tiny networks pfm compares pictures with', flush=True)
        write_networks(folder)

    def go(name, method, updates, *flags, **keys):
        fine, text = tiny_run(runner, folder, name, tiny_options(method, updates, folder, **keys), *flags)
        return [] if fine else [runner.unfinished(name)], step_lines(text), text
    for method in runner.args.methods:
        for trained in runner.args.train:
            name = f'{method}_{trained}'
            problems, lines, text = go(name, method, LEARNING_STEPS if method in LOWERS else 6, **TRAINED[trained])
            problems += problems_of(method, lines)
            note = ''
            if not problems:
                first, last = ends(method, lines) if method in LOWERS else (lines[0]['x0_std'], lines[-1]['x0_std'])
                note = f'learns: {LOWERS[method]} {first:.4g} -> {last:.4g}' if method in LOWERS else \
                    f'trains both networks; standard deviation of its pictures {first:.3g} -> {last:.3g}'
            runner.report(name, problems, text, note)
    method = runner.args.methods[0]
    problems, _, text = go('resume', method, 2)
    if not problems:
        problems, lines, text = go('resume', method, 4, '--resume_from_checkpoint')
        numbers = [line['step'] for line in lines]
        if numbers != [3, 4]:
            problems.append(f'the resumed run trained the steps {numbers}, not [3, 4]')
    runner.report('resume', problems, text, '' if problems else 'goes on at step 3')
    if runner.args.num_gpus == 2:
        one, two = [go(f'stages_{stages}', method, 2, pipeline_stages=stages) for stages in (1, 2)]
        problems = one[0] + two[0]
        # One stage on two GPUs is two replicas: other pictures, so only that both train can be compared.
        problems += problems_of(method, one[1]) + problems_of(method, two[1])
        runner.report('pipeline_stages', problems, two[2], '' if problems else 'two stages train as well as two replicas')


def shortened(config, method, args, replicas, output_dir):
    """The user's config for a few steps of `method`."""
    from utils.turbo.config import DEFAULTS
    config = json.loads(json.dumps(config))
    table = config.get('turbo', {})
    wanted = table_of(method)
    if any(table.get(key, default) != wanted.get(key, default) for key, default in (('method', 'dmd'), ('policy', 'stock'))):
        table = {key: value for key, value in table.items() if key in DEFAULTS and key != 'sampler'}
    config['turbo'] = {**table, **wanted}
    if method == 'dmd':
        # Both networks from the first step on.
        config['turbo']['fake_warmup'] = 1
    for key in list(config):
        if key.startswith(('save_every_', 'checkpoint_every_', 'keep_')) or key in ('preview', 'monitoring', 'rl'):
            del config[key]
    never = 10 ** 9
    config.update({'output_dir': str(output_dir), 'steps_per_print': 1, 'epochs': never, 'save_every_n_steps': never,
                   'eval_datasets': [], 'eval_before_first_step': False, 'save_on_sigterm': False, 'max_steps': args.steps + 1000})
    return config


def config_checks(runner, folder):
    import toml
    args = runner.args
    config = toml.loads(args.config.read_text())
    replicas = max(1, args.num_gpus // config.get('pipeline_stages', 1))
    for method in args.methods:
        path = folder / f'{method}.toml'
        path.write_text(toml.dumps(shortened(config, method, args, replicas, folder / method)))
        with GpuMemory(runner.gpus) as memory:
            fine, text = runner.run(method, REPO / 'train.py', '--deepspeed', '--config', path, until=args.steps)
        lines = step_lines(text)
        problems = ([] if fine else [runner.unfinished(method)]) + problems_of(method, lines)
        notes = [f'{LOWERS[method]} {lines[-1][LOWERS[method]]:.4g}'] if method in LOWERS and lines and not problems else []
        if method == 'gmflow' and "policy = 'gmflow' ignored" in text:
            notes.append("this model has no place for the mixture: policy = 'stock' was run")
        times = [line['step_time'] for line in lines if 'step_time' in line and line['step'] > 1]
        if times:
            notes.append(f'{statistics.median(times):.1f} s per step')
        if memory.most:
            notes.append(f'peak {memory.most / 1024:.1f} GB on the fullest GPU')
        runner.report(method, problems, text, ', '.join(notes))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, help='your training config, with or without [turbo] (default: a tiny random model)')
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS),
                        help="gmflow is piflow with policy = 'gmflow' (default: all)")
    parser.add_argument('--train', nargs='+', choices=list(TRAINED), default=list(TRAINED),
                        help='without --config: what is trained, every weight and / or a LoRA (default: both)')
    main_with(parser, tiny_checks, config_checks, 'turbo_smoke_', steps=3)


if __name__ == '__main__':
    main()
