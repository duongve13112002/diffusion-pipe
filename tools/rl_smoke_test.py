"""Do the [rl] methods work on this machine? To run before a real run; nothing is downloaded and no model is saved.

Without --config: a tiny MOSS-Image with random weights and eight small pictures (half of them with reference images) goes
through the real train.py, on your GPUs. A few minutes. It checks that

  * rdm, art, nft and grpo learn: each is trained twice, once to make bright pictures and once to make dark ones, and the
    two have to end up apart in the right direction, with a full fine-tune and with a LoRA;
  * spin learns to prefer the dataset's pictures to the model's own;
  * the rewards candor, adversarial (a tiny random backbone) and vlm (a mock endpoint on this machine) give scores;
  * a run goes on from its checkpoint.

    python tools/rl_smoke_test.py
    python tools/rl_smoke_test.py --num_gpus 8 --methods rdm grpo
    python tools/rl_smoke_test.py --cpu                                  # no GPU

With --config: your own model and dataset, a few optimizer steps of each method, stopped before anything is saved. It
checks the numbers a first step has to give, and tells the time of a rollout and the peak GPU memory. The rewards are those
of the config, so a [[rl.vlm]] endpoint that does not answer shows here; --mock_reward scores by brightness instead.

    python tools/rl_smoke_test.py --config my_rl.toml --methods rdm
    python tools/rl_smoke_test.py --config my_rl.toml --mock_reward      # every method
    python tools/rl_smoke_test.py --config my_rl.toml --full_rollout     # rollouts as large as the config's

A few steps on a real model show that it runs and fits, not that it gets better: for that look at the pictures of a real
run. One node: on several, start train.py with your config and a small max_steps.

Exit status 0 when every check passed. The logs stay in --logs."""

import argparse
import base64
import json
import math
import os
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
METHODS = ('rdm', 'art', 'nft', 'grpo', 'spin')
# grpo trains the least of each rollout.
LEARNING_ROLLOUTS = {'rdm': 14, 'art': 14, 'nft': 18, 'grpo': 24}
# Brightness is between 0 and 1. That many rollouts part the two runs by 0.05 to 0.3; without learning they differ by 0.01.
LEAST_DIFFERENCE = 0.025


def bright(images, captions, references):
    """The mock reward: how bright a picture is, from 0 to 1."""
    return [float(image.mean()) / 255 for image in images]


def dark(images, captions, references):
    return [1 - value for value in bright(images, captions, references)]


def mock(name):
    return {'rewards': ['custom'], 'custom': [{'name': 'mock', 'function': f'{Path(__file__).resolve()}:{name}'}]}


def step_lines(text):
    """[{name: value}] of the step lines of a log."""
    found = []
    for number, line in re.findall(r'step (\d+): (loss=.*)', text):
        values = {}
        for key, value in re.findall(r'(\S+?)=(\S+)', line):
            try:
                values[key] = float(value)
            except ValueError:
                pass
        found.append({'step': int(number), **values})
    return found


def first_step_problems(method, lines, most_drift=0.02):
    """What is wrong with the numbers of a run that starts from weights nothing has changed yet. most_drift: how far the training
    forward may be from the rollout's, which rounding alone parts a little (bf16, fp8)."""
    if not lines:
        return ['no step was trained']
    first = lines[0]
    problems = [f'step {line["step"]}: {key} is {value}' for line in lines for key, value in line.items()
                if not math.isfinite(value) and key in ('loss', 'grad_norm')]
    if not first.get('grad_norm', 0) > 0:
        problems.append(f'step 1 has grad_norm {first.get("grad_norm")}: nothing is trained')
    # The first update meets the weights that made the images, so nothing can have moved yet.
    key, value, tolerance = ('loss', math.log(2), 0.02) if method == 'spin' else ('drift', 0.0, most_drift)
    if key not in first or not abs(first[key] - value) <= tolerance:
        problems.append(f'step 1 has {key} = {first.get(key)}, and it has to be {value:.4g} (up to {tolerance} away): the training '
                        'forward does not repeat the prediction the images were made with')
    if first.get('unscored', 0) >= 1:
        problems.append('no image got a score')
    return problems


def error_lines(text):
    """The first few different errors of a log, without the rank that printed them."""
    found = []
    for line in text.splitlines():
        line = re.sub(r'^\[?(rank)?\d+\]?:\s*', '', line).strip()
        if re.match(r'([A-Za-z_][\w.]*(Error|Exception|Interrupt|Unsupported)\b|AssertionError)', line) or 'out of memory' in line:
            found.append(line)
    return list(dict.fromkeys(found))[:3]


class GpuMemory:
    """The most memory used on any of the GPUs while it is entered, as nvidia-smi sees it."""

    def __init__(self, gpus):
        self.gpus, self.most = gpus, None

    def __enter__(self):
        self.done = threading.Event()
        if self.gpus and shutil.which('nvidia-smi'):
            self.thread = threading.Thread(target=self.watch, daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *_):
        self.done.set()

    def watch(self):
        command = ['nvidia-smi', '-i', ','.join(self.gpus), '--query-gpu=memory.used', '--format=csv,noheader,nounits']
        while not self.done.wait(0.5):
            answer = subprocess.run(command, capture_output=True, text=True)
            used = [int(line) for line in answer.stdout.split() if line.isdigit()]
            if used:
                self.most = max(self.most or 0, *used)


def progress_of(text):
    """How far a run is, in a few words, from its log."""
    if steps := step_lines(text):
        return f'step {steps[-1]["step"]}'
    if phases := re.findall(r'\[startup\] (.*?): [\d.]+ s \(', text):
        return f'starting; done: {phases[-1]}'
    return 'starting: every process imports its Python packages, which takes minutes where they are on a network volume'


def tell(name, words):
    # In one piece: two runs go at a time.
    print(f'{"...":>7}  {name:<22} {words}\n', end='', flush=True)


class Runner:
    # Seconds between two words about a run that is still going.
    TELL_EVERY = 30

    def __init__(self, args, gpus):
        self.args, self.gpus = args, gpus
        self.results = []
        self.running, self.leaving = set(), False
        # Why a run was stopped, by its name.
        self.reasons = {}

    def run(self, name, script, *arguments, until=None):
        """Start `script` on every GPU and return (finished, its log). `until` steps: stop it once that many are done."""
        log = self.args.logs / f'{name}.log'
        with socket.socket() as free:
            free.bind(('127.0.0.1', 0))
            port = free.getsockname()[1]
        # DeepSpeed's launcher, in the form that also takes a machine without a GPU.
        devices = self.gpus or [str(i) for i in range(self.args.num_gpus)]
        world = base64.urlsafe_b64encode(json.dumps({'localhost': devices}).encode()).decode()
        command = [sys.executable, '-m', 'deepspeed.launcher.launch', f'--world_info={world}', '--master_addr=127.0.0.1',
                   f'--master_port={port}', '--no_local_rank', str(script), *map(str, arguments)]
        env = {**os.environ, 'TINY_LAUNCH': str(port), 'TINY_DEVICE': 'cuda' if self.gpus else 'cpu'}
        if not self.gpus:
            env['OMP_NUM_THREADS'] = '1'
        started = told = time.monotonic()
        deadline = started + self.args.timeout * 60
        stopped = False
        tell(name, f'started; its log: {log}')
        with open(log, 'w') as out:
            process = subprocess.Popen(command, cwd=REPO, env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        self.running.add(process)
        try:
            while process.poll() is None:
                time.sleep(0.5)
                if self.leaving:
                    break
                now = time.monotonic()
                tells = now - told >= self.TELL_EVERY
                text = log.read_text(errors='replace') if until or tells else ''
                if until and len(step_lines(text)) >= until:
                    stopped = True
                    break
                if tells:
                    told = now
                    tell(name, f'{now - started:.0f} s: {progress_of(text)}')
                if now > deadline:
                    self.reasons[name] = f'stopped after {self.args.timeout:g} minutes (--timeout)'
                    break
        finally:
            self.stop(process)
            self.running.discard(process)
        text = log.read_text(errors='replace')
        if not stopped and re.search(r'exits with return code = -9\b', text):
            self.reasons.setdefault(name, 'one of its processes was killed from outside (signal 9): most often the memory (RAM) limit '
                                          'of the machine or pod')
        return stopped or process.returncode == 0, text

    @staticmethod
    def stop(process):
        """The launcher and everything it started; returns once the GPUs are free for the next run."""
        for sign in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(process.pid, sign)
                end = time.monotonic() + 20
                while time.monotonic() < end:
                    process.poll()
                    # Raises once no process of the group is left.
                    os.killpg(process.pid, 0)
                    time.sleep(0.2)
            except ProcessLookupError:
                return

    def stop_all(self):
        self.leaving = True
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(self.stop, list(self.running)))

    def unfinished(self, name):
        return self.reasons.get(name, 'the run did not finish')

    def report(self, name, problems, text, note=''):
        self.results.append((name, problems))
        print(f'{"FAILED" if problems else "ok":>7}  {name:<22} {note}', flush=True)
        for problem in problems:
            print(f'           - {problem}')
        if problems:
            for line in error_lines(text):
                print(f'           | {line[:400]}')
            print(f'           the whole log: {self.args.logs / f"{name}.log"}')


def tiny_options(method, rollouts, reward, **keys):
    updates = 2 if method in ('rdm', 'art') else 1
    table = {'method': method, 'prompts_per_rollout': 4, 'images_per_prompt': 8, 'steps': 4, 'rollout_batch_size': 8,
             'kl_beta': 0.0, 'save_samples_every': 0, **reward}
    if method == 'spin':
        table = {'method': method, 'prompts_per_rollout': 8, 'steps': 4, 'rollout_batch_size': 8, 'save_samples_every': 0,
                 'beta': 20.0}
    return {'eval_datasets': [], 'eval_before_first_step': False, 'epochs': 1000, 'max_steps': rollouts * updates,
            'save_every_n_epochs': 100000, 'checkpoint_every_n_epochs': 100000, 'micro_batch_size_per_gpu': 4,
            'optimizer': {'type': 'adamw', 'lr': 1e-3}, 'rl': table, **keys}


def tiny_run(runner, folder, name, options, *flags):
    return runner.run(name, REPO / 'test/train_tiny_moss.py', folder / name, json.dumps(options), *flags)


# Of the tiny model there is a full fine-tune and a LoRA, which needs a higher learning rate to get as far.
TRAINED = {'full': {}, 'lora': {'adapter': {'type': 'lora', 'rank': 8, 'dtype': 'float32'},
                                'optimizer': {'type': 'adamw', 'lr': 1e-2}}}


def check_learning(runner, folder, method, trained):
    ends, problems, text = {}, [], ''

    def start(aim):
        return tiny_run(runner, folder, f'{method}_{trained}_{aim}',
                        tiny_options(method, LEARNING_ROLLOUTS[method], mock(aim), **TRAINED[trained]))
    with ThreadPoolExecutor(2) as pool:
        try:
            runs = dict(zip(('bright', 'dark'), pool.map(start, ('bright', 'dark'))))
        except BaseException:
            # The pool waits for both before it lets go of a Ctrl-C.
            runner.stop_all()
            raise
    for aim, (fine, text) in runs.items():
        name = f'{method}_{trained}_{aim}'
        lines = step_lines(text)
        problems = ([] if fine else [runner.unfinished(name)]) + first_step_problems(method, lines)
        if problems:
            return runner.report(name, problems, text)
        scores = [line['mock_mean'] for line in lines if 'mock_mean' in line]
        last = statistics.mean(scores[-max(1, len(scores) // 5):])
        ends[aim] = last if aim == 'bright' else 1 - last
    apart = ends['bright'] - ends['dark']
    if apart < LEAST_DIFFERENCE:
        problems.append(f'the run for bright pictures ends at brightness {ends["bright"]:.3f}, the one for dark ones at '
                        f'{ends["dark"]:.3f}: it does not learn')
    runner.report(f'{method}_{trained}', problems, text, f'learns: brightness {ends["bright"]:.3f} when bright is rewarded, '
                                                         f'{ends["dark"]:.3f} when dark is')


def check_spin(runner, folder, trained):
    fine, text = tiny_run(runner, folder, f'spin_{trained}', tiny_options('spin', 30, {}, **TRAINED[trained]))
    lines = step_lines(text)
    problems = ([] if fine else [runner.unfinished(f'spin_{trained}')]) + first_step_problems('spin', lines)
    note = ''
    if not problems:
        first, last = lines[0]['loss'], statistics.mean(line['loss'] for line in lines[-5:])
        note = f'learns: loss {first:.3f} -> {last:.3f}'
        if last > first - 0.01:
            problems.append(f'the loss does not fall ({first:.3f} -> {last:.3f})')
    runner.report(f'spin_{trained}', problems, text, note)


def write_backbone(path):
    import torch
    from transformers import Dinov2Config, Dinov2Model
    torch.manual_seed(0)
    Dinov2Model(Dinov2Config(hidden_size=48, num_hidden_layers=2, num_attention_heads=2, mlp_ratio=2, image_size=56,
                             patch_size=14)).save_pretrained(path)


def check_rewards(runner, folder, method):
    sys.path.insert(0, str(REPO))
    write_backbone(folder / 'backbone')
    from test.test_rl_vlm import FakeServer
    server = FakeServer()
    rewards = {
        'candor': {'rewards': ['candor'], 'candor': {'probes': 2, 'levels': [0.6]}},
        'adversarial': {'rewards': ['adversarial'],
                        'adversarial': {'backbone': str(folder / 'backbone'), 'size': 56, 'warmup_steps': 4, 'head_steps': 2}},
        'vlm': {'rewards': ['vlm'], 'vlm': [{'model': 'judge', 'endpoints': [server.url]}]},
    }
    try:
        for kind, reward in rewards.items():
            fine, text = tiny_run(runner, folder, f'reward_{kind}', tiny_options(method, 3, reward))
            lines = step_lines(text)
            problems = ([] if fine else [runner.unfinished(f'reward_{kind}')]) + first_step_problems(method, lines)
            # candor compares images with each other: its scores have mean 0, and it logs what they were made from.
            score = lines[-1].get('candor_raw' if kind == 'candor' else f'{kind}_mean', math.nan) if lines else math.nan
            if not problems and not math.isfinite(score):
                problems.append('its mean score is not in the log')
            runner.report(f'reward_{kind}', problems, text, '' if problems else f'mean score {score:.4g}')
    finally:
        server.stop()


def check_resume(runner, folder, method):
    options = tiny_options(method, 2, mock('bright'))
    fine, text = tiny_run(runner, folder, 'resume', options)
    last = options['max_steps']
    problems = [] if fine else [runner.unfinished('resume')]
    if fine:
        options['max_steps'] += 2
        fine, text = tiny_run(runner, folder, 'resume', options, '--resume_from_checkpoint')
        steps = [line['step'] for line in step_lines(text)]
        if not fine or steps != [last + 1, last + 2]:
            problems.append(f'the resumed run trained the steps {steps}, not {[last + 1, last + 2]}')
    runner.report('resume', problems, text, '' if problems else f'goes on at step {last + 1}')


def tiny_checks(runner, folder):
    for method in runner.args.methods:
        for trained in runner.args.train:
            if method == 'spin':
                check_spin(runner, folder, trained)
            else:
                check_learning(runner, folder, method, trained)
    method = next((method for method in runner.args.methods if method != 'spin'), 'rdm')
    check_rewards(runner, folder, method)
    check_resume(runner, folder, method)


# What only fits the method the config was written for.
PER_METHOD = ('updates_per_rollout', 'train_steps', 'kl_beta', 'eta', 'kernel', 'bandwidth', 'features', 'features_weight',
              'features_layer', 'features_sigma', 'beta', 'old_decay_step', 'old_decay_max', 'clip_range', 'guard',
              'refresh_every')


def shortened(config, method, args, replicas, output_dir):
    """The user's config for a few steps of `method`."""
    config = json.loads(json.dumps(config))
    table = config.setdefault('rl', {})
    before = table.get('method', 'rdm')
    if before != method:
        for key in PER_METHOD:
            table.pop(key, None)
    table['method'] = method
    if not args.full_rollout:
        table['prompts_per_rollout'] = 2 * replicas
        # As many images at once as in the real run: that is what the memory depends on.
        table['images_per_prompt'] = max(4, table.get('rollout_batch_size', 4))
        if method == 'spin':
            table.pop('images_per_prompt')
    elif before != method and 'spin' in (before, method):
        # spin counts pairs with a real image, the others a group to compare: the number for one says nothing about the other.
        for key in ('prompts_per_rollout', 'images_per_prompt'):
            table.pop(key, None)
    if method == 'spin':
        table.pop('rewards', None)
    elif args.mock_reward:
        table.update(mock('bright'))
    if method != 'spin' and 'adversarial' in table.get('rewards', ['adversarial'] if table.get('real_images', True) else []):
        # With so few pictures the head would warm up for longer than the test lasts.
        table.setdefault('adversarial', {})['warmup_steps'] = 1
    table['save_samples_every'] = 0
    for key in list(config):
        if key.startswith(('save_every_', 'checkpoint_every_', 'keep_')) or key in ('preview', 'monitoring'):
            del config[key]
    never = 10 ** 9
    config.update({'output_dir': str(output_dir), 'steps_per_print': 1, 'epochs': never, 'save_every_n_steps': never,
                   'eval_datasets': [], 'eval_before_first_step': False, 'save_on_sigterm': False,
                   'max_steps': args.steps + 1000})
    return config


def config_checks(runner, folder):
    import toml
    args = runner.args
    config = toml.loads(args.config.read_text())
    replicas = max(1, args.num_gpus // config.get('pipeline_stages', 1))
    for method in args.methods:
        if method == 'spin' and not config.get('rl', {}).get('real_images', True):
            print(f'{"skipped":>7}  {method:<22} [rl] real_images = false, and spin learns from the dataset\'s own pictures', flush=True)
            continue
        short = shortened(config, method, args, replicas, folder / method)
        path = folder / f'{method}.toml'
        path.write_text(toml.dumps(short))
        with GpuMemory(runner.gpus) as memory:
            fine, text = runner.run(method, REPO / 'train.py', '--deepspeed', '--config', path, until=args.steps)
        lines = step_lines(text)
        problems = ([] if fine else [runner.unfinished(method)]) + first_step_problems(method, lines, 0.05)
        notes = [f'drift of step 1 {lines[0]["drift"]:.2g}'] if lines and 'drift' in lines[0] else []
        if lines and 'rollout_seconds' in lines[-1]:
            notes.append(f'{lines[-1]["rollout_seconds"]:.1f} s per rollout')
        times = [line['step_time'] for line in lines if 'step_time' in line and line['step'] > 1]
        if times:
            notes.append(f'{statistics.median(times):.1f} s per step')
        if memory.most:
            notes.append(f'peak {memory.most / 1024:.1f} GB on the fullest GPU')
        runner.report(method, problems, text, ', '.join(notes))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, help='your training config, with or without [rl] (default: a tiny random model)')
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    parser.add_argument('--train', nargs='+', choices=list(TRAINED), default=list(TRAINED),
                        help='without --config: what is trained, every weight and / or a LoRA (default: both)')
    parser.add_argument('--full_rollout', action='store_true',
                        help='with --config: keep its prompts_per_rollout and images_per_prompt (default: 2 prompts per replica '
                             'and 4 images each)')
    parser.add_argument('--mock_reward', action='store_true', help='with --config: score by brightness, not with its rewards')
    main_with(parser, tiny_checks, config_checks, 'rl_smoke_', 3, ('full_rollout', 'mock_reward'))


def main_with(parser, tiny_checks, config_checks, prefix, steps, config_only=()):
    """The rest of the command line, and the checks. config_only: options that mean nothing without --config."""
    parser.add_argument('--num_gpus', type=int, help='default: all visible GPUs with --config, else at most 2')
    parser.add_argument('--steps', type=int, default=steps, help='with --config: optimizer steps of each method')
    parser.add_argument('--cpu', action='store_true', help='the tiny model on the CPU')
    parser.add_argument('--logs', type=Path, help='folder for the logs (default: a new one in the temporary directory)')
    parser.add_argument('--timeout', type=float, default=60, help='minutes after which a run counts as stuck')
    args = parser.parse_args()
    if not args.config:
        try:
            import pytest  # noqa: F401
        except ImportError:
            sys.exit('The tiny model comes from the repository\'s tests, which need pytest: pip install pytest')
        if missing := [option for option in config_only if getattr(args, option)]:
            sys.exit(f'--{missing[0]} goes with --config')
    elif args.cpu:
        sys.exit('--cpu is for the tiny model: --config needs GPUs')
    elif not args.config.is_file():
        sys.exit(f'There is no {args.config}')

    gpus = []
    if not args.cpu:
        # Counted by another process: this one must not hold any memory on them.
        count = int(subprocess.run([sys.executable, '-c', 'import torch; print(torch.cuda.device_count())'],
                                   capture_output=True, text=True, check=True).stdout.split()[-1])
        if not count:
            sys.exit('No GPU is visible. --cpu runs the tiny model on the CPU.')
        visible = os.environ.get('CUDA_VISIBLE_DEVICES')
        gpus = visible.split(',')[:count] if visible else [str(i) for i in range(count)]
        args.num_gpus = args.num_gpus or (count if args.config else min(count, 2))
        if args.num_gpus > count:
            sys.exit(f'--num_gpus {args.num_gpus}, and {count} are visible')
        gpus = gpus[:args.num_gpus]
    args.num_gpus = args.num_gpus or 1
    args.logs = args.logs or Path(tempfile.mkdtemp(prefix=f'{prefix}logs_'))
    args.logs = args.logs.resolve()
    args.logs.mkdir(parents=True, exist_ok=True)
    print(f'{args.num_gpus} {"GPU(s)" if gpus else "CPU process(es)"}; logs in {args.logs}', flush=True)
    runner = Runner(args, gpus)
    # As Ctrl-C does: leave through what is below, which stops the runs. They are in process groups of their own.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(128 + signal.SIGTERM))
    with tempfile.TemporaryDirectory(prefix=prefix) as folder:
        try:
            (config_checks if args.config else tiny_checks)(runner, Path(folder))
        finally:
            runner.stop_all()
    failed = [name for name, problems in runner.results if problems]
    print()
    print(f'FAILED: {", ".join(failed)}' if failed else 'OK: every check passed.')
    sys.exit(bool(failed))


if __name__ == '__main__':
    main()
