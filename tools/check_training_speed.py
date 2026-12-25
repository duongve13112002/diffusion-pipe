"""All-in-one check of what makes training fast, for every model type, on one GPU: run it, send back the report.

    python tools/check_training_speed.py                                  # everything but the data, 10-15 minutes
    python tools/check_training_speed.py --data-dir /volume/new_folder    # the data too: about 3 GB there, for a while
    python tools/check_training_speed.py --quick                          # fewer repeats, no model with all of its blocks
    python tools/check_training_speed.py --only real --models wan flux    # some parts, some models

Run from the diffusion-pipe checkout, in the environment you train with, on a GPU nothing else uses: CUDA_VISIBLE_DEVICES=3 python ...
picks one, the first is taken without it. It writes training_speed_check_<host>_<time>.txt (and a
.json of the same results) as it goes; send the .txt back. No model weights are needed and nothing is downloaded.

What it measures, always next to a control:
  gradients  every model, tiny: forward and backward through its own layers with every block checkpointed, half of them
             (activation_checkpointing_fraction = 0.5) and none, for each kind of checkpoint. Control: the same run repeated;
  real       every model at its real width with random weights: time and memory of each kind of block, recomputed and not, and from
             them the whole model by its real number of blocks. Control: the built blocks run as one network, and
             the largest model that has room on this GPU with all of its blocks;
  text       every family of text encoder: 16 captions one at a time, in the groups training makes, and in one batch; padded and
             cut to the longest; rows kept in host memory; the delta rule of Qwen3.5 with and without its loop;
  step       tools/check_step_costs.py: optimizer, clipping, timing, ComfyUI's loader;
  inputs     every model at its real size, batch 4, captions of mixed length: a batch prepared on the CPU and copied, or copied and
             prepared on the GPU (prepare_inputs_on), and what dataloader_pin_memory saves and costs. Control: the CPU's way twice;
  data       (with --data-dir) cached rows and pictures read by 1 to 16 threads. Control: one after the other, twice.

"SLOWER" means that the new way took 3% and 0.5 ms longer or more in the median, and that chance rarely puts so many of its runs above those of its
control (1 time in 20, and so again when repeated; the data is measured once, there 1 in 100; part "step" compares two means, twice). "NOT
CLEAR" means 10% or more in the median while the runs vary too much to say. The report ends with a list of both, after Ctrl-C too. Exit
status 1 when a check failed, 130 after Ctrl-C. --cpu only tries the script itself, on tiny networks.
"""

import argparse
import contextlib
import gc
import io
import json
import logging
import math
import os
import random
import shutil
import statistics
import sys
import tempfile
import time
import traceback
import warnings
import weakref
from functools import partial
from pathlib import Path

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
# Importing bitsandbytes or diffusers can ask the Hub for a file, which waits on a machine without internet.
os.environ.setdefault('HF_HUB_OFFLINE', '1')

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402
from torch.utils._pytree import tree_leaves, tree_map  # noqa: E402

import utils.common  # noqa: E402,F401  (claims the utils package before ComfyUI joins sys.path)
from tools import training_speed_models as models  # noqa: E402
from tools.check_flash_attention import Report, environment  # noqa: E402

GIB = 2 ** 30
PARTS = ('gradients', 'real', 'text', 'step', 'inputs', 'data')
FRACTIONS = (1.0, 0.5, 0.0)
# Bytes a run needs besides the transformer and its activations: the CUDA context, fragmentation, latents.
SPARE = 2 * GIB
# On the disk of --data-dir: what the data part writes, and as much again as a margin.
DATA_NEEDS = 6 * GIB
# GPU memory a check may leave behind: more is a leak, and the checks after it would run out of memory.
LEFT_OVER = GIB // 4
CAPTIONS = [20, 105, 33, 250, 47, 24, 180, 64, 40, 215, 28, 88, 150, 55, 75, 125]


class SpeedReport(Report):
    def __init__(self, out_dir):
        super().__init__(out_dir, prefix='training_speed_check')
        self.slower, self.unclear, self.advice, self.saved, self.pinning = [], [], [], [], []
        self.held = 0   # bytes of GPU memory that earlier checks left behind

    def section(self, title):
        # What is measured so far is on disk, whatever happens to the rest.
        with open(self.json_path, 'w') as f:
            json.dump(self.results, f, indent=1, default=str)
        super().section(title)

    def fail(self, what):
        self.line(f'  FAILED {what}')
        self.record({'failed': what}, False)


def wait(device):
    if device.type == 'cuda':
        torch.cuda.synchronize()


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def gpu_memory():
    """(free, all, held by this process) in bytes."""
    if not torch.cuda.is_available():
        return 0, 0, 0
    return *torch.cuda.mem_get_info(), torch.cuda.memory_allocated()


def timed(ways, repeats, device):
    """({way: seconds of each repeat}, the ways that ran out of memory). All take turns, and their first round is left out."""
    seconds, too_big = {name: [] for name in ways}, []
    for turn in range(repeats + 1):
        for name, run in ways.items():
            if name in too_big:
                continue
            try:
                wait(device)
                started = time.perf_counter()
                run()
                wait(device)
                if turn:
                    seconds[name].append(time.perf_counter() - started)
            except torch.OutOfMemoryError:
                too_big.append(name)
            if name in too_big:
                free_memory()
    return {name: found for name, found in seconds.items() if name not in too_big}, too_big


def chance(way, control):
    """How often chance alone, with no difference between the two, puts the runs of `way` as far above those of `control`."""
    above = sum((a > b) + (a == b) / 2 for a in way for b in control)
    # ways[k][u]: in how many orders of the runs k of them are of `way` and stand above u runs of the control.
    ways = [[1]] + [[0]] * len(way)
    for seen in range(len(way) + len(control)):
        for k in range(min(len(way), seen + 1), 0, -1):
            stands_above = seen - (k - 1)
            if stands_above > len(control):
                continue
            more = [0] * stands_above + ways[k - 1]
            old = ways[k] + [0] * (len(more) - len(ways[k]))
            ways[k] = [a + (more[u] if u < len(more) else 0) for u, a in enumerate(old)]
    counts = ways[len(way)]
    return sum(n for u, n in enumerate(counts) if u >= above) / sum(counts)


TOO_SMALL = 0.5e-3      # seconds that no step of hundreds of milliseconds shows; the times themselves are in the report


def is_slower(way, control, by_chance=0.05):
    apart = min(way) > max(control) or chance(way, control) <= by_chance
    return apart and statistics.median(way) > max(1.03 * statistics.median(control), statistics.median(control) + TOO_SMALL)


def compared(what, name, way, control_name, control):
    """A line for the lists at the end, of seconds."""
    new, old = statistics.median(way) * 1e3, statistics.median(control) * 1e3
    return f'{what}: "{name}" {new:.2f} ms, "{control_name}" {old:.2f} ms ({new / old - 1:+.0%})'


def tell(report, kind, line):
    """On the list of the report's end, and at once: a run that is killed has no end."""
    getattr(report, kind).append(line)
    report.line(f'    {"SLOWER" if kind == "slower" else "NOT CLEAR"} {line}')


def not_clear(way, control):
    return statistics.median(way) >= max(1.1 * statistics.median(control), statistics.median(control) + TOO_SMALL)


def runs_vary(way, control):
    return (f'; runs of {min(way) * 1e3:.2f} to {max(way) * 1e3:.2f} ms against {min(control) * 1e3:.2f} to {max(control) * 1e3:.2f}')


def versus(report, what, ways, repeats, device, judged):
    """timed(), and a line in the report's list for each (way, control) of `judged` that is slower, twice. "<control>, again" is the
    same control a second time: its runs count too."""
    seconds, too_big = timed(ways, repeats, device)

    def runs(found, name, control):
        return found[name], found[control] + found.get(f'{control}, again', [])
    for name, control in judged:
        if name not in seconds or control not in seconds:
            continue
        slower = is_slower(*runs(seconds, name, control))
        if slower or not_clear(*runs(seconds, name, control)):
            again, _ = timed({n: run for n, run in ways.items() if n in (name, control, f'{control}, again')}, 2 * repeats, device)
            if name not in again or control not in again:
                continue
            way, old = runs(again, name, control)
            line = compared(what, name, way, control, old)
            if slower and is_slower(way, old):
                tell(report, 'slower', line)
            elif not_clear(way, old):
                tell(report, 'unclear', line + runs_vary(way, old))
    return {name: statistics.median(found) * 1e3 for name, found in seconds.items()}, too_big


class LiveBytes(TorchDispatchMode):
    """What torch.cuda.memory_allocated and max_memory_allocated say, on the CPU: the bytes of the tensors made since it began."""

    def __init__(self):
        super().__init__()
        self.live = self.peak = 0
        self.known = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.look([args, kwargs], False)
        out = func(*args, **(kwargs or {}))
        self.look(out, True)
        return out

    def look(self, tree, new):
        for t in tree_leaves(tree):
            if not torch.is_tensor(t) or t.device.type != 'cpu':
                continue
            storage = t.untyped_storage()
            if storage._cdata in self.known:
                continue
            size = storage.nbytes() if new else 0
            self.known.add(storage._cdata)
            self.live += size
            self.peak = max(self.peak, self.live)
            weakref.finalize(storage, self.gone, storage._cdata, size)

    def gone(self, key, size):
        self.known.discard(key)
        self.live -= size


class Memory:
    """The allocator's numbers while it is entered."""

    def __init__(self, device):
        self.count = None if device.type == 'cuda' else LiveBytes()

    def __enter__(self):
        if self.count is not None:
            self.count.__enter__()
        return self

    def __exit__(self, *error):
        if self.count is not None:
            self.count.__exit__(*error)

    def now(self):
        return torch.cuda.memory_allocated() if self.count is None else self.count.live

    def peak(self):
        return torch.cuda.max_memory_allocated() if self.count is None else self.count.peak

    def restart(self):
        if self.count is None:
            torch.cuda.reset_peak_memory_stats()
        else:
            self.count.peak = self.count.live


def checkpoint_kinds():
    from utils.unsloth_utils import unsloth_checkpoint
    return {'true': partial(torch.utils.checkpoint.checkpoint, use_reentrant=False),
            'reentrant': partial(torch.utils.checkpoint.checkpoint, use_reentrant=True),
            'unsloth': unsloth_checkpoint}


def checkpointable(net):
    return [type(layer).__name__ in net.pipe.checkpointable_layers for layer in net.layers]


def recomputed(fraction, count):
    """How many of the checkpointable layers activation_checkpointing_fraction keeps checkpointed: the first ones."""
    return math.ceil(fraction * count - 1e-9)


def pipeline_module(net, kind, fraction):
    """The module train.py makes of the layers. kind None: activation_checkpointing = false."""
    from utils.pipeline import ManualPipelineModule
    with contextlib.redirect_stdout(io.StringIO()):
        module = ManualPipelineModule(
            layers=net.layers, num_stages=1, activation_checkpoint_interval=0 if kind is None else 1,
            activation_checkpoint_func=checkpoint_kinds()[kind or 'true'], checkpointable_layers=net.pipe.checkpointable_layers,
            checkpoint_fraction=fraction, mark_first_stage_inputs=kind in ('reentrant', 'unsloth'))
        module._precompute_checkpointable_values()
    return module


def floating_outputs(out):
    return [t for t in tree_leaves(out) if torch.is_tensor(t) and t.is_floating_point() and t.requires_grad]


def forward_backward(module, inputs):
    out = module(tuple(t.clone() for t in inputs))
    sum(t.float().square().mean() for t in floating_outputs(out)).backward()


def gradients_of(net, kind, fraction):
    """({parameter: gradient}, how many layers ran a second time)"""
    params = net.parameters()
    for p in params.values():
        p.grad = None
    module = pipeline_module(net, kind, fraction)
    runs = []
    hooks = [layer.register_forward_pre_hook(lambda *_: runs.append(1)) for layer, flag in zip(net.layers, checkpointable(net)) if flag]
    try:
        forward_backward(module, net.inputs)
    finally:
        for hook in hooks:
            hook.remove()
    return {name: p.grad.float() for name, p in params.items() if p.grad is not None}, len(runs) - len(hooks)


def gradient_errors(found, reference):
    """{parameter: relative difference of its gradient}. A gradient on one side only counts as wrong unless it is zero."""
    whole = torch.stack([g.norm() for g in reference.values()]).norm()
    errors = {}
    for name in found.keys() | reference.keys():
        a, b = found.get(name), reference.get(name)
        a, b = torch.zeros_like(b) if a is None else a, torch.zeros_like(a) if b is None else b
        off = float((a - b).norm() / b.norm().clamp(min=1e-6 * whole))
        errors[name] = off if math.isfinite(off) else math.inf
    return errors


def bf16_rounding(name, net, reference, device):
    """{parameter: how far the gradients are from those with the same weights in float32}"""
    exact = models.build_net(name, dtype=torch.float32, device=device)
    with torch.no_grad():
        for p, q in zip(exact.parameters().values(), net.parameters().values(), strict=True):
            p.copy_(q)
    return gradient_errors(reference, gradients_of(exact, None, 1.0)[0])


def check_gradients(report, name, device):
    notes = []
    net = models.build_net(name, notes, device=device)
    for note in notes:
        report.line(f'  {name}: {note}')
    reference, _ = gradients_of(net, None, 1.0)
    again, _ = gradients_of(net, None, 1.0)
    noise = max(gradient_errors(again, reference).values())
    allowed, rounding = max(1e-2, 3 * noise), None
    count = sum(checkpointable(net))
    ways = [('true', f) for f in FRACTIONS] + [(kind, f) for kind in ('reentrant', 'unsloth') for f in FRACTIONS[:2]]
    cells, wrong = [], []
    for kind, fraction in ways:
        found, runs = gradients_of(net, kind, fraction)
        errors = gradient_errors(found, reference)
        off = max(errors.values())
        cells.append(f'{kind} {fraction:g}: {off:.0e}')
        report.record({'model': name, 'kind': kind, 'fraction': fraction, 'error': off, 'noise': noise, 'recomputed': runs})
        if off > allowed and rounding is None:
            # A reentrant checkpoint adds up the gradients of an activation that goes several ways (SDXL's skip connections) in another
            # order. In bf16 that can move a small gradient by more than a percent, as bf16 itself does.
            rounding = bf16_rounding(name, net, reference, device)
        off, worst = max(((e, p) for p, e in errors.items() if e > max(allowed, 3 * (rounding or {}).get(p, 0))), default=(0, None))
        if worst is not None:
            wrong.append(f'{name}: activation_checkpointing {kind}, fraction {fraction:g}: the gradient of {worst} is {off:.1e} off')
        if runs != recomputed(fraction, count):
            wrong.append(f'{name}: {kind}, fraction {fraction:g} recomputed {runs} of {count} layers, not {recomputed(fraction, count)}')
    report.line(f'  {name:20} {len(reference)} gradients, {count} layers; repeated {noise:.0e} | {" | ".join(cells)}')
    for problem in wrong:
        report.fail(problem)


def gradients(report, args, device):
    report.section('2. Gradients: checkpointed, half, none (tiny networks)')
    report.line('  Largest relative difference of a parameter\'s gradient from a run without checkpointing. "repeated": that run a second time.')
    for name in args.models:
        guarded(report, name, partial(check_gradients, report, name, device))


def guarded(report, name, run):
    """One model or encoder: what goes wrong in it is reported and the next one follows."""
    out_of_memory = False
    try:
        run()
    except torch.OutOfMemoryError:
        out_of_memory = True
    except ModuleNotFoundError as error:
        report.fail(f'{name}: the package {error.name} is not installed (pip install -r requirements.txt)')
    except Exception as error:
        report.line(traceback.format_exc())
        report.fail(f'{name}: {type(error).__name__}: {str(error)[:300]}')
    free_memory()
    # After the except: the error holds the tensors of the frames it went through.
    free, total, held = gpu_memory()
    if out_of_memory:
        report.line(f'  {name}: out of memory on this GPU, not measured. {free / GIB:.1f} of {total / GIB:.1f} GiB are free without it'
                    + (f', earlier checks hold {held / GIB:.1f}' if held > LEFT_OVER else ''))
        report.record({'model': name, 'out of memory': True, 'free': free, 'held': held})
    if held - report.held > LEFT_OVER:
        report.fail(f'{name}: {(held - report.held) / GIB:.1f} GiB of GPU memory are still held after it')
        report.held = held


def add_lora(net, rank=16):
    """The network frozen, with a LoRA on every Linear of its blocks."""
    for p in net.parameters().values():
        p.requires_grad_(False)

    def add(down, up, module, args, out):
        x = args[0]
        return out + F.linear(F.linear(x.to(down.dtype), down), up).to(out.dtype)

    linears = {id(m): m for block in ([b for built, _ in net.blocks for b in built] or net.modules()) for m in block.modules()
               if isinstance(m, nn.Linear)}
    for linear in linears.values():
        w = linear.weight
        down, up = (nn.Parameter(torch.randn(shape, device=w.device, dtype=w.dtype) * 0.01) for shape in (
            (rank, linear.in_features), (linear.out_features, rank)))
        linear.register_forward_hook(partial(add, down, up))


class Cost:
    """One layer. held: the bytes it leaves behind for the backward. forward, backward: the most it needs on top of what is held
    before its forward, and at its backward. seconds: of both."""

    def __init__(self, held, forward, backward, seconds):
        self.held, self.forward, self.backward, self.seconds = held, forward, backward, seconds


def layer_run(layer, received, recompute, cotangents, memory=None):
    """Forward and backward of a layer on what it received in the chain."""
    given = tuple(t.detach().requires_grad_(grad).clone() for t, grad in received)
    before = memory.now() if memory else 0
    if memory:
        memory.restart()

    def run(*x):
        return layer(x if len(x) > 1 else x[0])
    out = checkpoint_kinds()['true'](run, *given) if recompute else run(*given)
    del given
    outputs = floating_outputs(out)
    if memory:
        held, forward = memory.now() - before, memory.peak() - before
        memory.restart()
    if outputs:
        if not cotangents:
            cotangents += [torch.randn_like(t) for t in outputs]
        torch.autograd.backward(outputs, cotangents)
    if memory:
        backward = memory.peak() - before - held + sum(t.nbytes for t in cotangents)
        return Cost(held, forward, backward, None)


def layer_costs(net, device, repeats):
    """{layer number: {recomputed or not: Cost}} of the last built block of each kind and of every layer that is in the model once."""
    kinds = [net.kind_of(layer) for layer in net.layers]
    chosen = {i for i, kind in enumerate(kinds) if kind is None or i == max(j for j, k in enumerate(kinds) if k == kind)}
    received = {}
    x = tuple(t.clone() for t in net.inputs)
    for i, layer in enumerate(net.layers):
        x = x if isinstance(x, tuple) else (x,)
        if i in chosen:
            received[i] = [(t.detach().clone(), t.requires_grad) for t in x]
        x = layer(x if len(x) > 1 else x[0])
    del x
    costs = {}
    for i in sorted(chosen):
        layer, given = net.layers[i], received.pop(i)
        ways, costs[i] = {}, {}
        for recompute in (True, False) if checkpointable(net)[i] else (False,):
            cotangents = []
            ways[recompute] = partial(layer_run, layer, given, recompute, cotangents)
            ways[recompute]()
            gc.collect()
            with Memory(device) as memory:
                costs[i][recompute] = ways[recompute](memory=memory)
        seconds, too_big = timed(ways, repeats, device)
        if too_big:
            raise torch.OutOfMemoryError()
        for recompute, found in seconds.items():
            costs[i][recompute].seconds = statistics.median(found)
        costs[i].setdefault(True, costs[i][False])
    return costs


def sequence(net, whole):
    """The layers of the model in order, as numbers of layer_costs: with every block of the release, or those that were built."""
    kinds = [net.kind_of(layer) for layer in net.layers]
    order, done = [], set()
    for i, kind in enumerate(kinds):
        if kind is None:
            order.append(i)
        elif kind not in done:
            done.add(kind)
            same = [j for j, k in enumerate(kinds) if k == kind]
            built, full = net.blocks[kind]
            order += [same[-1]] * (round(full * len(same) / len(built)) if whole else len(same))
    return order


def add_up(order, costs, flags, fraction):
    """(seconds, peak bytes of the activations) of these layers one after the other, the first `fraction` of the checkpointable ones
    recomputed."""
    left = recomputed(fraction, sum(flags[i] for i in order))
    held = peak = seconds = 0
    ran = []
    for i in order:
        cost = costs[i][flags[i] and left > 0]
        left -= flags[i]
        peak = max(peak, held + cost.forward)
        held += cost.held
        seconds += cost.seconds
        ran.append(cost)
    for cost in reversed(ran):
        peak = max(peak, held + cost.backward)
        held -= cost.held
    return seconds, peak


def chain(report, what, net, device, repeats, fractions=FRACTIONS):
    """{fraction: (ms, activation bytes)} of the layers that were built, as train.py runs them. Those that do not fit are missing."""
    ways = {f: partial(forward_backward, pipeline_module(net, 'true', f), net.inputs) for f in fractions}
    names = {f: f'fraction {f:g}' for f in ways}
    ms, too_big = versus(report, what, {names[f]: run for f, run in ways.items()}, repeats, device,
                         [(names[f], names[1.0]) for f in ways if f < 1])
    found = {}
    for f, run in ways.items():
        if names[f] in too_big:
            continue
        free_memory()
        with Memory(device) as memory:
            before = memory.now()
            memory.restart()
            run()
            found[f] = ms[names[f]], memory.peak() - before
    return found


def lowest_fraction(costs_at, weights, total):
    """The lowest activation_checkpointing_fraction in tenths that leaves SPARE bytes free, or None."""
    for tenth in range(11):
        if weights + costs_at(tenth / 10)[1] + SPARE <= total:
            return tenth / 10
    return None


def cells(found):
    return ' | '.join(f'{found[f][0]:7.0f} ms {found[f][1] / GIB:6.2f} GiB' if f in found else f'{"out of memory":>21}' for f in FRACTIONS)


def check_real(report, name, args, device):
    real = device.type == 'cuda'
    notes = []
    net = models.build_net(name, notes, real=real, device=device)
    add_lora(net)
    repeats = 2 if args.quick else 3
    costs, flags = layer_costs(net, device, repeats), checkpointable(net)
    built = chain(report, f'{name}, {len(net.layers)} layers', net, device, repeats)
    short, order = sequence(net, False), sequence(net, True)
    parts = {f: add_up(short, costs, flags, f) for f in built}
    weights = net.parameter_count() * 2

    def whole(fraction):
        return add_up(order, costs, flags, fraction)
    table = {f: (whole(f)[0] * 1e3, whole(f)[1]) for f in FRACTIONS}
    ms, gib = (table[1.0][0] - table[0.0][0]) / 10, (table[0.0][1] - table[1.0][1]) / 10 / GIB
    percent = ms / table[1.0][0]
    total = torch.cuda.get_device_properties(device).total_memory if real else os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')
    lowest = lowest_fraction(whole, weights, total)
    depth = '+'.join(str(full) for _, full in net.blocks) + ' blocks' if net.blocks else f'{sum(flags)} layers of different sizes, all built'
    report.line(f'  {name:20} {net.size}, {depth}, weights {weights / GIB:.1f} GiB' + ''.join(f'; {note}' for note in notes))
    for kind, (blocks, full) in enumerate(net.blocks):
        i = max(j for j, layer in enumerate(net.layers) if net.kind_of(layer) == kind)
        one = costs[i]
        report.line(f'    {type(blocks[0]).__name__} x{full}: recomputed {one[True].seconds * 1e3:.1f} ms, keeps {one[True].held / GIB:.3f} GiB; '
                    f'plain {one[False].seconds * 1e3:.1f} ms, keeps {one[False].held / GIB:.3f} GiB')
    report.line(f'    built, measured    {cells(built)}')
    report.line(f'    built, added up    {cells({f: (s * 1e3, b) for f, (s, b) in parts.items()})}')
    report.line(f'    whole model        {cells(table)}   each 0.1 less: {ms:.0f} ms ({percent:.1%}) for {gib:.2f} GiB')
    advice = (f'{name:20} each 0.1 less saves {percent:5.1%} ({ms:.0f} of {table[1.0][0]:.0f} ms) for {gib:.2f} GiB; ' + (
        f'lowest that fits here with a LoRA: {lowest:g}' if lowest is not None else
        'does not fit here even with all recomputed (needs blocks_to_swap or float8 weights)')
        + ('' if net.blocks else '. Its layers differ in size: an average, see the 0.5 above'))
    report.advice.append(advice)
    entry = {'model': name, 'size': net.size, 'weights': weights, 'built': built, 'added up': parts, 'whole': table,
             'ms per 0.1': ms, 'GiB per 0.1': gib, 'lowest fraction': lowest, 'notes': notes, 'repeated': bool(net.blocks)}
    report.record(entry)
    for f in built:
        for unit, got, expected, least in (('time', built[f][0], parts[f][0] * 1e3, 5), ('memory', built[f][1], parts[f][1], GIB / 4)):
            if abs(got - expected) > max(0.15 * got, least):
                report.line(f'    note: fraction {f:g}: the {unit} added up from single blocks is {expected / got - 1:+.0%} off here')
    return entry


def whole_model(report, found, args, device):
    """All the blocks of one model, against what its two of each kind added up to: the largest that has room here."""
    free = torch.cuda.mem_get_info(device)[0] if device.type == 'cuda' else math.inf
    fits = [entry for entry in found if entry['repeated'] and entry['weights'] + entry['whole'][1.0][1] + SPARE <= free]
    if not fits:
        report.line('  no model has room here with all of its blocks')
        return
    entry = max(fits, key=lambda entry: entry['weights'])
    name = entry['model']
    net = models.build_net(name, real=device.type == 'cuda', device=device, whole=True)
    add_lora(net)
    measured = chain(report, f'{name}, all blocks', net, device, 3)
    report.line(f'  {name} with all of its blocks, the largest that has room here')
    report.line(f'    added up           {cells(entry["whole"])}')
    report.line(f'    measured           {cells(measured)}')
    report.record({'all blocks': name, 'added up': entry['whole'], 'measured': measured})


def real_size(report, args, device):
    report.section('3. Real size: time and memory of each model, recomputed (1.0), half (0.5) and not (0)')
    report.line('  Two blocks of each kind, random bf16 weights, a rank 16 LoRA on every Linear of the blocks, forward and backward of the')
    report.line('  transformer alone; "whole model" adds them up to the real number of blocks. GiB: activations without the weights.')
    report.line('  A full fine-tune keeps the same activations (a LoRA on a Linear needs its input too) and adds the gradients, as large as')
    report.line('  the weights, and the optimizer state (adamw: 4 times the bf16 weights, adamw8bit: about as large as them).')
    found = []
    for name in args.models:
        guarded(report, name, lambda: found.append(check_real(report, name, args, device)))
    if not args.quick:
        guarded(report, 'all blocks', lambda: whole_model(report, found, args, device))


def caption_batch(encoder, lengths, width, device):
    """Random captions of these lengths padded to `width`, on the side the encoder pads: (ids, mask)"""
    generator = torch.Generator().manual_seed(0)
    ids = torch.randint(5, encoder.vocab - 5, (len(lengths), width), generator=generator)
    mask = torch.arange(width)[None] < torch.tensor(lengths)[:, None]
    if encoder.left:
        mask = mask.flip(1)
    return ids.to(device), mask.long().to(device)


def tokens(encoder, x, length):
    """The first tokens of ids or a mask [B, L], or the last where the padding is on the left."""
    return x[:, -length:] if encoder.left else x[:, :length]


def rows_of(encoder, rows, lengths):
    """The rows of each caption's own tokens."""
    return [(row[..., -n:, :] if encoder.left else row[..., :n, :]).float() for row, n in zip(rows, lengths)]


def one_at_a_time(encoder, ids, mask, lengths):
    return [encoder.encode(tokens(encoder, ids[i:i + 1], n), tokens(encoder, mask[i:i + 1], n))[0] for i, n in enumerate(lengths)]


def caption_groups():
    from utils.text_encoding import MAX_CAPTIONS, CaptionGroups
    return CaptionGroups(MAX_CAPTIONS)


def in_groups(encoder, ids, mask, lengths, groups=None):

    def encode(group):
        longest = max(lengths[i] for i in group)
        return encoder.encode(tokens(encoder, ids[group], longest), tokens(encoder, mask[group], longest))
    return (groups or caption_groups()).run(encode, lengths)


def learnt_groups(encoder, ids, mask, lengths, device):
    """As they are after the first batches of a run, when they have measured what a forward costs here."""
    groups = caption_groups()
    for _ in range(20):
        if not groups.cost.measuring:
            break
        in_groups(encoder, ids, mask, lengths, groups)
        wait(device)
    return groups


def cut(encoder, ids, mask):
    """What the pipelines do with a batch padded to a fixed length: the encoder runs up to the longest caption."""
    from models.base import longest_real, zero_rows_after
    if encoder.left:    # ComfyUI's tokenizer is told not to pad, so nothing is asked from the GPU
        return encoder.encode(ids, mask)
    n = longest_real(mask, encoder.trimmed)
    return zero_rows_after(encoder.encode(ids[:, :n], mask[:, :n]), ids.shape[1])


def row_error(found, reference):
    return max(float((a - b).norm() / b.norm()) for a, b in zip(found, reference))


def check_rows(report, name, real, device):
    """Rows of captions encoded together, and cut, against each alone: in float32, and in bf16 next to what bf16 costs one alone."""
    low = models.build_encoder(name, 4, real=real, device=device, dtype=models.BF16 if device.type == 'cuda' else torch.float32)
    high = models.build_encoder(name, 4, real=real, device=device, dtype=torch.float32)
    with torch.no_grad():
        for p, q in zip(high.module.parameters(), low.module.parameters()):
            p.copy_(q)
    lengths = [min(n, low.length) for n in CAPTIONS]
    ids, mask = caption_batch(low, lengths, low.length, device)
    alone, grouped, trimmed = {}, {}, {}
    for key, encoder in (('bf16', low), ('float32', high)):
        alone[key] = rows_of(encoder, one_at_a_time(encoder, ids, mask, lengths), lengths)
        grouped[key] = row_error(rows_of(encoder, in_groups(encoder, ids, mask, lengths), lengths), alone[key])
        if encoder.trimmed is not None:
            few = (tokens(encoder, ids[:4], max(lengths[:4])), tokens(encoder, mask[:4], max(lengths[:4]))) if encoder.left else (ids[:4], mask[:4])
            trimmed[key] = row_error(rows_of(encoder, cut(encoder, *few), lengths[:4]), alone[key][:4])
    rounding = row_error(alone['bf16'], alone['float32'])
    text = f'    rows (4 layers): bf16 is {rounding:.0e} off float32; '
    for what, errors in (('grouped', grouped), ('cut', trimmed)):
        if errors:
            text += f'{what} against alone {errors["bf16"]:.0e} in bf16, {errors["float32"]:.0e} in float32; '
            if not (errors['float32'] < 1e-3 and errors['bf16'] <= max(3 * rounding, 1e-3)):
                report.fail(f'{name}: the rows of {what} captions differ from those of each alone: {errors}, bf16 rounding {rounding:.0e}')
    report.line(text.rstrip('; '))
    report.record({'encoder': name, 'grouped': grouped, 'cut': trimmed, 'bf16 rounding': rounding})


def layers_that_fit(name, real, device, quick):
    """How many layers half of the free memory holds, and the bytes of all of them."""
    if not real:
        return None
    weights = models.build_encoder(name, real=True, device='meta')
    fit = int(weights.full * torch.cuda.mem_get_info(device)[0] / 2 / weights.weights())
    # Every fourth layer of Qwen3.5 is of the other kind.
    return max(min(fit, 8 if quick else weights.full) // 4 * 4, 4)


def check_encoder(report, name, args, device):
    from utils import kept_text
    real = device.type == 'cuda'
    repeats = 2 if args.quick else 3
    check_rows(report, name, real, device)
    free_memory()
    encoder = models.build_encoder(name, layers_that_fit(name, real, device, args.quick), real=real, device=device)
    lengths = [min(n, encoder.length) for n in CAPTIONS]
    ids, mask = caption_batch(encoder, lengths, max(lengths), device)
    entry = {'encoder': name, 'layers': encoder.layers, 'full': encoder.full}
    groups = learnt_groups(encoder, ids, mask, lengths, device)
    entry['tokens per forward'] = groups.cost.tokens
    ways = {'one at a time': lambda: one_at_a_time(encoder, ids, mask, lengths), 'groups': lambda: in_groups(encoder, ids, mask, lengths, groups),
            'all in one': lambda: encoder.encode(ids, mask)}
    ms, too_big = versus(report, f'{name}, 16 captions', ways, repeats, device, [('groups', 'one at a time'), ('groups', 'all in one')])
    entry['16 captions'] = ms
    report.line(f'    16 captions, {encoder.layers} of {encoder.full} layers: ' + ', '.join(f'{k} {v:.1f} ms' for k, v in ms.items())
                + ''.join(f', {k} out of memory' for k in too_big) + f'; one more forward costs as much as {groups.cost.tokens} tokens')
    if encoder.trimmed is not None:
        found = []
        for n in sorted({min(40, encoder.length), min(200, encoder.length), encoder.length}):
            full_ids, full_mask = caption_batch(encoder, [n, n // 2, n // 2, n // 3], encoder.length, device)
            short = (tokens(encoder, full_ids, n), tokens(encoder, full_mask, n)) if encoder.left else (full_ids, full_mask)
            ms, _ = versus(report, f'{name}, 4 captions up to {n} tokens', {
                'padded': lambda: encoder.encode(full_ids, full_mask), 'cut': lambda: cut(encoder, *short)}, repeats, device, [('cut', 'padded')])
            entry[f'{n} of {encoder.length} tokens'] = ms
            found.append(f'{n} tokens ' + ' -> '.join(f'{ms[k]:.1f} ms' if k in ms else 'out of memory' for k in ('padded', 'cut')))
        report.line(f'    padded to {encoder.length} -> cut to the longest: ' + ', '.join(found))
    if encoder.kept:
        few_ids, few_mask = caption_batch(encoder, [encoder.length] * 4, encoder.length, device)
        look = partial(kept_text.encode, encoder.module, few_ids, few_mask, encoder.encode, zero_padded=encoder.kept is True)

        def first():
            encoder.module.__dict__.pop('_kept_text', None)
            look()
        new, too_big = timed({'encode': lambda: encoder.encode(few_ids, few_mask), 'encode and keep': first}, repeats, device)
        if too_big:
            report.line(f'    kept rows: 4 captions of {encoder.length} tokens are out of memory')
        else:
            ms, _ = versus(report, f'{name}, 4 captions of {encoder.length} tokens again', {
                'encoded again': lambda: encoder.encode(few_ids, few_mask), 'copied from host memory': look}, repeats, device,
                [('copied from host memory', 'encoded again')])

            def twice():
                encoder.encode(few_ids, few_mask)
                encoder.encode(few_ids, few_mask)

            def kept_once():
                first()
                look()
            both, _ = versus(report, f'{name}, 4 captions of {encoder.length} tokens for a teacher and its student', {
                'encoded twice': twice, 'kept in between': kept_once}, repeats, device, [('kept in between', 'encoded twice')])
            extra = (statistics.median(new['encode and keep']) - statistics.median(new['encode'])) * 1e3
            size = sum(row.tensor.nbytes for row in encoder.module._kept_text.free.values()) / 4 / 2 ** 20
            entry['kept'] = {**ms, **both, 'keeping': extra, 'MiB per caption': size}
            report.line(f'    kept rows, 4 captions of {encoder.length} tokens, {size:.1f} MiB each: '
                        + ', '.join(f'{k} {v:.1f} ms' for k, v in ms.items()) + f'; keeping them costs {extra:.1f} ms once; for a teacher and its student: '
                        + ', '.join(f'{k} {v:.1f} ms' for k, v in both.items()))
    if name.startswith('Qwen3.5-9B'):
        entry['delta rule'] = delta_rule(report, encoder, ids, mask, repeats, device)
    report.record(entry)


def delta_rule(report, encoder, ids, mask, repeats, device):
    from comfy.text_encoders import qwen35
    from utils.delta_rule import comfyui_delta_rule
    forward = qwen35.GatedDeltaNet.forward
    now, loop = forward.__defaults__, qwen35.torch_chunk_gated_delta_rule
    if comfyui_delta_rule not in now:
        report.line('    the delta rule: ComfyUI has one without a loop now, nothing replaces it')
        return None

    def with_loop():
        forward.__defaults__ = tuple(loop if value is comfyui_delta_rule else value for value in now)
        try:
            return encoder.encode(ids[:, :40], mask[:, :40])
        finally:
            forward.__defaults__ = now

    def with_solve():
        return encoder.encode(ids[:, :40], mask[:, :40])
    ms, too_big = versus(report, 'Qwen3.5 delta rule, 16 captions of 40 tokens', {'loop': with_loop, 'solve': with_solve}, repeats, device,
                         [('solve', 'loop')])
    q = torch.randn(2, 130, 4, 32, device=device), torch.randn(2, 130, 4, 32, device=device), torch.randn(2, 130, 4, 32, device=device)
    g, beta = -torch.rand(2, 130, 4, device=device), torch.rand(2, 130, 4, device=device)
    off = row_error(comfyui_delta_rule(*q, g, beta)[0], loop(*q, g, beta)[0])
    report.line('    delta rule, 16 captions of 40 tokens: ' + ', '.join(f'{k} {v:.1f} ms' for k, v in ms.items())
                + ''.join(f', {k} out of memory' for k in too_big) + f'; results {off:.0e} apart')
    if not off < 1e-3:
        report.fail(f'the delta rule without the loop is {off:.1e} off')
    return {**ms, 'error': off}


def text(report, args, device):
    report.section('4. Text encoders (random weights, as many layers as half of the free memory holds)')
    for name in args.encoders:
        report.line(f'  {name}')
        guarded(report, name, lambda: check_encoder_without_gradients(report, name, args, device))


@torch.no_grad()
def check_encoder_without_gradients(report, name, args, device):
    check_encoder(report, name, args, device)


class Tee(io.StringIO):
    """Prints of another check script, into the report."""

    def __init__(self, report):
        super().__init__()
        self.report, self.rest = report, ''

    def write(self, words):
        *lines, self.rest = (self.rest + words).split('\n')
        for line in lines:
            with contextlib.redirect_stdout(sys.__stdout__):
                self.report.line('  ' + line)
        return len(words)


def step_costs(report, args, device):
    from tools import check_step_costs as costs
    report.section('5. The costs around a step (tools/check_step_costs.py)')
    checks = [costs.check_clipping, costs.check_timing]
    if device.type == 'cuda':
        checks = [costs.check_adamw8bit, costs.check_clipping, costs.check_timing, costs.check_comfy_loader]
    for check in checks:
        def run():
            costs.FAILED.clear()
            with contextlib.redirect_stdout(Tee(report)):
                pairs = check(device) or []
            for what, before, now in pairs:
                report.record({'step': what, 'before ms': before, 'now ms': now})
            if any(now > 1.03 * before for _, before, now in pairs):
                with contextlib.redirect_stdout(io.StringIO()):
                    again = check(device)
                for (what, *first), (_, *second) in zip(pairs, again):
                    if all(now > 1.03 * before for before, now in (first, second)):
                        tell(report, 'slower', f'{what}: "now" {first[1]:.2f} ms, "before" {first[0]:.2f} ms')
            for problem in costs.FAILED:
                report.fail(f'{check.__name__}: {problem}')
        guarded(report, check.__name__, run)


def inputs_apart(found, reference):
    """The largest relative difference of two (features, label), infinite where they are not alike in shape, dtype or an integer."""
    worst = 0.0
    for a, b in zip([*found[0], *found[1]], [*reference[0], *reference[1]], strict=True):
        if a is None and b is None:
            continue
        if a is None or b is None or a.shape != b.shape or a.dtype != b.dtype:
            return math.inf
        a, b = a.cpu(), b.cpu()
        if not a.is_floating_point():
            off = 0.0 if torch.equal(a, b) else math.inf
        else:
            off = float((a.double() - b.double()).norm() / b.double().norm().clamp(min=1e-12)) if a.numel() else 0.0
        worst = max(worst, off if math.isfinite(off) else math.inf)
    return worst


def pinned(value, device):
    """What the DataLoader's thread does with a batch. Without a GPU there is no pinned memory, only the copy."""
    if device.type != 'cuda':
        return tree_map(lambda t: t.clone() if torch.is_tensor(t) else t, value)
    from torch.utils.data._utils.pin_memory import pin_memory
    return pin_memory(value)


def give_back_pinned_memory(device):
    """PyTorch keeps pinned memory for the next tensor of about that size. After this it has to be made anew."""
    if device.type == 'cuda':
        empty = getattr(torch._C, '_accelerator_emptyHostCache', None) or getattr(torch._C, '_host_emptyCache', None)
        if empty is not None:
            empty()


def check_inputs(report, name, args, device):
    from utils.batch_device import HostNoise, tensor_bytes, to_device
    repeats = 3 if args.quick else 5
    pipe, raw, size = models.build_batch(name, 4, real=device.type == 'cuda')

    def prepare(batch):
        # Beers draws the words around a caption.
        random.seed(0)
        return pipe.prepare_inputs(dict(batch))

    def on_cpu():
        return to_device(prepare(raw), device)

    def on_gpu():
        return prepare(to_device(raw, device))
    torch.manual_seed(0)
    reference = on_cpu()
    torch.manual_seed(0)
    with HostNoise():
        apart = inputs_apart(on_gpu(), reference)
    took = sum(map(tensor_bytes, reference))
    del reference
    free_memory()
    with Memory(device) as memory:
        before = memory.now()
        memory.restart()
        on_gpu()
        extra = max(memory.peak() - before - took, 0)
    ready = pinned(raw, device)
    ms, too_big = versus(report, f'{name}, inputs of a batch of 4', {
        'on the CPU': on_cpu, 'on the CPU, again': on_cpu, 'on the GPU': on_gpu, 'copy': lambda: to_device(raw, device),
        'copy of pinned memory': lambda: to_device(ready, device)}, repeats, device, [('on the GPU', 'on the CPU'), ('copy of pinned memory', 'copy')])
    del ready
    if too_big:
        raise torch.OutOfMemoryError(', '.join(too_big))
    fresh = []
    for _ in range(repeats):
        give_back_pinned_memory(device)
        started = time.perf_counter()
        pinned(raw, device)
        fresh.append((time.perf_counter() - started) * 1e3)
    pin = statistics.median(fresh)
    size_of = sum(t.nbytes for t in tree_leaves(raw) if torch.is_tensor(t))
    report.line(f'  {name:20} {ms["on the CPU"]:7.1f} {ms["on the CPU, again"]:7.1f} {ms["on the GPU"]:7.1f} | {size_of / 2 ** 20:6.1f} {ms["copy"]:6.1f} '
                f'{ms["copy of pinned memory"]:6.1f} {pin:6.1f} | {took / 2 ** 20:6.1f} {extra / 2 ** 20:6.1f} | {apart:.0e}  {size}')
    report.record({'model': name, 'size': size, 'ms': ms, 'pinning new memory ms': pin, 'raw bytes': size_of, 'input bytes': took,
                   'extra bytes': extra, 'apart': apart})
    report.saved.append((ms['on the CPU'] - ms['on the GPU'], name))
    if apart > 1e-2:
        report.fail(f'{name}: with the same noise, the inputs prepared on the GPU are {apart:.1e} off those of the CPU')


def batches_of(sizes, rows, scale):
    """Batches of 16-channel latents and one bf16 caption of width 4096 for each, as the cache gives them: a size for each batch."""
    out = []
    for n, (height, width, lengths) in enumerate(sizes):
        words = [torch.full((lengths[(n + i) % len(lengths)], 4096 // scale), 0.5, dtype=models.BF16) for i in range(rows)]
        out.append({'latents': torch.full((rows, 16, height // scale, width // scale), 0.5), 'prompt_embeds': words})
    return out


def check_pinning(report, args, device):
    from utils.batch_device import to_device
    scale = 1 if device.type == 'cuda' else 8
    rounds = 2 if args.quick else 4
    sizes = [(128, 128), (144, 112), (112, 144), (160, 96), (96, 160), (152, 104), (104, 152), (136, 120), (120, 136), (168, 88)]
    report.line()
    report.line('  dataloader_pin_memory over 10 batches in a row. "first": pinned memory made anew. "later": what PyTorch kept is used again')
    report.line('  where it fits. ms per batch: copy | first pinned, later pinned (worst), copy of pinned memory')
    for rows in (4, 32):
        for what, given in (('one size', [(128, 128, [200])] * len(sizes)), ('many sizes', [(h, w, [2 * n for n in CAPTIONS]) for h, w in sizes])):
            batches = batches_of(given, rows, scale)
            mib = statistics.mean(sum(t.nbytes for t in tree_leaves(b)) for b in batches) / 2 ** 20
            to_device(batches[0], device)
            copy, first, later, fast = [], [], [], []
            for _ in range(rounds):
                for batch in batches:
                    wait(device)
                    started = time.perf_counter()
                    to_device(batch, device)
                    wait(device)
                    copy.append((time.perf_counter() - started) * 1e3)
                give_back_pinned_memory(device)
                for n, batch in enumerate(batches):
                    started = time.perf_counter()
                    ready = pinned(batch, device)
                    (later if n else first).append((time.perf_counter() - started) * 1e3)
                    started = time.perf_counter()
                    to_device(ready, device)
                    wait(device)
                    fast.append((time.perf_counter() - started) * 1e3)
                    del ready
            old, new, pin = statistics.mean(copy), statistics.mean(fast), statistics.mean(later)
            label = f'batch {rows}, {what}, {mib:.0f} MiB'
            report.line(f'    {label:32} {old:7.1f} | {statistics.mean(first):7.1f} {pin:7.1f} ({max(later):.1f}) {new:7.1f}')
            report.record({'pinning': label, 'copy ms': copy, 'first ms': first, 'later ms': later, 'copy of pinned ms': fast})
            report.pinning.append(f'{label:32} the step waits {abs(old - new):.1f} ms {"less" if new <= old else "MORE"} ({old:.1f} -> {new:.1f}); '
                                  f'the DataLoader works {pin:.1f} ms more')


def inputs(report, args, device):
    report.section('6. A batch becomes the inputs of a step: on the CPU or on the GPU (prepare_inputs_on), pinned or not')
    report.line('  Batch 4 at the real size, captions of 200, 50, 150 and 100 tokens (or padded, as the model has them). ms until the GPU has the')
    report.line(f'  inputs. The CPU has {torch.get_num_threads()} threads here, as many as train.py gives each process when all visible GPUs train.')
    report.line('  on the CPU (twice), on the GPU | raw batch: MiB, its copy, that of pinned memory, pinning new memory |')
    report.line('  MiB of the inputs, MiB more while the GPU prepares them (before the forward, when no activations are there) | how far the')
    report.line('  inputs of both are apart with the same noise')
    for name in args.models:
        guarded(report, name, partial(check_inputs, report, name, args, device))
    guarded(report, 'pinning', lambda: check_pinning(report, args, device))


def read_in_turns(report, what, ways, items, batch, rounds, default):
    """Batches of their own for every way, in turns, so that no read is answered by the page cache of the one before."""
    draw = random.Random(0)
    draw.shuffle(items)
    seconds, at, names = {name: [] for name in ways}, 0, list(ways)
    for _ in range(rounds):
        draw.shuffle(names)
        for name in names:
            mine = [items[(at + k) % len(items)] for k in range(batch)]
            at += batch
            started = time.perf_counter()
            ways[name](mine)
            seconds[name].append(time.perf_counter() - started)
    report.line(f'  {what}: batches of {batch}, {at} read of {len(items)}' + (
        ' (some more than once: the later reads may come from memory)' if at > len(items) else ''))
    for name, found in seconds.items():
        report.line(f'    {name:16} median {statistics.median(found) * 1e3:8.1f} ms, best {min(found) * 1e3:8.1f} ms')
    way, control = seconds[default], seconds['one by one'] + seconds['one by one, again']
    line = compared(what, f'{default} (the default)', way, 'one by one', control)
    if is_slower(way, control, 0.01):
        tell(report, 'slower', line)
    elif not_clear(way, control):
        tell(report, 'unclear', line + runs_vary(way, control))
    report.record({'data': what, 'ms': {name: [s * 1e3 for s in found] for name, found in seconds.items()}})


def cached_rows(report, args, folder, kind, dtype):
    from utils import cache_rows
    from utils.cache import Cache
    from utils.embedding_dtype import decode_row, encode_results
    batch, rounds, threads = 16, 2 if args.cpu else 4 if args.quick else 8, (1, 4, 16)
    count = batch * rounds * (len(threads) + 2)
    height, words = (16, 8) if args.cpu else (128, 200)
    report.line(f'  writing {count} rows of {kind} ...')
    path = folder / kind.replace(' ', '_').replace('+', 'and')
    with contextlib.redirect_stdout(io.StringIO()):
        cache = Cache(path, 'timing')
        generator = torch.Generator().manual_seed(0)
        for _ in range(count):
            row = {'latents': torch.randn(1, 32, height, height, generator=generator).to(models.BF16),
                   'text': torch.randn(1, words, 4096, generator=generator).to(models.BF16)}
            cache.add({k: v[0] for k, v in (encode_results(row, dtype) if dtype else row).items()})
        cache.finalize_current_shard()
        cache.con.close()
        cache = Cache(path, 'timing')
    for shard in path.glob('shard_*.bin'):
        with open(shard, 'rb') as f:
            os.fsync(f.fileno())
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)

    def one_by_one(numbers):
        kept = []       # as the batch keeps them
        for n in numbers:
            file, offset, size = cache.locate(n)
            kept.append(decode_row(torch.load(io.BytesIO(os.pread(file.fileno(), size, offset)), map_location='cpu')))

    def together(count, numbers):
        cache_rows.CACHE_READ_THREADS = count
        cache_rows.read_rows([(cache, n) for n in numbers])
    before = cache_rows.CACHE_READ_THREADS
    try:
        read_in_turns(report, f'cached rows, {kind}', {'one by one': one_by_one, 'one by one, again': one_by_one,
                      **{f'{n} threads': partial(together, n) for n in threads}}, list(range(count)), batch, rounds, f'{before} threads')
    finally:
        cache_rows.CACHE_READ_THREADS = before


def pictures(report, args, folder):
    from models.base import PreprocessMediaFile
    from PIL import Image
    from utils import cache_rows, media_ahead
    from utils.common import usable_cpu_count
    from utils.vae_on_the_fly import pixels_to_uint8
    batch, rounds, threads, size = (4, 2, (1, 4), 64) if args.cpu else (16, 3 if args.quick else 6, (1, 4, 8, 16), 1024)
    if args.images:
        files = sorted(str(f) for f in Path(args.images).rglob('*') if f.suffix.lower() in ('.jpg', '.jpeg', '.png', '.webp'))
    else:
        files = []
        noise = torch.Generator().manual_seed(0)
        report.line('  writing made-up pictures ...')
        for n in range(batch * rounds * (len(threads) + 2)):
            small = torch.rand(1, 3, size // 8, size // 8, generator=noise)
            pixels = F.interpolate(small, size=(size * 3 // 2, size * 5 // 4), mode='bicubic').clamp(0, 1)[0]
            files.append(str(folder / f'{n:04}.jpg'))
            Image.fromarray((pixels * 255).to(torch.uint8).permute(1, 2, 0).numpy()).save(files[-1], quality=92)
            with open(files[-1], 'rb') as f:
                os.fsync(f.fileno())
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    if len(files) < batch:
        raise ValueError(f'{len(files)} pictures in {args.images}: at least {batch} are needed')
    with contextlib.redirect_stdout(io.StringIO()):
        load = PreprocessMediaFile({})
    bucket = (size, size, 1)

    def one_by_one(names):
        return [pixels_to_uint8(load((None, name), None, bucket)[0][0]) for name in names]

    def together(count, names):
        for _, error in cache_rows.in_threads(lambda name: load((None, name), None, bucket, as_uint8=True), names, count):
            if error is not None:
                raise error
    cpus = usable_cpu_count()
    # What a run with one dataloader process gets, or the nearest that is measured.
    default = min(threads, key=lambda n: abs(n - media_ahead.default_decode_threads(1, 1)))
    torch_threads = torch.get_num_threads()
    torch.set_num_threads(1)    # as in a dataloader worker
    try:
        read_in_turns(report, f'pictures to {size}x{size}, {cpus} CPUs', {'one by one': one_by_one, 'one by one, again': one_by_one,
                      **{f'{n} threads': partial(together, n) for n in threads}}, files, batch, rounds, f'{default} threads')
    finally:
        torch.set_num_threads(torch_threads)


def data(report, args, device):
    report.section('7. Data: cached rows and pictures')
    folder = Path(args.data_dir)
    folder.mkdir()
    try:
        guarded(report, 'cached rows, float', lambda: cached_rows(report, args, folder, 'float latents + bf16 text', None))
        guarded(report, 'cached rows, int8_rot', lambda: cached_rows(report, args, folder, 'int8_rot latents + text', torch.int8))
        guarded(report, 'pictures', lambda: pictures(report, args, folder))
    finally:
        # Made above, so nothing but this check's own files is in it.
        shutil.rmtree(folder, ignore_errors=True)
        report.line(f'  {folder} could not be deleted: delete it by hand' if folder.exists() else f'  {folder} is deleted again')


def summary(report):
    report.section('Result')
    failures = [entry.get('failed', entry) for entry in report.failures]
    report.line('Failures: none' if not failures else f'Failures: {len(failures)}')
    for failure in failures:
        report.line(f'  {failure}')
    report.line('SLOWER than its control: nothing' if not report.slower else f'SLOWER than its control: {len(report.slower)}')
    for entry in report.slower:
        report.line(f'  {entry}')
    if report.unclear:
        report.line(f'NOT CLEAR, slower in the median but the runs vary: {len(report.unclear)}')
        for entry in report.unclear:
            report.line(f'  {entry}')
    if report.advice:
        report.line('activation_checkpointing_fraction, per model (from 1.0 down; one sample at the size of part 3; largest bucket decides):')
        for entry in report.advice:
            report.line(f'  {entry}')
        report.line(f'  "fits" means the whole card, leaves {SPARE / GIB:.0f} GiB free and counts neither text encoder nor VAE nor optimizer state.')
    if report.saved:
        (least, one), (most, other) = min(report.saved), max(report.saved)
        report.line(f"prepare_inputs_on = 'gpu' instead of 'cpu' saves {least:.1f} ms ({one}) to {most:.1f} ms ({other}) for a batch of 4")
    if report.pinning:
        report.line('dataloader_pin_memory = true, per batch of part 6. Worth it when the step waits less and the DataLoader still keeps ahead of it:')
        for entry in report.pinning:
            report.line(f'  {entry}')
    report.results.update(slower=report.slower, unclear=report.unclear, advice=report.advice, pinning=report.pinning)
    report.line(f'report: {report.txt_path}')


def plain(words):
    return ''.join(c for c in words.lower() if c.isalnum())


def chosen(names, wanted):
    """The names that contain one of the wanted words, whatever the case and the signs between the letters."""
    return [name for name in names if not wanted or any(plain(word) in plain(name) for word in wanted)]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out-dir', default='.')
    parser.add_argument('--only', nargs='+', choices=PARTS, help='these parts')
    parser.add_argument('--models', nargs='+', metavar='NAME', help='only models and text encoders with one of these words in their name')
    parser.add_argument('--data-dir', help='a new folder on the volume to measure; the data part writes about 3 GB there, deletes them again, and does not run without it')
    parser.add_argument('--images', help='a folder with pictures of your own for the data part, instead of made-up ones')
    parser.add_argument('--quick', action='store_true', help='fewer repeats, no model with all of its blocks')
    parser.add_argument('--cpu', action='store_true', help='tries the script itself without a GPU: tiny networks, numbers without meaning')
    args = parser.parse_args(argv)
    if args.data_dir and os.path.exists(args.data_dir):
        parser.error(f'--data-dir {args.data_dir} exists: name a new folder')
    if args.data_dir:
        args.data_dir = os.path.abspath(args.data_dir)
        above = os.path.dirname(args.data_dir)
        if not os.path.isdir(above):
            parser.error(f'--data-dir {args.data_dir}: there is no folder {above} to make it in')
        if not os.access(above, os.W_OK):
            parser.error(f'--data-dir {args.data_dir}: {above} cannot be written to')
        free = shutil.disk_usage(above).free
        if not args.cpu and free < DATA_NEEDS:
            parser.error(f'--data-dir {args.data_dir}: {free / GIB:.1f} GiB are free there, {DATA_NEEDS / GIB:.0f} GiB are needed')
    if args.only and 'data' in args.only and not args.data_dir:
        parser.error('the data part needs --data-dir')
    if not args.cpu and not torch.cuda.is_available():
        parser.error('no CUDA GPU here. This check is for the machine you train on (--cpu only tries the script itself).')
    args.parts = [part for part in PARTS if part in (args.only or PARTS) and (part != 'data' or args.data_dir)]
    unknown = [word for word in args.models or () if not chosen([*models.MODELS, *models.ENCODERS], [word])]
    if unknown:
        parser.error(f'--models: nothing has the name {", ".join(unknown)}. Models: {", ".join(models.MODELS)}')
    args.encoders = chosen(models.ENCODERS, args.models)
    args.models = chosen(models.MODELS, args.models)
    return args


def one_rank(folder, device):
    """The process group a pipeline module needs, of this process alone."""
    import deepspeed
    import deepspeed.comm
    os.environ['LOCAL_RANK'] = '0'
    if not torch.distributed.is_initialized():
        deepspeed.init_distributed('gloo' if device.type == 'cpu' else 'nccl', auto_mpi_discovery=False, init_method=f'file://{folder}/init',
                                   rank=0, world_size=1, verbose=False)
    # Every pipeline module makes several groups, all of them this one rank.
    deepspeed.comm.new_group = lambda *args, **kwargs: torch.distributed.group.WORLD


def run(args):
    started = time.time()
    device = torch.device('cpu') if args.cpu else torch.device('cuda', torch.cuda.current_device())
    os.makedirs(args.out_dir, exist_ok=True)
    logging.getLogger().setLevel(logging.ERROR)
    warnings.simplefilter('ignore')
    report = SpeedReport(args.out_dir)
    environment(report)
    if device.type == 'cuda':
        free, total = torch.cuda.mem_get_info(device)
        report.line(f'  GPU memory free at the start: {free / GIB:.1f} of {total / GIB:.1f} GiB' + (
            '. Something else uses this GPU: the times below are not those of a free one' if total - free > 2 * GIB else ''))
        report.results['free GPU memory'] = free
    report.line('importing ComfyUI, diffusers, transformers and DeepSpeed (minutes on a slow network volume) ...')
    models.as_in_training(device)
    utils.common.limit_cpu_threads(max(1, torch.cuda.device_count()))
    report.line(f'  CPUs this process may use: {utils.common.usable_cpu_count()}; threads, shared out as in train.py: {torch.get_num_threads()}')
    from utils import attention
    attention.settle_sdpa_priority(False)
    attention.configure({'model': {'type': 'all of them'}})
    with contextlib.redirect_stdout(Tee(report)):
        attention.install()
    work = {'gradients': gradients, 'real': real_size, 'text': text, 'step': step_costs, 'inputs': inputs, 'data': data}
    report.stopped = False
    with tempfile.TemporaryDirectory() as folder:
        one_rank(folder, device)
        try:
            for part in args.parts:
                begun = time.time()
                guarded(report, part, partial(work[part], report, args, device))
                report.line(f'  ({part}: {time.time() - begun:.0f} s)')
        except KeyboardInterrupt:
            report.stopped = True
            report.line(f'  stopped by Ctrl-C in part {part}')
    summary(report)
    report.line(f'{(time.time() - started) / 60:.1f} minutes')
    report.close()
    return report


def main():
    report = run(parse_args())
    # The report is written. Taking down CUDA and NCCL the usual way has kept a finished run from ending for minutes.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(130 if report.stopped else 1 if report.failures else 0)


if __name__ == '__main__':
    main()
