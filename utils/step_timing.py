"""Where the time of a training step goes: `log_step_timing` in the config.

The code of a step is marked with `with phase('forward'):`. Entering and leaving a phase puts one event into the GPU's queue, and
the time between two events belongs to the phase that was on top in between, so the phases of a step add up to its time and a
phase inside another one (the text encoder in the forward) counts for itself. An event is reached when the GPU has done the work
before it or the CPU has queued it, whichever is later: CPU work that hides behind a busy GPU costs nothing and counts for
nothing, and CPU work the GPU has to wait for is charged to the phase that did it. Nothing here waits for the GPU: events are
read once they are done. Without CUDA the clock of the CPU is read instead.
"""

import threading
import time
from collections import deque
from contextlib import contextmanager, nullcontext

import torch
import torch.distributed as torch_dist
from deepspeed.accelerator import get_accelerator

from utils.common import is_main_process

KEY = 'log_step_timing'
DEFAULT_EVERY = 100
PHASES = ('data', 'text_encoder', 'vae', 'inputs', 'teacher', 'make', 'forward', 'backward', 'other_gpus', 'reduce', 'optimizer',
          'after_step', 'ema', 'rest')
# The phases of an engine, which are part of the teacher or the rollout that runs it. What loads and encodes a batch keeps its
# name in there, and so does the wait for other GPUs: a pipeline stage that has nothing to do yet must not look busy.
ENGINE_PHASES = frozenset({'inputs', 'forward', 'backward', 'reduce', 'optimizer'})
HOLDS = {'teacher': ENGINE_PHASES, 'make': ENGINE_PHASES}
# With pipeline stages: the phases every stage does its part of, one after the other.
SHARED_BY_STAGES = ('teacher', 'make', 'forward', 'backward')
# The first steps compile, choose kernels and fill the allocator's cache: they are left out, and the first report comes soon.
WARMUP_STEPS = 2
FIRST_REPORT = 10

_timeline = None


class HostEvent:
    def record(self, stream=None):
        self.time = time.perf_counter()

    def query(self):
        return True

    def elapsed_time(self, end):
        return (end.time - self.time) * 1e3


class Timeline:
    def __init__(self, every, notes=(), stage=0, stages=1):
        self.every = every
        self.stage, self.stages = stage, stages
        self.notes = notes
        self.thread = threading.get_ident()
        self.on_gpu = torch.cuda.is_available()
        # Named, because a block's backward or a swap thread may have made another stream the current one.
        self.stream = torch.cuda.default_stream() if self.on_gpu else None
        self.stack = [('rest', frozenset())]
        self.suspended = 0
        self.steps = 0
        self.free = []
        self.marks = deque()
        self.clear()
        self.mark('rest')

    def clear(self):
        self.sums = dict.fromkeys(PHASES, 0.0)
        self.host_wait = 0.0
        self.counted = 0

    def mark(self, phase):
        if self.free:
            event = self.free.pop()
        else:
            event = torch.cuda.Event(enable_timing=True) if self.on_gpu else HostEvent()
        event.record(self.stream)
        self.marks.append((phase, event))

    def records_here(self):
        # A loader or writer thread runs beside the step. The backward runs the recomputed blocks in a thread of its own.
        return threading.get_ident() == self.thread or torch._C._current_graph_task_id() != -1

    def enter(self, phase):
        current, held = self.stack[-1]
        if phase in held:
            phase = current
        self.stack.append((phase, held | HOLDS.get(phase, frozenset())))
        if phase != current and not self.suspended:
            self.mark(phase)

    def leave(self):
        left, _ = self.stack.pop()
        phase, _ = self.stack[-1]
        if phase != left and not self.suspended:
            self.mark(phase)

    def harvest(self):
        """Add up the segments the GPU is through with."""
        while len(self.marks) > 1 and self.marks[1][1].query():
            phase, start = self.marks.popleft()
            if phase is not None:
                self.sums[phase] += start.elapsed_time(self.marks[0][1])
            self.free.append(start)

    def step(self):
        self.harvest()
        self.steps += 1
        self.counted += 1
        if self.steps == WARMUP_STEPS:
            self.clear()

    def report(self, step):
        if not self.counted or (step % self.every and self.steps != FIRST_REPORT):
            return {}
        self.mark(self.stack[-1][0])
        self.harvest()
        mine = [self.sums[phase] / self.counted for phase in PHASES] + [self.host_wait / self.counted]
        counted = self.counted
        self.clear()
        by_stage = _slowest_of_each_stage(mine, self.stage, self.stages)
        if not is_main_process():
            return {}
        names = (*PHASES, 'host_wait')
        named = [(name, own, max(column)) for name, own, column in zip(names, mine, zip(*by_stage))]
        together = {name: sum(column) for name, column in zip(names, zip(*by_stage)) if self.stages > 1 and name in SHARED_BY_STAGES}

        def others(name, own, most):
            if together.get(name, 0) > own:
                return f' (all {self.stages} stages {_ms(together[name])})'
            # In these two the GPU that is through first waits for the slowest.
            slower = name not in ('other_gpus', 'reduce') and most > 1.2 * own and most - own >= 1
            return f' (slowest GPU {_ms(most)})' if slower else ''
        parts = [f'{name} {_ms(own)}{others(name, own, most)}' for name, own, most in named[:-1] if max(own, most) >= 0.05]
        print(f'step {step} time, ms per step over the last {counted}: {"  ".join(parts)}  | sum {_ms(sum(mine[:-1]))}, '
              f'CPU waiting for the GPU {_ms(mine[-1])}')
        for note in self.notes:
            print(f'  {note}')
        self.notes = ()
        return {**{f'time/{name}': own for name, own, most in named if name == 'host_wait' or max(own, most) > 0},
                **{f'time/{name}_all_stages': total for name, total in together.items() if total > 0}}


def _ms(value):
    return f'{value:.0f}' if value >= 10 else f'{value:.1f}'


def _slowest_of_each_stage(values, stage, stages):
    """A row of the values for each pipeline stage, each the largest of the GPUs that run the stage."""
    if not torch_dist.is_initialized() or torch_dist.get_world_size() == 1:
        return [values]
    rows = torch.zeros(stages, len(values), dtype=torch.float64, device=get_accelerator().current_device_name())
    rows[stage] = torch.tensor(values)
    torch_dist.all_reduce(rows, op=torch_dist.ReduceOp.MAX)
    return rows.tolist()


def check_setting(config):
    """`log_step_timing`: every how many steps the time per phase is reported; 0 records nothing."""
    every = config.setdefault(KEY, DEFAULT_EVERY)
    if isinstance(every, bool) or not isinstance(every, int) or every < 0:
        raise ValueError(f'{KEY} must be a whole number of steps >= 0 (0 turns it off), got {every!r}')


# Optimizers that read numbers back from the GPU themselves.
READING_OPTIMIZERS = ('genericoptim', 'prodigy')


def reading_notes(config):
    """What the phases of this run hold besides their name."""
    optimizer = config.get('optimizer', {})
    notes = []
    if config.get('activation_checkpointing') and config.get('activation_checkpointing_fraction', 1.0) > 0:
        notes.append('backward includes the second forward of activation_checkpointing.')
    if 'zero' in config:
        notes.append('With [zero] the gradients are averaged over the GPUs in backward and optimizer; reduce is the loss alone.')
    if optimizer.get('gradient_release'):
        notes.append('With gradient_release the optimizer runs in backward.')
    if config.get('compile'):
        notes.append('With compile = true a text encoder inside a compiled layer counts as forward.')
    name = optimizer.get('type', '').lower()
    if name in READING_OPTIMIZERS or optimizer.get('stabilize'):
        notes.append(f'{optimizer["type"]} waits for the GPU itself, in optimizer: "CPU waiting for the GPU" reads too low.')
    return notes


def start(every, notes=(), stage=0, stages=1):
    """Begin to record, right before the first step. `notes`: what to know when reading this run's numbers. `stage`: the pipeline
    stage this process runs, of `stages`."""
    global _timeline
    _timeline = Timeline(every, notes, stage, stages) if every else None


class _Phase:
    __slots__ = ('timeline', 'name')

    def __init__(self, timeline, name):
        self.timeline, self.name = timeline, name

    def __enter__(self):
        self.timeline.enter(self.name)

    def __exit__(self, *error):
        self.timeline.leave()


def phase(name):
    """`with phase('forward'):`. Inside a compiled layer it does nothing: the time stays with the phase around the layer."""
    if torch.compiler.is_compiling() or _timeline is None or not _timeline.records_here():
        return nullcontext()
    return _Phase(_timeline, name)


@contextmanager
def host_wait():
    """Around a read of a GPU number: how long the CPU stood still for it."""
    started = time.perf_counter()
    try:
        yield
    finally:
        if _timeline is not None and not _timeline.suspended:
            _timeline.host_wait += (time.perf_counter() - started) * 1e3


@contextmanager
def suspended():
    """Around an eval, a preview or a save, which are not part of a step: nothing is recorded."""
    timeline = _timeline
    if timeline is None:
        yield
        return
    if not timeline.suspended:
        timeline.mark(None)
    timeline.suspended += 1
    try:
        yield
    finally:
        timeline.suspended -= 1
        if not timeline.suspended:
            timeline.mark(timeline.stack[-1][0])


def step_done():
    """The step's loss has been read, so the GPU is through with nearly all of it."""
    if _timeline is not None:
        _timeline.step()


def report(step):
    """The time/... numbers when a report is due (rank 0 prints them too), or {}. Every rank calls it on the same steps."""
    return {} if _timeline is None else _timeline.report(step)
