"""Measures looped versions of a model on data of a run, before any training (tools/loop_measure.py starts it in train.py).

A probe is a sample of the dataset with noise of one level, as a training batch has it. The error of a looped model on a probe is
|its output - the original's|^2 / |the original's output|^2, over everything it predicts (MiniMax-H3: pictures and sound), and its error
is the mean over the probes: 0 is the original itself."""

import itertools
import json
import math
import random
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn

from utils.common import all_ok, is_main_process, warn_ignored
from utils.dataset import split_batch
from utils.isolate_rng import isolate_rng
from utils.loop import files
from utils.loop.config import canonical
from utils.loop.convert import block_counts, convert, linears_of, restore, roots_of
from utils.loop.run import LoopRun, layers_of_blocks
from utils.loop.search import Choice, combine, loop_table, table_of, toml_of, without_the_loops
from utils.loop.stacks import NOT_LOOPED, STACKS, stacks_of
from utils.model_teacher import empty_weights, free_gpu_cache

# What a run does to the model or its loss, and the measuring has no use for.
PUT_ASIDE = ('adapter', 'teacher', 'rl', 'turbo', 'loop', 'preview', 'zero', 'fp8_training', 'blocks_to_swap', 'compile', 'ema_decay',
             'resume_from_checkpoint', 'monitoring', 'partition_method', 'partition_split')
OPTIONS = {'out': None, 'samples': 4, 'final_samples': 16, 'levels': [0.1, 0.35, 0.65, 0.9], 'lengths': [2, 3, 4, 6, 8, 12, 16],
           'sizes': [1], 'ranks': None, 'limit': 0.3, 'savings': [0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5], 'search': True, 'tables': [],
           'files': []}


def read_options(path):
    given = json.loads(Path(path).read_text())
    if unknown := sorted(set(given) - set(OPTIONS)):
        raise ValueError(f'{path}: unknown options {unknown}')
    return {**OPTIONS, **given}


def prepare_config(config):
    """Leaves of a training config what loads the plain model and its data."""
    model_type = canonical(config['model']['type'])
    if model_type not in STACKS:
        raise SystemExit(f'{config["model"]["type"]} cannot be looped: '
                         + NOT_LOOPED.get(model_type, 'its blocks are not known to utils/loop/stacks.py'))
    aside = [key for key in PUT_ASIDE if key in config]
    for key in aside:
        del config[key]
    if config['model'].pop('stream_loss', None) is not None:
        aside.append('model.stream_loss')
    for key in ('transformer_dtype', 'diffusion_model_dtype'):
        # For a frozen model under an adapter: a looped one is made of plain weights.
        if 'float8' in str(config['model'].get(key)):
            del config['model'][key]
            aside.append(f'model.{key}')
    if aside:
        warn_ignored(f'{", ".join(aside)}: not used while blocks are measured, which takes the model as [model] loads it.')
    config['pipeline_stages'] = 1


def _contents(value):
    """With the text of the files it names."""
    if isinstance(value, dict):
        return {k: _contents(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_contents(v) for v in value]
    if isinstance(value, str) and value.endswith('.toml') and Path(value).is_file():
        return Path(value).read_text()
    return value


def fingerprint(config, options, counts):
    """What results of an earlier start have to agree in to be used again. rows: the samples of the dataset, and how many it has."""
    return json.loads(json.dumps({'model': config['model'], 'data': _contents([config['dataset'], config.get('eval_datasets', [])]),
                                  'counts': counts, **{k: options.get(k) for k in ('samples', 'levels', 'rows')}}, default=str))


def _seed(number):
    for seed in (random.seed, np.random.seed, torch.manual_seed):
        seed(number)


def rows_of(count, samples):
    """The numbers of the samples to take of `count`: evenly over the dataset, and the first n of them are spread over it too."""
    samples = min(samples, count)
    return [i * count // samples for i in sorted(range(samples), key=lambda i: (int(f'{i:016b}'[::-1], 2), i))]


def make_probes(model, data, samples, levels, text_encoding, vae_encoding, device):
    """([(features, label)]: every level of the first sample, of the second..., the numbers of the samples and of how many)"""
    data.post_init(0, 1, {None: 1}, 1, {None: 1})
    for bucket in data.buckets:
        for part in bucket.datasets:
            # A training dataset: its samples with their captions.
            if hasattr(part, 'caption_dropout_rate'):
                part.caption_dropout_rate = 0
    rows, probes = rows_of(len(data), samples), []
    for i in rows:
        # The same draws on every rank and in every start: of a caption, and of the noise.
        _seed(1000 * i)
        row = data[i]
        if text_encoding is not None:
            row = text_encoding(row, evaluating=True)
        if vae_encoding is not None:
            row = vae_encoding(row)
        for level in levels:
            _seed(1000 * i + 1)
            features, label = model.prepare_inputs(dict(row), timestep_quantile=level)
            [(features, label)] = split_batch((features, label), 1)
            probes.append((tuple(moved(t, device) for t in features), tuple(moved(t, device) for t in label)))
    return probes, [*rows, len(data)]


def moved(t, device):
    if isinstance(t, tuple):
        return tuple(moved(v, device) for v in t)
    return t.to(device) if torch.is_tensor(t) else t


class Measuring:
    def __init__(self, config, model, options, probes, device):
        self.config, self.model, self.options, self.probes, self.device = config, model, options, probes, device
        self.model_type = canonical(config['model']['type'])
        self.counts = block_counts(model, self.model_type)
        # Without those this model has no block of (an Iris without pixel blocks).
        self.stacks = [s for s in stacks_of(self.model_type) if s.name in self.counts]
        self.levels = len(options['levels'])
        self.loss_fn = model.get_loss_fn()
        size = sum(p.numel() * p.element_size() for root in roots_of(model, self.model_type) for p in root.parameters())
        free = torch.cuda.mem_get_info()[0] if torch.cuda.is_available() else float('inf')
        # Room for the activations and for the blocks of a looped model beside those of the original.
        self.layer_by_layer = size * 1.25 + 2 ** 31 > free
        if self.layer_by_layer and is_main_process():
            print(f'The model has {size / 1e9:.1f} GB and the GPU {free / 1e9:.1f} GB free: its layers go to the GPU one at a time, which '
                  'takes many times as long. A search with fewer --lengths, --ranks and --samples is a shorter one.')
        self.original_layers = self.layers()
        self.original_size = self.size()
        self.references = []

    def size(self):
        return sum(p.numel() for root in roots_of(self.model, self.model_type) for p in root.parameters())

    def layers(self):
        layers = self.model.to_layers()
        for layer in layers:
            if isinstance(layer, nn.Module):
                layer.eval()
                if not self.layer_by_layer:
                    layer.to(self.device)
        return layers

    @torch.no_grad()
    def run(self, layers, state):
        for layer in layers:
            if self.layer_by_layer and isinstance(layer, nn.Module):
                layer.to(self.device)
                state = layer(state)
                layer.to('cpu')
            else:
                state = layer(state)
        return state

    def table(self, choices):
        return loop_table(choices, self.counts, len(stacks_of(self.model_type)) > 1)

    def with_room(self, job, from_now_on=False):
        """job(), and once more with the layers on the GPU one at a time if they do not fit together. `from_now_on`: what comes after it
        needs as much room."""
        try:
            return job()
        except torch.OutOfMemoryError:
            if self.layer_by_layer:
                raise
        print(f'Out of memory on the GPU: {"everything" if from_now_on else "this one"} is measured with a layer at a time on it, which takes '
              'many times as long.', flush=True)
        self.layer_by_layer = True
        try:
            for layer in self.original_layers:
                if isinstance(layer, nn.Module):
                    layer.to('cpu')
            free_gpu_cache()
            return job()
        finally:
            if not from_now_on:
                self.layer_by_layer = False
                free_gpu_cache()
                self.layers()

    def refer(self):
        """What the original gives for every probe. Samples for which it predicts nothing (a text row of Beers) are left out."""
        kept, references, left_out = [], [], 0
        for start in range(0, len(self.probes), self.levels):
            some = self.probes[start:start + self.levels]
            found = []
            for features, _ in some:
                with isolate_rng(include_cuda=torch.cuda.is_available()):
                    found.append([t.float().clone() for t in self.model.teacher_targets_of(self.run(self.original_layers, features))])
            if all(any(t.any() for t in targets) for targets in found):
                kept.extend(some)
                references.extend(found)
            else:
                left_out += 1
        if not kept:
            raise ValueError('the model predicts nothing for the samples of this dataset: it needs some with a picture to make')
        if left_out and is_main_process():
            print(f'{left_out} of {len(self.probes) // self.levels} samples are left out: the model predicts no picture for them.')
        self.probes, self.references = kept, references

    def error(self, output, i):
        difference = size = 0.0
        for found, reference in zip(self.model.teacher_targets_of(output), self.references[i], strict=True):
            difference = difference + (found.float() - reference).square().sum(dtype=torch.float64)
            size = size + reference.square().sum(dtype=torch.float64)
        return (difference / size).item()

    def looped(self, plan, made=None):
        """(the layers of the looped model, its parameters, what restore takes)"""
        originals = convert(self.model, plan, device=self.device, made=made)
        try:
            return self.layers(), self.size(), originals
        except BaseException:
            restore(self.model, self.model_type, originals)
            raise

    def compare(self, layers):
        """The numbers of a whole model on every probe."""
        if not self.references:
            self.refer()
        errors, losses, times = [], [], []
        for i, (features, label) in enumerate(self.probes):
            _wait()
            began = time.perf_counter()
            with isolate_rng(include_cuda=torch.cuda.is_available()):
                output = self.run(layers, features)
            _wait()
            times.append(time.perf_counter() - began)
            errors.append(self.error(output, i))
            with torch.no_grad():
                losses.append(float(self.loss_fn(output, label)))
        by_sample = np.array(errors).reshape(-1, self.levels)
        return {'error': float(by_sample.mean()),
                'spread': float(by_sample.mean(1).std(ddof=1) / math.sqrt(len(by_sample))) if len(by_sample) > 1 else None,
                'by_level': [float(v) for v in by_sample.mean(0)], 'loss': float(np.mean(losses)),
                'ms': 1000 * float(np.median(times[1:] or times)), 'samples': len(by_sample)}

    def plan(self, table):
        run = LoopRun({'model': self.config['model'], 'loop': table})
        run.make_plan(self.model)
        return run.plan

    def whole(self, table, plan=None):
        """compare() of the model a [loop] table makes, and its size."""
        def job():
            layers, size, originals = self.looped(plan or self.plan(table))
            try:
                return {**self.compare(layers), 'size': size / self.original_size}
            finally:
                restore(self.model, self.model_type, originals)
        return self.with_room(job)

    def ranks(self):
        """A 32nd, a 16th and an 8th of the width, as powers of two: from a quarter on, two passes with LoRAs hold more than two blocks."""
        if self.options['ranks'] is not None:
            return sorted(set(self.options['ranks']), reverse=True)
        widths = [min(m.weight.shape) for s in self.stacks for m in linears_of(s.get(self.model)[0], s.own).values()]
        width = sorted(widths)[len(widths) // 2]
        return sorted({0, *(max(1, 2 ** round(math.log2(width / part))) for part in (32, 16, 8))}, reverse=True)

    def starts(self):
        """[(stack, first block)] in the order the model runs them."""
        return [(stack.name, first) for stack in self.stacks for first in range(self.counts[stack.name])]

    def shapes(self, stack, first):
        """[(blocks replaced, size, times)] of the segments that begin at this block."""
        shapes = sorted((size * times, size, times) for size in self.options['sizes'] for times in
                        sorted({n // size for n in self.options['lengths'] if n >= 2 * size}))
        return [shape for shape in shapes if first + shape[0] <= self.counts[stack]]

    def segments_from(self, stack, first, ranks, done, write):
        """Measures every segment that begins at this block. The states of the probes are at the layer that runs it."""
        at = self.at[stack][first]
        beyond = set()      # ranks at which a shorter segment is past the limit already
        for _, size, times in self.shapes(stack, first):
            made = {}
            for rank in ranks:
                if (rank, size) in beyond:
                    continue
                choice = Choice(stack, first, size, times, rank)
                if choice.key in done:
                    result = done[choice.key]
                else:
                    def job(choice=choice, made=made):
                        try:
                            layers, parameters, originals = self.looped(self.plan(self.table([choice])), made)
                        except ValueError as e:
                            return {'error': None, 'why': str(e)}
                        try:
                            errors = [self.error(self.run(layers[at:], moved(state, self.device)), i) for i, state in enumerate(self.states)]
                        finally:
                            restore(self.model, self.model_type, originals)
                        return {'error': float(np.mean(errors)), 'saved': 1 - parameters / self.original_size}
                    result = self.with_room(job)
                    write(choice, result)
                    if result['error'] is None:
                        continue
                if result['error'] is not None and not result['error'] <= self.options['limit']:
                    beyond.add((rank, size))

    def search(self, done, write, turn=None):
        """Every start on one of the GPUs: each takes the next one when it is done with its last. `turn`: the _turn() of this search."""
        if not self.references:
            self.refer()
        layers, ranks = self.original_layers, self.ranks()
        classes = {s.name: type(s.get(self.model)[0]).__name__ for s in self.stacks}
        self.at = layers_of_blocks(layers, classes, self.counts)
        # Those of a video are larger than what the blocks leave free, so only the one that is used is on the GPU.
        self.states = [moved(features, 'cpu') for features, _ in self.probes[:self.options['samples'] * self.levels]]
        reached, began, spent, measured = 0, time.monotonic(), 0.0, 0
        starts = sorted(self.starts(), key=lambda s: self.at[s[0]][s[1]])
        new = []
        # Of each start the segments that an earlier start of the tool did not measure.
        ahead = [sum(Choice(stack, first, size, times, rank).key not in done for _, size, times in self.shapes(stack, first) for rank in ranks)
                 for stack, first in starts]

        def noted(choice, result):
            if result['error'] is not None:     # one that cannot be made takes no time
                new.append(choice)
            write(choice, result)
        for n in _in_turn(len(starts), turn):
            stack, first = starts[n]
            at, since = self.at[stack][first], time.monotonic()
            self.states = self.with_room(lambda: [moved(self.run(layers[reached:at], moved(state, self.device)), 'cpu') for state in self.states])
            reached = at
            self.segments_from(stack, first, ranks, done, noted)
            if new:
                spent, measured = spent + time.monotonic() - since, measured + len(new)
                new.clear()
            if is_main_process():
                # At most: the later ones run fewer layers, and those past the limit are left out.
                left = f', at most {spent / measured * sum(ahead[n + 1:]) / dist.get_world_size() / 60:.0f} more' if measured else ''
                print(f'segments from {stack} {first}: {n + 1} of {len(starts)} starts after {(time.monotonic() - began) / 60:.1f} minutes{left}', flush=True)
        self.states = None


def _wait():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


_turns, _meetings = itertools.count(), itertools.count()
_FAILED = 'loop_measure/failed'


def _store():
    return torch.distributed.distributed_c10d._get_default_store()


def _turn():
    """The name of the next work to share. Every rank calls it before anything can fail on one of them."""
    return f'loop_measure/turn{next(_turns)}'


def _in_turn(count, turn=None):
    """The numbers below `count`, each on the rank that asks first. They end early once a rank has failed."""
    if dist.get_world_size() == 1:
        yield from range(count)
        return
    store, key = _store(), turn or _turn()
    while not store.add(_FAILED, 0) and (n := store.add(key, 1) - 1) < count:
        yield n


def _failed(error):
    """Says so at once, and to the others, who may have hours of work left."""
    if dist.get_world_size() > 1:
        print(f'rank {dist.get_rank()} failed, the others stop after what they are at:\n' + ''.join(traceback.format_exception(error)), flush=True)
        _store().add(_FAILED, 1)
    return error


def _meet(error=None):
    """all_ok(error), however long the slowest rank takes: the calls of a process group give up after 10 minutes."""
    if (world := dist.get_world_size()) > 1:
        store, key = _store(), f'loop_measure/meet{next(_meetings)}'
        store.add(key, 1)
        # The launcher ends all of them when one dies.
        while store.add(key, 0) < world:
            time.sleep(0.2)
    all_ok(error)


def _gathered(values):
    everyone = [None] * dist.get_world_size()
    dist.all_gather_object(everyone, values)
    return everyone


def _shared_out(jobs, measure):
    """{name: result} of the jobs, divided among the GPUs."""
    names, results, error, turn = list(jobs), {}, None, _turn()
    try:
        for n in _in_turn(len(names), turn):
            results[names[n]] = measure(jobs[names[n]])
    except Exception as e:
        error = _failed(e)
    _meet(error)
    merged = {k: v for part in _gathered(results) for k, v in part.items()}
    return {name: merged[name] for name in names}


def run(config, model, data, options, text_encoding=None, vae_encoding=None, device=None):
    """The whole measurement; every rank calls it with the same data. A search writes report.txt, results.json and the plans, a call
    without one compared.txt and compared.json."""
    out = Path(options['out'])
    device = device or torch.device('cuda', torch.cuda.current_device())
    error = None
    try:
        out.mkdir(parents=True, exist_ok=True)
        probes, rows = make_probes(model, data, max(options['samples'], options['final_samples']), options['levels'], text_encoding, vae_encoding, device)
        # The room is the model's from here on.
        empty_weights([*(text_encoding.text_encoders if text_encoding is not None else ()), *([vae_encoding.vae] if vae_encoding is not None else ())])
        free_gpu_cache()
        measuring = Measuring(config, model, options, probes, device)
        # Hours before their turn comes.
        tables = {path: _checked(measuring, path, table_of(path)) for path in options['tables']}
        for path in options['files']:
            _checked(measuring, path, {'path': path})
        original = measuring.with_room(lambda: measuring.compare(measuring.original_layers), from_now_on=True)
        original.update(again=original['error'], parameters=measuring.original_size)
        options = {**options, 'samples': min(options['samples'], original['samples']), 'rows': rows}
        measuring.options = options
    except Exception as e:
        error = _failed(e)
    _meet(error)
    results = {'model': config['model']['type'], 'blocks': measuring.counts, 'original': original, 'options': options, 'segments': [],
               'plans': [], 'tables': [], 'files': []}
    if options['search']:
        measured = _search(measuring, config, options, out)
        choices = [Choice(**{k: m[k] for k in ('stack', 'first', 'size', 'times', 'rank', 'error', 'saved')})
                   for m in measured if m['error'] is not None and math.isfinite(m['error'])]
        results['segments'] = measured
        results['ranks'] = measuring.ranks()
        _write(results, out)
        results['plans'] = _plans(measuring, choices, options)
        _write(results, out)
    results['tables'] = [{'path': path, **result} for path, result in _shared_out(tables, measuring.whole).items()]
    # Last: loading a looped model writes over the weights of the original it shares.
    for path in options['files']:
        results['files'].append({'path': path, **_file(measuring, config, path)})
    _write(results, out, show=True)
    return results


def _checked(measuring, path, table):
    """The table, if it makes a looped version of this model."""
    try:
        if 'path' in table and not Path(path).is_file():
            raise ValueError('there is no such file')
        measuring.plan(table)
    except Exception as e:
        raise ValueError(f'{path}: {e}') from e
    return table


def _lines(file):
    for line in file.read_text().splitlines():
        try:
            yield json.loads(line)
        except ValueError:
            continue


def _search(measuring, config, options, out):
    """[{stack, first, size, times, rank, error, saved}], those of an earlier start that was stopped included."""
    mark = fingerprint(config, options, measuring.counts)
    done, error = {}, None
    if is_main_process():
        for file in sorted(out.glob('segments_*.jsonl')):
            lines = list(_lines(file))
            if lines and lines[0].get('of') == mark:
                done.update({line['key']: line for line in lines[1:]})
            else:
                file.unlink()
        if done:
            print(f'{len(done)} segments were measured by an earlier start with this output folder')
    [done] = [d for d in _gathered(done)[:1]]
    dist.barrier()
    mine, turn = [], _turn()
    try:
        file = out / f'segments_{dist.get_rank()}.jsonl'
        new = not file.exists()
        with open(file, 'a') as f:
            # A start that was killed can leave half a line.
            f.write('' if new else '\n')
            if new:
                f.write(json.dumps({'of': mark}) + '\n')

            def write(choice, result):
                line = {'key': choice.key, **{k: getattr(choice, k) for k in ('stack', 'first', 'size', 'times', 'rank')}, **result}
                mine.append(line)
                f.write(json.dumps(line) + '\n')
                f.flush()
            measuring.search(done, write, turn)
    except Exception as e:
        error = _failed(e)
    _meet(error)
    everything = {**done, **{line['key']: line for part in _gathered(mine) for line in part}}
    return sorted(everything.values(), key=lambda m: (m['stack'], m['size'], m['times'], m['rank'], m['first']))


def _plans(measuring, choices, options):
    """The best guess for every part to save, with LoRAs and without, measured as a whole; and what the same blocks do without loops."""
    found, seen = {}, set()
    for kind, some in (('any', choices), ('rank 0', [c for c in choices if c.rank == 0])):
        for target, chosen in combine(some, measuring.counts, options['savings']).items():
            keys = tuple(c.key for c in chosen)
            if keys and keys not in seen:
                seen.add(keys)
                found[f'{kind}, {target:.0%}'] = chosen
    if not found:
        return []
    tables = {name: measuring.table(chosen) for name, chosen in found.items()}
    measured = _shared_out({**tables, **{f'{name} without': without_the_loops(t) for name, t in tables.items()}},
                           lambda table: measuring.whole(table, None if table['segments'] else _only_kept(measuring, table)))
    return sorted(({'target': name, 'table': table, 'guess': sum(c.error for c in found[name]), **measured[name],
                    'without_loops': measured[f'{name} without']['error']} for name, table in tables.items()),
                  key=lambda p: (-p['size'], p['error']))


def _only_kept(measuring, table):
    from utils.loop.config import _blocks
    from utils.loop.plan import LoopPlan, stack_executions
    keep = table['keep'] if isinstance(table['keep'], dict) else {next(iter(measuring.counts)): table['keep']}
    return LoopPlan(measuring.model_type, measuring.counts,
                    {name: stack_executions(count, _blocks(keep[name], 'keep') if name in keep else None, []) for name, count in
                     measuring.counts.items()})


def _file(measuring, config, path):
    """compare() of a trained looped model against the original."""
    result, error = None, None
    try:
        plan = measuring.plan({'path': path})

        def job():
            originals = convert(measuring.model, plan, start=False, device=measuring.device)
            try:
                files.load(measuring.model, plan, path)
                return {**measuring.compare(measuring.layers()), 'size': measuring.size() / measuring.original_size}
            finally:
                restore(measuring.model, measuring.model_type, originals)
        result = measuring.with_room(job)
    except Exception as e:
        error = _failed(e)
    _meet(error)
    return result


def _row(name, r, levels):
    spread = f' ±{r["spread"]:.4f}' if r.get('spread') is not None else ''
    return (f'{name:<28} {100 * r.get("size", 1):6.1f}%  {r["error"]:.4f}{spread:<9} {r["loss"]:9.4f} {r["ms"]:8.0f}   '
            + ' '.join(f'{v:7.4f}' for v in r['by_level']))


def report_of(results):
    """The report as text."""
    options, original = results['options'], results['original']
    kinds = results['blocks']
    blocks = ', '.join(f'{count} {name}' if len(kinds) > 1 else str(count) for name, count in kinds.items())
    lines = [f'Looping {results["model"]}: {blocks} blocks, {original["parameters"] / 1e6:,.1f}M parameters', '',
             'error: |output - the original\'s|^2 / |the original\'s|^2, the mean over the probes, before any training unless the line is of a file.',
             f'Probes: {original["samples"]} samples ({options["samples"]} for the single segments) x noise levels {options["levels"]} (quantiles of what the '
             f'config trains). ±: standard error over the samples.',
             f'Control, the original against itself: {original["again"]:.2e}']
    levels = options['levels']
    header = f'{"":<28} {"size":>7}  {"error":<15} {"loss":>9} {"ms":>8}   ' + ' '.join(f'{f"q{v:g}":>7}' for v in levels)
    if results['segments']:
        lines += ['', 'One segment at a time, all other blocks as they are: error (parameters saved). Rows: the first block of the segment.']
        groups = {}
        for m in results['segments']:
            groups.setdefault((m['stack'], m['size'], m['rank']), {})[m['first'], m['times']] = m
        for (stack, size, rank), cells in sorted(groups.items()):
            times = sorted({t for _, t in cells})
            of = f'{size} blocks' if size > 1 else 'one block'
            lines += ['', f'{stack}, {of} x times, rank {rank}', '  first ' + ''.join(f'{f"x{t}":>16}' for t in times)]
            for first in sorted({f for f, _ in cells}):
                row = []
                for t in times:
                    m = cells.get((first, t))
                    row.append(f'{"-":>16}' if m is None or m['error'] is None else
                               f'{m["error"]:>9.4f} ({100 * m["saved"]:.0f}%)'.rjust(16))
                lines.append(f'{first:>7} ' + ''.join(row))
        lines.append(f'-: does not fit, cannot be built, or a shorter one from the same block is past --limit {options["limit"]} already')
        if whys := sorted({m['why'] for m in results['segments'] if m.get('why')}):
            lines += [f'Not possible: {why}' for why in whys[:3]]
    if results['plans']:
        lines += ['', 'Segments put together, each measured as a whole model. guess: the sum of its segments\' errors. deleted: the same blocks',
                  'kept and none of them run again, the control for what the loops do.', '', header + '    guess  deleted', _row('original', original, levels)]
        for i, p in enumerate(results['plans'], 1):
            lines.append(_row(f'plan {i} ({p["target"]})', p, levels) + f'  {p["guess"]:7.4f}  {p["without_loops"]:7.4f}')
        lines += ['', 'What is best before training need not be best after it, and rank 0 depends on training the most: tools/loop_measure.py',
                  '--trial_steps trains the plans for a while and measures them again.']
    for title, key in (('[loop] tables', 'tables'), ('Looped models', 'files')):
        if results[key]:
            lines += ['', f'{title}:', header, _row('original', original, levels)]
            for i, r in enumerate(results[key], 1):
                lines += [f'  {i}: {r["path"]}', _row(f'  {i}', r, levels)]
    for i, p in enumerate(results['plans'], 1):
        lines += ['', toml_of(p['table'], _notes(i, p)).rstrip()]
    return '\n'.join(lines) + '\n'


def _notes(i, p):
    return (f'plan {i}: {100 * p["size"]:.1f}% of the parameters, error {p["error"]:.4f} before training',)


def _write(results, out, show=False):
    error = None
    try:
        if is_main_process():
            searched, report = results['options']['search'], report_of(results)
            text, numbers = ('report.txt', 'results.json') if searched else ('compared.txt', 'compared.json')
            (out / text).write_text(report)
            (out / numbers).write_text(json.dumps(results, indent=1))
            if searched:
                for old in out.glob('plan_*.toml'):
                    old.unlink()
            for i, p in enumerate(results['plans'], 1):
                (out / f'plan_{i:02d}.toml').write_text(toml_of(p['table'], _notes(i, p)))
            if show:
                print(report)
                print(f'Written to {out / text}')
    except Exception as e:
        error = e
    all_ok(error)
