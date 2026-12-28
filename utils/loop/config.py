"""The [loop] table: which blocks of the model run several times in place of others, and how that model is trained.

    [loop]
    keep = '0-1, 14-33'                     # the original's blocks that stay, counted from 0; default: all of them
    segments = [{blocks = 1, times = 13}]   # counted among the kept blocks: a number or [first, last]
    rank = 512                              # LoRA of every pass on the shared matrices; 0: the passes share everything
    path = '/runs/x/epoch10/model.safetensors'  # go on from a looped model instead of making one

A model with two kinds of blocks has a list of each: `keep = {double = '0-4', single = '0, 9-37'}` and `stack = 'single'` in the
segments. A run that makes a looped model is a distillation: [teacher] is the original model unless it says otherwise.
"""

import dataclasses
import math
import re

from models.teacher_guidance import is_anima_teacher
from utils.common import ABOVE_THE_TABLES, warn_ignored
from utils.loop.plan import ORDERS, Segment
from utils.loop.stacks import NOT_LOOPED, STACKS, canonical, stacks_of

KEY = 'loop'
SEGMENT_KEYS = ('blocks', 'times', 'rank', 'order', 'stack')
PLAN_KEYS = ('keep', 'segments', 'rank', 'order', 'pass_embedding')
KEYS = PLAN_KEYS + ('train', 'feature_weight', 'data_weight', 'path')
TRAIN = ('all', 'looped', 'lora')
# TinyLoop's code (arXiv:2612.10823) weighs its feature loss 0.01 as a mean over the elements of the raw features. Ours is
# relative to the teacher's own spread, so the number is not theirs: at 0.1 a block that misses all of its target counts as
# much as a tenth of an output that misses all of its own.
DEFAULT_FEATURE_WEIGHT = 0.1


@dataclasses.dataclass
class LoopSettings:
    model_type: str
    segments: list          # [Segment], stack set
    keep: dict              # stack name -> [block numbers]; a stack without an entry keeps all
    pass_embedding: bool
    train: str
    feature_weight: float
    data_weight: float
    path: str | None


def is_on(config):
    return KEY in config


def makes_a_loop(config):
    """Whether the run turns the model into a looped one (and does not go on from one)."""
    return is_on(config) and config[KEY].get('path') is None


def whole(value, what, low=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < low:
        raise ValueError(f'[{KEY}] {what} must be a whole number >= {low}, got {value!r}')
    return value


def _weight(table, key, default):
    value = table.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f'[{KEY}] {key} must be a number >= 0, got {value!r}')
    return float(value)


def _span(value, what):
    """(first, last) of a block number or a [first, last] pair."""
    if isinstance(value, list):
        if len(value) != 2:
            raise ValueError(f'[{KEY}] {what} must be a block number or [first, last], got {value!r}')
        first, last = (whole(v, what) for v in value)
        if last < first:
            raise ValueError(f'[{KEY}] {what}: {value!r} ends before it begins')
        return first, last
    return whole(value, what), value


def _blocks(value, what):
    """The block numbers of '0-1, 14-33'. A list of numbers or of [first, last] pairs says the same; TOML files take no list of both."""
    items = value
    if isinstance(value, str):
        items = []
        for part in value.split(','):
            found = re.fullmatch(r'\s*(\d+)\s*(?:-\s*(\d+)\s*)?', part)
            if found is None:
                raise ValueError(f"[{KEY}] {what} must be block numbers and ranges like '0-1, 14-33', got {value!r}")
            items.append([int(found[1]), int(found[2] or found[1])])
    elif not isinstance(value, list):
        raise ValueError(f"[{KEY}] {what} must be block numbers and ranges like '0-1, 14-33', got {value!r}")
    out = []
    for item in items:
        first, last = _span(item, what)
        out.extend(range(first, last + 1))
    if out != sorted(set(out)):
        raise ValueError(f'[{KEY}] {what} has to name each block once, in increasing order, got {value!r}')
    return out


def parse_segment(entry, i, names, rank, order):
    where = f'segments[{i}]'
    if not isinstance(entry, dict):
        raise ValueError(f'[{KEY}] {where} must be a table like {{blocks = [2, 4], times = 3}}, got {entry!r}')
    unknown = sorted(set(entry) - set(SEGMENT_KEYS))
    missing = [k for k in ('blocks', 'times') if k not in entry]
    if unknown or missing:
        raise ValueError(f'[{KEY}] {where}: ' + '; '.join(
            ([f'unknown keys {unknown} (known: {", ".join(SEGMENT_KEYS)})'] if unknown else [])
            + ([f'missing {missing}'] if missing else [])))
    first, last = _span(entry['blocks'], f'{where}.blocks')
    segment_order = entry.get('order', order)
    if segment_order not in ORDERS:
        raise ValueError(f'[{KEY}] {where}.order must be one of {ORDERS}, got {segment_order!r}')
    stack = entry.get('stack')
    if stack is None:
        if len(names) > 1:
            raise ValueError(f'[{KEY}] {where} needs stack, one of {names}: this model has a list of blocks of each kind')
        stack = names[0]
    elif stack not in names:
        raise ValueError(f'[{KEY}] {where}.stack must be one of {names}, got {stack!r}')
    return Segment(first, last, whole(entry['times'], f'{where}.times', 1), whole(entry.get('rank', rank), f'{where}.rank'),
                   segment_order, stack)


def parse(config):
    """The LoopSettings of the config, or None without the table."""
    if not is_on(config):
        return None
    table = config[KEY]
    if not isinstance(table, dict):
        raise ValueError(f'[{KEY}] must be a table, got {table!r}')
    unknown = sorted(set(table) - set(KEYS))
    if unknown:
        raise ValueError(f'[{KEY}] has unknown keys {unknown}; known keys: {", ".join(KEYS)}. {ABOVE_THE_TABLES}')
    model_type = canonical(config['model']['type'])
    names = [s.name for s in stacks_of(model_type)]
    path = table.get('path')
    if path is not None and (not isinstance(path, str) or not path.strip()):
        raise ValueError(f'[{KEY}] path must be the path of a looped model, got {path!r}')
    rank = whole(table.get('rank', 0), 'rank')
    order = table.get('order', 'group')
    if order not in ORDERS:
        raise ValueError(f'[{KEY}] order must be one of {ORDERS}, got {order!r}')
    segments, keep = [], {}
    if path is None:
        entries = table.get('segments')
        if not isinstance(entries, list) or not entries:
            raise ValueError(f'[{KEY}] needs segments, the kept blocks that run several times, like '
                             'segments = [{blocks = [2, 4], times = 3}]; or path, a looped model to go on from. '
                             'tools/loop_measure.py proposes them for a model.')
        segments = [parse_segment(entry, i, names, rank, order) for i, entry in enumerate(entries)]
        given = table.get('keep')
        if isinstance(given, dict):
            if wrong := sorted(set(given) - set(names)):
                raise ValueError(f'[{KEY}] keep names {wrong}, and the blocks of this model are {names}')
            keep = {name: _blocks(value, f'keep.{name}') for name, value in given.items()}
        elif given is not None:
            if len(names) > 1:
                raise ValueError(f'[{KEY}] keep has to say which blocks: keep = {{{names[0]} = \'...\', {names[1]} = \'...\'}}')
            keep = {names[0]: _blocks(given, 'keep')}
    pass_embedding = table.get('pass_embedding', True)
    if not isinstance(pass_embedding, bool):
        raise ValueError(f'[{KEY}] pass_embedding must be true or false, got {pass_embedding!r}')
    train = table.get('train', 'all')
    if train not in TRAIN:
        raise ValueError(f'[{KEY}] train must be one of {TRAIN}, got {train!r}')
    return LoopSettings(model_type, segments, keep, pass_embedding, train,
                        _weight(table, 'feature_weight', DEFAULT_FEATURE_WEIGHT), _weight(table, 'data_weight', 1.0), path)


def _ignore(config, key, why):
    del config[key]
    warn_ignored(f'[{key}] is ignored: {why}')


def apply_loop_config_defaults(config):
    """Checks [loop] and settles what does not go with it. Before the defaults of [turbo] and [rl], which read [teacher]."""
    if not is_on(config):
        return
    model_type = canonical(config['model']['type'])
    if model_type not in STACKS:
        reason = NOT_LOOPED.get(model_type, 'its blocks are not known to utils/loop/stacks.py')
        warn_ignored(f'[{KEY}] is ignored with model type {config["model"]["type"]!r}: {reason}')
        del config[KEY]
        return
    settings = parse(config)
    table = config[KEY]
    if settings.path is not None:
        given = [k for k in PLAN_KEYS if k in table]
        if given:
            warn_ignored(f'[{KEY}] {", ".join(given)}: ignored with path, the looped model it names says which blocks run and how often.')
            for key in given:
                del table[key]
        if config['model'].pop('merge_adapters', None):
            warn_ignored(f'[model] merge_adapters is ignored with [{KEY}] path: the file has the weights of the whole model, and what is merged '
                         'into the original before it is read is replaced. Merge the adapters in the run that makes the looped model.')
        if isinstance(config.get('adapter'), dict) and config['adapter'].pop('fuse_adapters', None):
            warn_ignored(f'[adapter] fuse_adapters is ignored with [{KEY}] path, for the reason merge_adapters is: the file has the weights of the '
                         'whole model.')
        if 'adapter' in config and 'train' in table:
            warn_ignored(f'[{KEY}] train is ignored with [adapter], which freezes the model and trains its own weights.')
            del table['train']
    else:
        first = (f'a run that makes a looped model has to distil the original into it first. Train that one, then a second run '
                 f'with [{KEY}] path = its model.safetensors')
        if isinstance(config.get('adapter'), dict) and config['adapter'].get('fuse_adapters'):
            warn_ignored(f'[adapter] fuse_adapters is ignored with the rest of [adapter] in a run that makes a looped model: [model] '
                         'merge_adapters merges them into the original before it is looped.')
        for key, what in (('adapter', 'puts an adapter on it'), ('rl', 'trains it on rewards'), ('turbo', 'makes it a few-step model')):
            if key in config:
                _ignore(config, key, f'{first} {what}.')
        # The [teacher] of every model, on unless the config says loss_weight = 0.
        teacher = config.setdefault('teacher', {})
        if isinstance(teacher, dict):
            if model_type == 'anima_refiner' and is_anima_teacher(teacher):
                warn_ignored(f'[teacher] is ignored with [{KEY}] where it names a stock Anima (transformer_path, llm_path): that teacher mixes the '
                             'target and has no hidden states to compare. The original of the looped model is the teacher.')
                teacher.clear()
            teacher.setdefault('loss_weight', 1.0)
            if model_type == 'moss_image' and not teacher.get('references', True):
                warn_ignored(f'[teacher] references = false is ignored with [{KEY}]: the looped model has to learn from the original what it does '
                             'with reference images too.')
            if model_type == 'moss_image':
                teacher['references'] = True
    if 'teacher' not in config:
        given = [k for k in ('feature_weight', 'data_weight') if k in table]
        if given:
            warn_ignored(f'[{KEY}] {", ".join(given)}: ignored without a [teacher], the original model the looped one is compared with.')
            for key in given:
                del table[key]
    if model_type == 'iris' and config['model'].get('repa_weight') and 'teacher' in config:
        warn_ignored(f'[model] repa_weight is ignored with [{KEY}]: the teacher has no use for the layer that computes it.')
        config['model']['repa_weight'] = 0.0
    if model_type == 'moss_image' and config.get('compile') and 'teacher' in config:
        warn_ignored(f"compile = true is ignored with [{KEY}] on MOSS-Image: its teacher runs the model's layers outside of the compiled pipeline.")
        config['compile'] = False
    if config.get('blocks_to_swap'):
        warn_ignored(f'blocks_to_swap is ignored with [{KEY}]: it moves the weights of a block away after the block ran, and a later pass '
                     'needs them. The looped model holds fewer weights as it is.')
        del config['blocks_to_swap']
    if config.get('optimizer', {}).get('gradient_release'):
        warn_ignored(f'[optimizer] gradient_release is ignored with [{KEY}]: it steps a weight as soon as its gradient is there, and a '
                     'shared one gets a part of it from every pass.')
        config['optimizer']['gradient_release'] = False
    if 'zero' in config and (config.get('reentrant_activation_checkpointing') or config.get('activation_checkpointing') == 'unsloth'):
        # ZeRO counts on one gradient a weight and backward; a reentrant checkpoint gives one a pass, which stage 2 refuses and
        # stage 3 can turn into wrong weights without a word.
        warn_ignored(f"activation_checkpointing = 'unsloth' and reentrant_activation_checkpointing are ignored with [{KEY}] and [zero]: "
                     'activation_checkpointing = true with the non-reentrant checkpoint is used, the one that gives a shared weight its '
                     'whole gradient at once.')
        config['activation_checkpointing'] = True
        config['reentrant_activation_checkpointing'] = False
