"""The [rl] table (docs/rl.md): its keys, their defaults and what it makes of the rest of the config."""

import dataclasses
import math

from utils.common import warn_ignored
from utils.rl.objectives import DIRECTION_METHODS, METHODS
from utils.rl.rewards import NAMES as REWARD_NAMES
from utils.rl.rewards import reward_class
from utils.rl.rewards.base import fill_table

KEY = 'rl'
# The tables that may be given several times, with double brackets.
SEVERAL = ('vlm', 'http', 'custom')
FEW_PROMPTS = 16

DEFAULTS = {
    'method': 'rdm',
    # Left out: candor, and adversarial when the dataset has real images.
    'rewards': None,
    'real_images': True,
    'prompts_per_rollout': 32,
    'images_per_prompt': 16,
    'updates_per_rollout': None,
    # 'all', or how many of the steps of each image are trained.
    'train_steps': None,
    'steps': None,
    'shift': None,
    'cfg': 1.0,
    'guidance': None,
    'rollout_batch_size': 4,
    'kl_beta': None,
    'seed': 0,
    'save_samples_every': 10,
    'save_samples_prompts': 4,
}
# Keys of one method only, or of some.
METHOD_DEFAULTS = {
    'rdm': {'eta': 1.0, 'kernel': 'gaussian', 'bandwidth': 0.5, 'features': 'latent', 'features_weight': 1.0,
            'features_layer': None, 'features_sigma': 0.5},
    'art': {'eta': 1.0},
    'nft': {'beta': 1.0, 'old_decay_step': 0.001, 'old_decay_max': 0.5},
    'grpo': {'clip_range': None},
    'spin': {'beta': None, 'guard': None, 'refresh_every': 300},
}
# What a method uses for the keys above that are None.
BY_METHOD = {
    'rdm': {'updates_per_rollout': 2, 'train_steps': 'all', 'kl_beta': 0.001},
    'art': {'updates_per_rollout': 2, 'train_steps': 'all', 'kl_beta': 0.001},
    'nft': {'updates_per_rollout': 1, 'train_steps': 4, 'kl_beta': 0.0},
    'grpo': {'updates_per_rollout': 1, 'train_steps': 2, 'kl_beta': 0.0},
    'spin': {'updates_per_rollout': 1, 'train_steps': 4, 'kl_beta': 0.0},
}
DEFAULT_STEPS = 10
# Keys that shape or weigh the ordinary loss, at the top level and in [model].
LOSS_KEYS = ('huber_delta', 'smooth_l1_beta', 'uncond_fraction')
MODEL_LOSS_KEYS = ('min_snr_gamma', 'debiased_estimation_loss', 'diff_loss_weight', 'edit_diff_loss_weight', 'cfg_drop_rate',
                   'editing_cfg_drop_rate', 'repa_weight', 'text_loss_weight')
# [model] keys that choose the noise levels a run trains on: a rollout trains the levels it was made at.
NOISE_KEYS = ('shift', 'logit_mean', 'logit_std', 'first_frame_conditioning_p', 'timestep_sample_method', 'sigmoid_scale', 'min_t', 'max_t', 'flux_shift', 'lumina_shift', 'image_shift',
              'clean_end_share', 'clean_end_share_refresh_every', 'multiscale_loss_weight', 'sigma_mean', 'sigma_std', 'sigma_cutoff',
              'uniform_fraction')


@dataclasses.dataclass(frozen=True)
class Plan:
    """How a rollout is cut into optimizer steps. An item is one state of one image; a micro batch holds `rows` rows of one
    prompt at one noise level."""
    # Prompts of one data-parallel replica in a rollout, and images of each.
    prompts: int
    images: int
    updates: int
    # The noise levels each image is trained at.
    levels: int
    rows: int
    # Micro batches of one replica in one optimizer step.
    accumulation: int
    replicas: int

    @property
    def images_per_step(self):
        """Images, over all replicas, an optimizer step learns from."""
        return self.prompts * self.replicas * self.images // self.updates


def _round_up(value, multiple):
    return math.ceil(value / multiple) * multiple


def plan(table, levels, replicas, micro_batch_size):
    """The Plan for this many trained noise levels, data-parallel replicas and rows per micro batch. What does not divide
    evenly is rounded up, with a word about it."""
    method, updates = table['method'], table['updates_per_rollout']
    # rdm gives each update prompts of its own, the others images of every prompt.
    by_prompt = method == 'rdm'
    prompts = _round_up(table['prompts_per_rollout'], replicas * (updates if by_prompt else 1))
    parts = 1 if by_prompt else updates
    images = _round_up(table['images_per_prompt'], parts)
    if method == 'spin':
        # A real image and the model's own make two rows, which stay together.
        pairs = min(max(micro_batch_size // 2, 1), images // parts)
        images = _round_up(images, parts * pairs)
        rows, micro_images = 2 * pairs, pairs
    else:
        rows = micro_images = min(micro_batch_size, images // parts)
        images = _round_up(images, parts * rows)
    notes = [f'{name} = {table[name]} is rounded up to {value}' for name, value in
             (('prompts_per_rollout', prompts), ('images_per_prompt', images)) if value != table[name]]
    if notes:
        warn_ignored(f'[rl] {" and ".join(notes)}, to divide over {replicas} data-parallel replica(s), {updates} update(s) and '
                     f'micro batches of {rows} rows.')
    if prompts // (updates if by_prompt else 1) < FEW_PROMPTS:
        warn_ignored(f'[rl] an optimizer step sees {prompts // (updates if by_prompt else 1)} different prompts. The direction '
                     f'one prompt gives is mostly noise, which only many prompts average out: use at least {FEW_PROMPTS} '
                     '(prompts_per_rollout).')
    items = prompts // replicas * images * levels
    return Plan(prompts // replicas, images, updates, levels, rows, items // (micro_images * updates), replicas)


def is_on(config):
    return KEY in config


def needs_vae(config):
    """Whether the run decodes its images: for a reward that looks at them, or to save some."""
    table = config.get(KEY)
    return table is not None and (any(kind != 'candor' for kind, _, _ in table['reward_tables'])
                                  or bool(table['save_samples_every']))


def _whole(table, key, least):
    value = table[key]
    if type(value) is not int or value < least:
        raise ValueError(f'[rl] {key} must be a whole number of at least {least}, got {value!r}')


def _number(table, key, least=0.0, above=False, most=math.inf):
    value = table[key]
    good = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    if not good or value < least or (above and value == least) or value > most:
        limits = f'{"above" if above else "of at least"} {least:g}' + ('' if most == math.inf else f' and at most {most:g}')
        raise ValueError(f'[rl] {key} must be a number {limits}, got {value!r}')


def _choice(table, key, allowed):
    if table[key] not in allowed:
        raise ValueError(f'[rl] {key} must be one of {", ".join(map(repr, allowed))}, got {table[key]!r}')


def _reward_tables(table, names):
    """[(kind, name, settings)] of the rewards in use, in the order of `names`."""
    found = []
    for kind in names:
        given = table.get(kind, {})
        several = isinstance(given, list)
        if several and kind not in SEVERAL:
            raise ValueError(f'[rl.{kind}] is one table: write it with single brackets')
        entries = given if several else [given]
        if not entries or not all(isinstance(entry, dict) for entry in entries):
            raise ValueError(f'[rl.{kind}] must be a table, got {given!r}')
        for number, entry in enumerate(entries, 1):
            found.append((kind, kind if len(entries) == 1 else f'{kind}{number}',
                          fill_table(kind, entry, reward_class(kind).defaults)))
    return found


def _choose_rewards(table):
    """The names of the rewards, checked. None in the table: the ones that need no other model than the dataset gives."""
    names = table['rewards']
    if table['method'] == 'spin':
        given = [name for name in REWARD_NAMES if name in table]
        if names or given:
            warn_ignored(f"[rl] {', '.join(['rewards'] * bool(names) + given)} ignored: method = 'spin' compares the dataset's "
                         'images with the model\'s own and scores nothing.')
        if not table['real_images']:
            raise ValueError("[rl] method = 'spin' learns from the dataset's images, and real_images = false says there are "
                             "none. Use method = 'rdm' with rewards = ['candor'].")
        return []
    chosen = names is None
    if chosen:
        names = ['candor', 'adversarial'] if table['real_images'] else ['candor']
        # A table written for a reward asks for it.
        names += [name for name in REWARD_NAMES if name in table and name not in names]
    if isinstance(names, str):
        names = [names]
    if not isinstance(names, list) or not names or not all(isinstance(name, str) for name in names):
        raise ValueError(f'[rl] rewards must be a list of names from {", ".join(REWARD_NAMES)}, got {names!r}')
    if unknown := [name for name in names if name not in REWARD_NAMES]:
        raise ValueError(f'[rl] rewards has unknown names: {", ".join(unknown)}. There are {", ".join(REWARD_NAMES)}.')
    names = list(dict.fromkeys(names))
    if not chosen:
        if unused := [name for name in REWARD_NAMES if name in table and name not in names]:
            warn_ignored(f"[rl.{'], [rl.'.join(unused)}] ignored: not in rewards = {names}.")
    if not table['real_images']:
        without = [name for name in names if reward_class(name).needs_real_images]
        if without:
            warn_ignored(f"[rl] reward {', '.join(without)} ignored: it compares with the dataset's images, and real_images = "
                         'false says there are none.')
            names = [name for name in names if name not in without]
        if not names:
            raise ValueError('[rl] no reward is left with real_images = false: use candor, vlm, tags, hpsv3, http or custom')
    if chosen:
        print(f"[rl] no rewards given: using {' + '.join(names)}, which need no scores from outside.", flush=True)
    return names


def _several_images(table):
    if table['method'] != 'spin' and table['images_per_prompt'] < 2:
        raise ValueError('[rl] images_per_prompt must be at least 2: the images of a prompt are compared with each other')


def apply_rl_config_defaults(config):
    """Check [rl], fill in its defaults and put aside what an [rl] run cannot use. Afterwards config['rl'] has every key of
    its method and `reward_tables`."""
    if KEY not in config:
        return
    given = config[KEY]
    if not isinstance(given, dict):
        raise ValueError(f'{KEY} must be a table: write [rl], got {given!r}')
    method = given.get('method', DEFAULTS['method'])
    if method not in METHODS:
        raise ValueError(f'[rl] method must be one of {", ".join(METHODS)}, got {method!r}')
    own = METHOD_DEFAULTS[method]
    others = {key for keys in METHOD_DEFAULTS.values() for key in keys} - set(own)
    if foreign := sorted(set(given) & others):
        warn_ignored(f"[rl] {', '.join(foreign)} ignored: method = '{method}' has no use for it.")
    known = {*DEFAULTS, *own, *others, *REWARD_NAMES}
    if unknown := sorted(set(given) - known):
        warn_ignored(f'[rl] has unknown keys, which are ignored: {", ".join(unknown)}')
    table = {**DEFAULTS, **own}
    if method == 'spin':
        table['images_per_prompt'] = 1
        table['prompts_per_rollout'] = 64
    table.update({key: value for key, value in given.items() if key in known - others})
    for key, value in BY_METHOD[method].items():
        if table[key] is None:
            table[key] = value

    for key in ('prompts_per_rollout', 'images_per_prompt', 'updates_per_rollout', 'rollout_batch_size', 'save_samples_prompts'):
        _whole(table, key, 1)
    for key in ('seed', 'save_samples_every'):
        _whole(table, key, 0)
    _several_images(table)
    if table['steps'] is not None:
        _whole(table, 'steps', 2)
    if table['train_steps'] != 'all':
        if type(table['train_steps']) is not int or table['train_steps'] < 1:
            raise ValueError(f"[rl] train_steps must be 'all' or a whole number of at least 1, got {table['train_steps']!r}")
    _number(table, 'cfg')
    _number(table, 'kl_beta')
    if table['shift'] is not None:
        _number(table, 'shift', above=True)
    if table['guidance'] is not None:
        _number(table, 'guidance')
    if not isinstance(table['real_images'], bool):
        raise ValueError(f'[rl] real_images must be true or false, got {table["real_images"]!r}')
    if method in DIRECTION_METHODS:
        _number(table, 'eta', above=True)
    if method == 'rdm':
        _choice(table, 'kernel', ('gaussian', 'linear'))
        _choice(table, 'features', ('latent', 'model'))
        _number(table, 'bandwidth', above=True)
        _number(table, 'features_weight')
        _number(table, 'features_sigma', above=True, most=1)
        if table['features_layer'] is not None:
            _whole(table, 'features_layer', 1)
        unused = [key for key in ('features_weight', 'features_layer', 'features_sigma') if key in given]
        if table['features'] == 'latent' and unused:
            warn_ignored(f"[rl] {', '.join(unused)} ignored: features = 'latent' reads no layer of the model.")
        if table['kernel'] == 'linear' and 'bandwidth' in given:
            warn_ignored('[rl] bandwidth ignored: a linear kernel has none.')
    if method == 'nft':
        _number(table, 'beta', above=True)
        _number(table, 'old_decay_step')
        _number(table, 'old_decay_max', most=1)
    if method == 'grpo' and table['clip_range'] is not None:
        _number(table, 'clip_range', above=True)
    if method == 'spin':
        full = 'adapter' not in config
        table['beta'] = table['beta'] if table['beta'] is not None else (1000.0 if full else 500.0)
        table['guard'] = table['guard'] if table['guard'] is not None else (0.99 if full else 0.9)
        _number(table, 'beta', above=True)
        _number(table, 'guard', most=1)
        _whole(table, 'refresh_every', 1)
    if method in ('spin', 'grpo') and table['cfg'] != 1:
        warn_ignored(f"[rl] cfg ignored: method = '{method}' trains on images made without guidance.")
        table['cfg'] = 1.0

    names = _choose_rewards(table)
    table['reward_tables'] = _reward_tables(table, names)
    used = []
    # Made once here, so that a value that makes no sense stops the run before the caching.
    for kind, name, settings in table['reward_tables']:
        used.append(reward_class(kind)(settings, name).name)
    if names and not any(settings['weight'] for _, _, settings in table['reward_tables']):
        raise ValueError(f'[rl] every reward ({", ".join(used)}) has weight 0: there would be nothing to learn from')
    if twice := sorted({name for name in used if used.count(name) > 1}):
        raise ValueError(f'[rl] two rewards are called {", ".join(twice)}: give each a name of its own')
    table['rewards'] = names
    for name in REWARD_NAMES:
        table.pop(name, None)
    config[KEY] = table
    _put_aside(config)


def _put_aside(config):
    """Settings of the ordinary training an [rl] run has no use for."""
    if 'gradient_accumulation_steps' in config:
        warn_ignored('gradient_accumulation_steps ignored: with [rl] it follows from prompts_per_rollout, images_per_prompt, '
                     'train_steps, updates_per_rollout and micro_batch_size_per_gpu.')
        del config['gradient_accumulation_steps']
    if 'teacher' in config:
        warn_ignored("[teacher] ignored: an [rl] run trains with the loss of its method, not on the dataset's images.")
        del config['teacher']
    if 'image_micro_batch_size_per_gpu' in config:
        warn_ignored('image_micro_batch_size_per_gpu ignored: with [rl] every micro batch has micro_batch_size_per_gpu rows.')
        del config['image_micro_batch_size_per_gpu']
    put_aside_loss_keys(config, KEY, "the noise levels are those of the images' own steps ([rl] steps and shift)",
                        'a dropped weight would look like a change the training made since the images were', 'and the whole caption')


def put_aside_loss_keys(config, name, levels, dropout=None, and_caption=''):
    """What shapes the ordinary loss and its noise levels, for a run ([rl], [turbo]) with a loss of its own. levels: what
    chooses its noise levels. dropout: why an adapter's dropout is off, None where it stays."""
    model = config.get('model', {})
    if 'stream_loss' in model:
        warn_ignored(f"[model.stream_loss] ignored: a run with [{name}] trains with the loss of its method.")
        del model['stream_loss']
    if model.get('train_pdd_head', 'sigma') != 'sigma':
        warn_ignored(f'[model] train_pdd_head ignored: with [{name}] a noise level trains the head that makes the images there.')
        del model['train_pdd_head']
    if model.get('guidance', 1.0) != 1.0:
        warn_ignored(f'[model] guidance ignored: with [{name}] the guidance the model is run with is [{name}] guidance.')
    optimizer = config.get('optimizer', {})
    if optimizer.get('gradient_release'):
        warn_ignored(f'[optimizer] gradient_release ignored: with [{name}] a step is the mean over all of its micro batches, not '
                     'one micro batch at a time.')
        optimizer['gradient_release'] = False
    adapter = config.get('adapter', {})
    if dropout and (unused := [key for key in ('dropout', 'rank_dropout') if adapter.get(key)]):
        warn_ignored(f'[adapter] {", ".join(unused)} ignored: {dropout}.')
        for key in unused:
            adapter[key] = 0.0
    # One of the two experts of Wan 2.2 trains in its own range only.
    own_range = ('min_t', 'max_t') if model.get('type') == 'wan' else ()
    if unused := [key for key in NOISE_KEYS if key in model and key not in own_range]:
        warn_ignored(f"[model] {', '.join(unused)} ignored: with [{name}] {levels}.")
    for where, table, names in (('', config, LOSS_KEYS), ('[model] ', model, MODEL_LOSS_KEYS)):
        if unused := [key for key in names if table.get(key)]:
            warn_ignored(f'{where}{", ".join(unused)} ignored: a run with [{name}] trains with the loss of its method'
                         f'{" " + and_caption if and_caption else ""}.')
    if model.get('repa_weight'):
        # Before the model loads the network it compares with.
        model['repa_weight'] = 0.0


def micro_batch_size(value):
    """One number of micro_batch_size_per_gpu: the smallest when it is a list by size, as every step holds the same."""
    if isinstance(value, dict):
        sizes = sorted(set(value.values()))
        if len(sizes) > 1:
            warn_ignored(f'[rl] uses micro batches of {sizes[0]} rows for every size, the smallest of micro_batch_size_per_gpu.')
        return sizes[0]
    return value


def rollout_settings(model, table, edits):
    """The sampler's settings for prompts with or without reference images: the model's own, then those of [rl]. The negative
    prompt of cfg is the model's dropped caption."""
    settings = model.preview_settings(edits)
    steps = settings.get('steps', DEFAULT_STEPS)
    # A distilled model has fewer steps of its own.
    settings['steps'] = table['steps'] or min(steps, DEFAULT_STEPS)
    settings['cfg'] = float(table['cfg'])
    for key in ('shift', 'guidance'):
        if table[key] is not None:
            settings[key] = table[key]
    settings['seed'] = table['seed']
    if unused := [key for key in model.preview_unused if table.get(key) is not None]:
        warn_ignored(f'[rl] {", ".join(unused)} ignored: {model.name} has no use for it.')
    for key in model.preview_unused:
        settings.pop(key, None)
    return settings


def trained_levels(table, steps):
    """How many of a rollout's steps each image is trained at. grpo's last step draws no noise, so it has none to train."""
    method, wanted = table['method'], table['train_steps']
    most = steps - 1 if method == 'grpo' else steps
    if wanted == 'all':
        return most
    if method in DIRECTION_METHODS or method == 'grpo':
        if wanted > most:
            warn_ignored(f'[rl] train_steps = {wanted} is more than the {most} steps there are to train: using {most}.')
        return min(wanted, most)
    # nft and spin add noise anew at levels of their own.
    return wanted
