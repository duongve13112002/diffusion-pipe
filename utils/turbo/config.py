"""The [turbo] table (docs/turbo.md): its keys, their defaults and what it makes of the rest of the config."""

import math

from utils.adapter_merge import parse_merge_adapters
from utils.common import warn_ignored
from utils.rl.config import put_aside_loss_keys

KEY = 'turbo'
METHODS = ('dmd', 'pfm', 'piflow')
SAMPLERS = ('euler', 'lcm')

DEFAULTS = {
    'method': 'dmd',
    'steps': 4,
    # The noise levels of the steps as shares of noise, from 1 down and without the final 0. In the place of steps and shift.
    'sigmas': None,
    'shift': None,
    'sampler': None,
    # The value of an embedded guidance the few-step model is made for.
    'guidance': None,
    'seed': 0,
}
# Keys of one method only, or of some.
METHOD_DEFAULTS = {
    'dmd': {'cfg': None, 'fake_updates': 5, 'fake_warmup': 100, 'fake_lr_ratio': 1.0, 'schedule': 'hybrid', 'normalize': 'joint',
            'noise_shift': None, 'teacher_on': None},
    'pfm': {'noise_shift': None, 'cfg_baking': None, 'edit_cfg_baking': 1.0, 'caption_dropout': 0.1, 'lpips_weight': 1.0,
            'dino_weight': 1.0, 'latent_mse_weight': 0.0, 'sigma_weight': 'none', 'lpips_model': 'timm/vgg16.tv_in1k',
            'dino_model': 'facebook/dinov2-base', 'lpips_size': 224, 'lpips_crop': 224, 'dino_size': 518,
            'resize_antialias': True, 'clamp_gradient': True, 'decode_crop': 0, 'decode_crops': 1, 'decode_frames': 2,
            'decode_checkpoint': True},
    'piflow': {'cfg': None, 'policy': 'stock', 'states': None, 'repulsion': 0.0, 'teacher_on': None, 'components': 8,
               'policy_dropout': 0.1, 'policy_substeps': 128, 'final_step_scale': 0.5,
               'policy_temperature': None},
}
# Keys only policy = 'gmflow' reads.
GMFLOW_KEYS = ('components', 'policy_dropout', 'policy_substeps', 'final_step_scale', 'policy_temperature')
# The settings of a trained student: another value of one of them in a resumed run asks the model for something else.
RECIPE_KEYS = ('method', 'steps', 'sigmas', 'shift', 'sampler', 'guidance', 'policy', 'components', 'final_step_scale')
# The least number of images an optimizer step should average over, by method.
FEW_IMAGES = {'dmd': 8, 'pfm': 8, 'piflow': 8}


def is_on(config):
    """Whether this training loop distils a few-step model. The [turbo] table of an Iris config without a method is that of
    the Iris Turbo trainers (utils/iris_turbo.py)."""
    return KEY in config and not is_iris_turbo(config)


def is_iris_turbo(config):
    table = config.get(KEY)
    return (table is not None and config.get('model', {}).get('type') == 'iris'
            and not (isinstance(table, dict) and 'method' in table))


def needs_teacher(table):
    return table['method'] != 'pfm'


def teacher_is_the_start(config):
    """Whether the teacher is a second model with the weights the run starts from."""
    return has_frozen_teacher(config) and not (config[KEY]['teacher_path'] or config[KEY]['teacher_adapters'])


def has_frozen_teacher(config):
    """Whether the teacher is a second set of layers. Where it is the launch weights of an adapter, or of a full fine-tune with
    teacher_on = 'cpu', they take the place of the trained ones instead."""
    if not is_on(config) or not needs_teacher(config[KEY]):
        return False
    table = config[KEY]
    return bool(table['teacher_path'] or table['teacher_adapters'] or ('adapter' not in config and table['teacher_on'] == 'gpu'))


def _whole(table, key, least):
    value = table[key]
    if type(value) is not int or value < least:
        raise ValueError(f'[turbo] {key} must be a whole number of at least {least}, got {value!r}')


def _number(table, key, least=0.0, above=False, most=math.inf):
    value = table[key]
    good = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    if not good or value < least or (above and value == least) or value > most:
        limits = f'{"above" if above else "of at least"} {least:g}' + ('' if most == math.inf else f' and at most {most:g}')
        raise ValueError(f'[turbo] {key} must be a number {limits}, got {value!r}')


def _choice(table, key, allowed):
    if table[key] not in allowed:
        raise ValueError(f'[turbo] {key} must be one of {", ".join(map(repr, allowed))}, got {table[key]!r}')


def _truth(table, key):
    if not isinstance(table[key], bool):
        raise ValueError(f'[turbo] {key} must be true or false, got {table[key]!r}')


def _optional(check, table, key, **limits):
    if table[key] is not None:
        check(table, key, **limits)


def _check_sigmas(table, given):
    sigmas = table['sigmas']
    if sigmas is None:
        return
    if not isinstance(sigmas, list) or not all(isinstance(s, (int, float)) and not isinstance(s, bool) for s in sigmas):
        raise ValueError(f'[turbo] sigmas must be a list of numbers, got {sigmas!r}')
    if sigmas and sigmas[-1] == 0:
        warn_ignored('[turbo] the 0 at the end of sigmas ignored: a sample always ends there, and it is no step.')
        sigmas = sigmas[:-1]
    if not sigmas or not all(0 < s <= 1 for s in sigmas) or any(b >= a for a, b in zip(sigmas, sigmas[1:])):
        raise ValueError(f'[turbo] sigmas must fall from step to step, from at most 1 to above 0, got {table["sigmas"]!r}')
    if unused := [key for key in ('steps', 'shift') if key in given]:
        warn_ignored(f'[turbo] {", ".join(unused)} ignored: sigmas names the {len(sigmas)} noise levels.')
    table['sigmas'], table['steps'], table['shift'] = [float(s) for s in sigmas], len(sigmas), None


def _check_dmd(table):
    _optional(_number, table, 'cfg')
    _whole(table, 'fake_updates', 1)
    _whole(table, 'fake_warmup', 0)
    _number(table, 'fake_lr_ratio', above=True)
    _choice(table, 'schedule', ('hybrid', 'shared'))
    _choice(table, 'normalize', ('joint', 'separate'))
    _optional(_number, table, 'noise_shift', above=True)


def _check_pfm(table, given):
    _optional(_number, table, 'noise_shift', above=True)
    _optional(_number, table, 'cfg_baking', least=1.0)
    _number(table, 'edit_cfg_baking', least=1.0)
    for key in ('caption_dropout', 'lpips_weight', 'dino_weight', 'latent_mse_weight'):
        _number(table, key, most=1.0 if key == 'caption_dropout' else math.inf)
    if not table['lpips_weight'] and not table['dino_weight']:
        raise ValueError('[turbo] lpips_weight and dino_weight are both 0: the loss of pfm is what they compare')
    _choice(table, 'sigma_weight', ('none', 'inverse'))
    for key, least in (('lpips_size', 32), ('lpips_crop', 0), ('dino_size', 28), ('decode_crop', 0), ('decode_crops', 1),
                       ('decode_frames', 1)):
        _whole(table, key, least)
    if 0 < table['lpips_crop'] < 32:
        raise ValueError(f'[turbo] lpips_crop must be 0 (off) or at least 32, got {table["lpips_crop"]}')
    for key in ('lpips_model', 'dino_model'):
        if not isinstance(table[key], str) or not table[key].strip():
            raise ValueError(f'[turbo] {key} must be a path or the name of a model, got {table[key]!r}')
    for key in ('resize_antialias', 'clamp_gradient', 'decode_checkpoint'):
        _truth(table, key)
    if 'decode_crops' in given and not table['decode_crop']:
        warn_ignored('[turbo] decode_crops ignored: decode_crop = 0 decodes the whole picture.')
        table['decode_crops'] = 1
    for name, keys in (('lpips_weight', ('lpips_size', 'lpips_crop', 'lpips_model')), ('dino_weight', ('dino_size', 'dino_model'))):
        if not table[name] and (unused := [key for key in keys if key in given]):
            warn_ignored(f'[turbo] {", ".join(unused)} ignored: {name} = 0 leaves that network out.')


def _check_piflow(table, given):
    _optional(_number, table, 'cfg')
    _choice(table, 'policy', ('stock', 'gmflow'))
    _optional(_whole, table, 'states', least=1)
    _number(table, 'repulsion')
    if table['repulsion'] >= 1:
        raise ValueError(f'[turbo] repulsion must be below 1, got {table["repulsion"]}')
    if table['policy'] == 'stock':
        if unused := [key for key in GMFLOW_KEYS if key in given]:
            warn_ignored(f"[turbo] {', '.join(unused)} ignored: policy = 'stock' keeps the model's own output layer.")
            table.update({key: METHOD_DEFAULTS['piflow'][key] for key in unused})
        return
    _whole(table, 'components', 2)
    _whole(table, 'policy_substeps', 1)
    _number(table, 'policy_dropout', most=0.99)
    _number(table, 'final_step_scale', above=True, most=1.0)
    _optional(_number, table, 'policy_temperature', most=1.0)
    if table['sigmas'] and 'final_step_scale' in given:
        warn_ignored('[turbo] final_step_scale ignored: sigmas names the noise levels.')
        table['final_step_scale'] = METHOD_DEFAULTS['piflow']['final_step_scale']


def _take_teacher(config, table):
    """[teacher] says which model is learned from: its path and merge_adapters. As a loss term beside the ordinary loss, which
    is what the rest of the table is for, it does not exist here."""
    given = config.pop('teacher', None)
    table['teacher_path'], table['teacher_adapters'] = None, ()
    if given is None:
        return
    if not isinstance(given, dict):
        raise ValueError(f'[teacher] must be a table, got {given!r}')
    if not needs_teacher(table):
        warn_ignored("[teacher] ignored: method = 'pfm' learns from the images of the dataset.")
        return
    if unused := sorted(set(given) - {'path', 'merge_adapters'}):
        warn_ignored(f'[teacher] {", ".join(unused)} ignored: with [turbo] it says which model is distilled (path, '
                     'merge_adapters) and nothing else.')
    path = given.get('path')
    if path is not None and (not isinstance(path, str) or not path.strip()):
        raise ValueError(f'[teacher] path must be a non-empty string, got {path!r}')
    adapters = parse_merge_adapters(given.get('merge_adapters'), '[teacher] merge_adapters', must_exist=True)
    table['teacher_path'], table['teacher_adapters'] = path, tuple(adapters or ())


def apply_turbo_config_defaults(config):
    """Check [turbo], fill in its defaults and put aside what the run cannot use. Afterwards config['turbo'] has every key of
    its method."""
    if not is_on(config):
        return
    given = config[KEY]
    if not isinstance(given, dict):
        raise ValueError(f'{KEY} must be a table: write [turbo], got {given!r}')
    method = given.get('method', DEFAULTS['method'])
    if method not in METHODS:
        raise ValueError(f'[turbo] method must be one of {", ".join(METHODS)}, got {method!r}')
    own = METHOD_DEFAULTS[method]
    others = {key for keys in METHOD_DEFAULTS.values() for key in keys} - set(own)
    if foreign := sorted(set(given) & others):
        warn_ignored(f"[turbo] {', '.join(foreign)} ignored: method = '{method}' has no use for it.")
    if unknown := sorted(set(given) - {*DEFAULTS, *own, *others}):
        warn_ignored(f'[turbo] has unknown keys, which are ignored: {", ".join(unknown)}')
    given = {key: value for key, value in given.items() if key in {*DEFAULTS, *own}}
    table = {**DEFAULTS, **own, **given}
    _whole(table, 'steps', 1)
    _whole(table, 'seed', 0)
    _optional(_number, table, 'shift', above=True)
    _optional(_number, table, 'guidance')
    _check_sigmas(table, given)
    gmflow = table.get('policy') == 'gmflow'
    if gmflow and 'sampler' in given:
        warn_ignored("[turbo] sampler ignored: the output of policy = 'gmflow' is integrated by a sampler of its own.")
        table['sampler'] = None
    if table['sampler'] is None:
        # The consistency sampler is the only one the paper of pfm draws with.
        table['sampler'] = 'lcm' if method == 'pfm' else 'euler'
    _choice(table, 'sampler', SAMPLERS)
    if method == 'piflow' and table['sampler'] != 'euler':
        warn_ignored("[turbo] sampler ignored: method = 'piflow' learns the way from one noise level to the next, which the "
                     "'euler' sampler takes.")
        table['sampler'] = 'euler'
    if method == 'dmd':
        _check_dmd(table)
    elif method == 'pfm':
        _check_pfm(table, given)
    else:
        _check_piflow(table, given)
    if 'teacher_on' in table:
        table['teacher_on'] = table['teacher_on'] or 'gpu'
        _choice(table, 'teacher_on', ('gpu', 'cpu'))
    _take_teacher(config, table)
    if table.get('teacher_on') == 'cpu' and (table['teacher_path'] or table['teacher_adapters']):
        warn_ignored("[turbo] teacher_on = 'cpu' ignored: it puts the weights the run starts from in the place of the trained "
                     'ones for the forwards of the teacher, and [teacher] names another model.')
        table['teacher_on'] = 'gpu'
    elif 'adapter' in config and 'teacher_on' in given:
        warn_ignored('[turbo] teacher_on ignored: beside an adapter the frozen weights of the model are the teacher already, and '
                     'there is no second copy of them to put anywhere.')
        table['teacher_on'] = 'gpu'
    optimizer = config.get('optimizer') or {}
    if 'fake_lr_ratio' in given and (str(optimizer.get('type', '')).lower() == 'automagic' or optimizer.get('automagic')):
        warn_ignored('[turbo] fake_lr_ratio ignored: the optimizer (automagic) finds the learning rates of the auxiliary network '
                     'itself.')
    if table['steps'] == 1 and method != 'dmd':
        warn_ignored(f"[turbo] steps = 1 with method = '{method}': one step gives blurred pictures, and the papers advise 4 to "
                     '8 (2 at the least). It is trained as asked.')
    config[KEY] = table
    if 'zero' not in config:
        # The auxiliary network and the teacher run on what the few-step model makes: one NaN would reach all of them. With
        # [zero] DeepSpeed leaves such steps out by itself.
        config.setdefault('skip_nonfinite_steps', True)
    _put_aside(config, table)
    if config.get('blocks_to_swap') and 'adapter' not in config:
        advice = '' if not needs_teacher(table) or table['teacher_path'] or table['teacher_adapters'] else \
            " [turbo] teacher_on = 'cpu' saves the memory of the teacher."
        warn_ignored('blocks_to_swap ignored: blocks can only be swapped beside an [adapter], which this full fine-tune does not '
                     f'have.{advice}')
        config['blocks_to_swap'] = 0
    elif config.get('blocks_to_swap') and has_frozen_teacher(config):
        warn_ignored('blocks_to_swap ignored: [teacher] names another model, which has to stay on the GPU beside the trained one. '
                     'Without [teacher] the weights the run starts from are the teacher, and the blocks can be swapped.')
        config['blocks_to_swap'] = 0


def _put_aside(config, table):
    """Settings of the ordinary training a [turbo] run has no use for."""
    if 'rl' in config:
        warn_ignored('[rl] ignored: [turbo] and [rl] are two trainings. Train with [rl] first and distil what comes out; a short '
                     '[rl] run of the few-step model afterwards is possible too.')
        del config['rl']
    dropout = None if table['method'] == 'pfm' else \
        'the images are made without it, and a dropped weight would look like a change of the model'
    levels = 'the noise levels are drawn for the few steps it learns ([turbo] noise_shift)' if table['method'] != 'piflow' else \
        'the noise levels are those of the few steps it learns ([turbo] steps and shift)'
    put_aside_loss_keys(config, KEY, levels, dropout)
    if config.get('reward') is not None:
        warn_ignored('[reward] ignored: a [turbo] run has a loss of its own.')


def cfg_scale(table, model, edits):
    """The guidance scale of the teacher: the model's usual one."""
    return float(table['cfg'] if table['cfg'] is not None else model.preview_settings(edits)['cfg'])


def uses_mixture(model, table):
    """Whether the few-step model gets the output layer of policy = 'gmflow'."""
    if table.get('policy') != 'gmflow':
        return False
    if model.turbo_head is None:
        warn_ignored(f"[turbo] policy = 'gmflow' ignored: the output layer of {model.name} cannot be replaced by a mixture. The "
                     "run uses policy = 'stock'.")
        return False
    return True


def turbo_settings(model, table, edits):
    """The sampler's settings of the few-step model, for prompts with or without reference images. No cfg, so no negative
    prompt either."""
    settings = {**model.preview_settings(edits), 'steps': table['steps'], 'cfg': 1.0, 'negative_prompt': '',
                'sampler': table['sampler'], 'sigmas': table['sigmas'], 'seed': table['seed'], 'turbo': True}
    if uses_mixture(model, table):
        settings |= {'mixture': True, **{key: table[key] for key in ('components', 'policy_substeps', 'final_step_scale', 'policy_temperature')}}
    if table['guidance'] is not None:
        settings['guidance'] = table['guidance']
    if unused := [key for key in model.preview_unused if table.get(key) is not None and key != 'steps']:
        warn_ignored(f'[turbo] {", ".join(unused)} ignored: {model.name} has no use for it.')
    for key in model.preview_unused:
        if key != 'steps':
            settings.pop(key, None)
    if 'shift' in settings:
        # None: the model's turbo_shift() finds it, which may depend on the size.
        settings['shift'] = table['shift']
    return settings


def preview_settings(model, table, edits, named):
    """The settings of a [preview] sample in a [turbo] run: the few-step model as it will be used. named: what [preview] sets."""
    fixed = ['cfg', 'shift', 'guidance', 'negative_prompt']
    if table['method'] != 'pfm':
        # A model of pfm learns every noise level, the others those of their steps.
        fixed.append('steps')
    settings = turbo_settings(model, table, edits)
    if clashing := [key for key in fixed if key in named and named[key] != settings.get(key)]:
        warn_ignored(f'[preview] {", ".join(clashing)} ignored: the previews of a [turbo] run are made with the settings the '
                     'few-step model is trained for.')
    kept = {key: value for key, value in named.items() if key not in fixed}
    if kept.get('steps', settings['steps']) != settings['steps']:
        settings['sigmas'] = None
    return {**settings, **kept}
