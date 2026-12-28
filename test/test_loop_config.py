"""The [loop] table (utils/loop/config.py): what it accepts, and what it puts aside in the rest of the config."""
import copy

import pytest
import toml

from utils.loop import config as L
from utils.loop.plan import LoopPlan, Segment, stack_executions

ONE = {'segments': [{'blocks': [1, 2], 'times': 3}]}


def config(loop, model='flux2', **keys):
    return {'model': {'type': model, 'dtype': 'bfloat16'}, 'optimizer': {'type': 'adamw'}, 'loop': loop, **keys}


def applied(loop, model='moss_image', **keys):
    made = copy.deepcopy(config(loop, model, **keys))
    L.apply_loop_config_defaults(made)
    return made


def test_the_table_as_the_toml_library_reads_it():
    """It takes no list of numbers and lists together, so the ranges are a text."""
    text = "[loop]\nkeep = '0, 2-10,40 - 45'\nsegments = [\n  {blocks = [2, 4], times = 3},  # a note\n  {blocks = 5, times = 2, rank = 8},\n]\n"
    found = L.parse({'model': {'type': 'moss_image'}, **toml.loads(text)})
    assert found.keep == {'layers': [0, *range(2, 11), *range(40, 46)]}
    assert [(s.first, s.last, s.times, s.rank) for s in found.segments] == [(2, 4, 3, 0), (5, 5, 2, 8)]
    two = L.parse({'model': {'type': 'flux'}, **toml.loads(
        "[loop]\nkeep = {double = '0-3', single = '0, 5'}\nsegments = [{blocks = 0, times = 2, stack = 'single'}]")})
    assert two.keep == {'double': [0, 1, 2, 3], 'single': [0, 5]}


def test_the_owners_example():
    """16 of 46 blocks: 2-4 three times, 4-6 twice, 13-15 three times, each with a rank of its own."""
    found = L.parse(config({'keep': [0, [2, 10], [40, 45]], 'rank': 64, 'segments': [
        {'blocks': [2, 4], 'times': 3}, {'blocks': [4, 6], 'times': 2, 'rank': 0}, {'blocks': [13, 15], 'times': 3, 'order': 'each'}]},
        'moss_image'))
    assert found.keep == {'layers': [0, *range(2, 11), *range(40, 46)]} and len(found.keep['layers']) == 16
    assert found.segments == [Segment(2, 4, 3, 64, 'group', 'layers'), Segment(4, 6, 2, 0, 'group', 'layers'),
                              Segment(13, 15, 3, 64, 'each', 'layers')]
    assert (found.train, found.feature_weight, found.data_weight, found.pass_embedding, found.path) == ('all', 0.1, 1.0, True, None)


def test_a_model_with_two_kinds_of_blocks_names_them():
    found = L.parse(config({'keep': {'single': [[0, 3]]}, 'segments': [{'blocks': 0, 'times': 2, 'stack': 'single'}]}))
    assert found.keep == {'single': [0, 1, 2, 3]} and found.segments == [Segment(0, 0, 2, 0, 'group', 'single')]
    for loop, message in (({'segments': [{'blocks': 0, 'times': 2}]}, 'needs stack'),
                          ({'segments': [{'blocks': 0, 'times': 2, 'stack': 'x'}]}, 'stack must be one of'),
                          ({'keep': [0], 'segments': [{'blocks': 0, 'times': 2, 'stack': 'single'}]}, 'keep has to say which'),
                          ({'keep': {'x': [0]}, 'segments': [{'blocks': 0, 'times': 2, 'stack': 'single'}]}, 'keep names')):
        with pytest.raises(ValueError, match=message):
            L.parse(config(loop))


@pytest.mark.parametrize('loop, message', [
    ({}, 'needs segments'), ({'segments': []}, 'needs segments'), ({'segments': [3]}, 'must be a table'),
    ({'segments': [{'blocks': 1}]}, "missing .'times'"), ({'segments': [{'blocks': 1, 'times': 2, 'rnk': 3}]}, 'unknown keys'),
    ({'segments': [{'blocks': 1, 'times': 0}]}, 'times must be a whole number >= 1'), ({'segments': [{'blocks': True, 'times': 2}]}, 'whole number'),
    ({'segments': [{'blocks': [3, 1], 'times': 2}]}, 'ends before it begins'), ({'segments': [{'blocks': [1, 2, 3], 'times': 2}]}, 'first, last'),
    ({'segments': [{'blocks': 1, 'times': 2, 'rank': -1}]}, 'rank must be'), ({**ONE, 'rank': 1.5}, 'rank must be'),
    ({**ONE, 'order': 'zigzag'}, 'order must be'), ({'segments': [{'blocks': 1, 'times': 2, 'order': 'x'}]}, 'order must be'),
    ({**ONE, 'keep': 3}, 'must be block numbers'), ({**ONE, 'keep': '0-1; 3'}, 'must be block numbers'), ({**ONE, 'keep': ''}, 'must be block numbers'),
    ({**ONE, 'keep': '3-1'}, 'ends before it begins'), ({**ONE, 'keep': '0-2, 2'}, 'increasing'), ({**ONE, 'keep': [1, 0]}, 'increasing'), ({**ONE, 'keep': [[0, 2], 2]}, 'increasing'),
    ({**ONE, 'train': 'some'}, 'train must be'), ({**ONE, 'feature_weight': -1}, 'feature_weight'), ({**ONE, 'data_weight': 'x'}, 'data_weight'),
    ({**ONE, 'pass_embedding': 1}, 'pass_embedding'), ({'path': ''}, 'path must be'), ({**ONE, 'loops': 2}, 'unknown keys'), (3, 'must be a table')])
def test_what_makes_no_sense_is_refused(loop, message):
    with pytest.raises(ValueError, match=message):
        L.parse(config(loop, 'moss_image'))


def test_a_run_without_the_table_is_left_alone():
    made = {'model': {'type': 'moss_image'}, 'adapter': {}, 'blocks_to_swap': 3}
    before = copy.deepcopy(made)
    L.apply_loop_config_defaults(made)
    assert made == before and L.parse(made) is None and not L.makes_a_loop(made)


def test_a_run_that_makes_a_loop_is_a_distillation(capsys):
    made = applied(ONE, adapter={'type': 'lora'}, rl={}, turbo={}, blocks_to_swap=4, compile=True)
    assert made['teacher'] == {'loss_weight': 1.0, 'references': True} and L.makes_a_loop(made)
    assert not {'adapter', 'rl', 'turbo', 'blocks_to_swap'} & set(made) and made['compile'] is False
    out = capsys.readouterr().out
    for key in ('[adapter] is ignored', '[rl] is ignored', '[turbo] is ignored', 'blocks_to_swap is ignored', 'compile = true is ignored'):
        assert key in out
    # What the config says about the teacher stays.
    assert applied(ONE, teacher={'loss_weight': 0.3, 'references': False})['teacher'] == {'loss_weight': 0.3, 'references': True}
    assert 'references = false is ignored' in capsys.readouterr().out
    assert applied(ONE, 'z_image')['teacher'] == {'loss_weight': 1.0}


@pytest.fixture
def looped(tmp_path):
    """The file of a looped MOSS-Image, as far as a config is checked against it."""
    import safetensors.torch
    import torch
    plan = LoopPlan('moss_image', {'layers': 4}, {'layers': stack_executions(4, None, [(0, Segment(0, 0, 2))])})
    safetensors.torch.save_file({'a': torch.zeros(1)}, tmp_path / 'looped.safetensors', metadata={'loop': plan.to_json()})
    safetensors.torch.save_file({'a': torch.zeros(1)}, tmp_path / 'ordinary.safetensors')
    return str(tmp_path / 'looped.safetensors')


def test_a_plan_that_cannot_be_is_found_before_anything_is_loaded(looped):
    for loop, model, message in (
            ({'keep': '0-1, 14-33', 'segments': [{'blocks': 50, 'times': 13}]}, 'moss_image', 'past the last kept block'),
            ({'segments': [{'blocks': [1, 5], 'times': 2}, {'blocks': [2, 3], 'times': 2}]}, 'moss_image', 'inside the other'),
            ({'segments': [{'blocks': [1, 5], 'times': 1}]}, 'moss_image', 'no block runs more than once'),
            ({'keep': [], **ONE}, 'moss_image', 'empty'), ({'segments': [{'blocks': 1, 'times': 10 ** 9}]}, 'moss_image', 'more than any model'),
            ({'path': looped}, 'z_image', 'is a looped moss_image'), ({'path': looped.replace('looped.', 'ordinary.')}, 'moss_image', 'not a looped model')):
        with pytest.raises(ValueError, match=message):
            applied(loop, model)
    with pytest.raises(FileNotFoundError, match='does not exist'):
        applied({'path': looped + 'x'})


def test_settings_without_an_effect_are_named(looped, capsys):
    assert 'pass_embedding' not in applied({**ONE, 'pass_embedding': False}, 'wan')['loop']
    assert 'pass_embedding is ignored with model type' in capsys.readouterr().out
    assert applied({**ONE, 'pass_embedding': False}, 'z_image')['loop']['pass_embedding'] is False
    applied(ONE, 'z_image', teacher={'loss_weight': 0})
    assert 'feature_weight has no effect with [teacher] loss_weight = 0' in capsys.readouterr().out
    made = applied({'path': looped, 'data_weight': 2.0}, teacher={'loss_weight': 1.0}, turbo={'policy': 'dmd'})
    assert made['loop'] == {'path': looped} and 'data_weight: ignored with [turbo]' in capsys.readouterr().out


def test_a_stock_anima_has_no_hidden_states_to_compare(tmp_path, capsys):
    import safetensors.torch
    import torch
    plan = LoopPlan('anima_refiner', {'blocks': 4}, {'blocks': stack_executions(4, None, [(0, Segment(0, 0, 2))])})
    file = str(tmp_path / 'refiner.safetensors')
    safetensors.torch.save_file({'a': torch.zeros(1)}, file, metadata={'loop': plan.to_json()})
    for keys, teacher, left in (({}, {'transformer_path': 'a', 'llm_path': 'b'}, {'feature_weight': 0.0, 'data_weight': 1.0}),
                                ({'data_weight': 0.5}, {'transformer_path': 'a', 'llm_path': 'b'}, {'feature_weight': 0.0, 'data_weight': 1.0}),
                                ({'data_weight': 0.5}, {}, {'data_weight': 0.5})):
        made = applied({'path': file, **keys}, 'anima_refiner', teacher={'loss_weight': 0.5, **teacher})
        assert made['loop'] == {'path': file, **left} and made['teacher'] == {'loss_weight': 0.5, **teacher}
        assert ('feature_weight and data_weight are ignored' in capsys.readouterr().out) == bool(teacher)
        from utils import common
        common._warned.clear()


def test_a_run_from_a_looped_model_keeps_its_features(looped, capsys):
    made = applied({'path': looped, 'rank': 3, 'feature_weight': 1.0, 'train': 'looped'}, adapter={'type': 'lora'}, rl={}, turbo={})
    assert made['loop'] == {'path': looped} and {'adapter', 'rl', 'turbo'} <= set(made) and 'teacher' not in made and not L.makes_a_loop(made)
    out = capsys.readouterr().out
    assert 'rank: ignored with path' in out and 'feature_weight: ignored with [rl]' in out and 'train is ignored' in out
    assert applied({'path': looped, 'feature_weight': 1.0}, teacher={'loss_weight': 1.0})['loop'] == {'path': looped, 'feature_weight': 1.0}
    applied({'path': looped, 'feature_weight': 1.0})
    assert 'feature_weight: ignored without a [teacher]' in capsys.readouterr().out


def test_what_does_not_go_with_shared_weights_is_put_aside(capsys):
    made = applied(ONE, zero={'stage': 2}, activation_checkpointing='unsloth', optimizer={'type': 'adamw', 'gradient_release': True})
    assert made['activation_checkpointing'] is True and made['reentrant_activation_checkpointing'] is False
    assert made['optimizer']['gradient_release'] is False
    out = capsys.readouterr().out
    assert 'gradient_release is ignored' in out and "activation_checkpointing = 'unsloth'" in out
    assert applied(ONE, activation_checkpointing='unsloth')['activation_checkpointing'] == 'unsloth'
    single = {'segments': [{'blocks': 0, 'times': 2, 'stack': 'single'}]}
    iris = config(single, 'iris')
    iris['model']['repa_weight'] = 0.5
    L.apply_loop_config_defaults(iris)
    assert iris['model']['repa_weight'] == 0.0 and 'repa_weight is ignored' in capsys.readouterr().out
    assert applied(single, 'sdxl').get('loop') is None
    assert "[loop] is ignored with model type 'sdxl'" in capsys.readouterr().out


def test_nothing_to_train_and_float8_are_found_early(looped, tmp_path, capsys):
    for loop, model in (({**ONE, 'train': 'lora', 'pass_embedding': False}, 'moss_image'), ({**ONE, 'train': 'lora'}, 'wan')):
        with pytest.raises(ValueError, match="train = 'lora' leaves nothing to train"):
            applied(loop, model)
        applied({**loop, 'rank': 2}, model)
    applied({**ONE, 'train': 'lora'}, 'moss_image')
    with pytest.raises(ValueError, match="train = 'lora' leaves nothing to train"):     # its plan has neither
        applied({'path': looped, 'train': 'lora'})
    applied({'path': looped, 'train': 'lora'}, adapter={'type': 'lora'})
    capsys.readouterr()
    for loop, adapter, stays in ((ONE, {}, False), ({'path': looped}, {}, False), ({'path': looped}, {'adapter': {'type': 'lora'}}, True)):
        made = {**config(loop, 'moss_image'), **adapter}
        made['model']['diffusion_model_dtype'] = 'float8'
        L.apply_loop_config_defaults(made)
        assert ('diffusion_model_dtype' in made['model']) == stays == ('float8' not in capsys.readouterr().out)
        from utils import common
        common._warned.clear()
