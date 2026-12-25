"""The [zero] table: validation, what it ignores, and the DeepSpeed section it produces (utils/zero_engine.py)."""

import pytest
import torch

from utils.zero_engine import (ELEMENTWISE_OPTIMIZERS, apply_zero_config_defaults, check_shardable, communication_data_type,
                               overlaps, param_group_layout, split_groups_by_dtype, zero_optimization_config,
                               zero_stage)


def base(**extra):
    return {'pipeline_stages': 1, 'optimizer': {'type': 'adamw_optimi', 'lr': 1e-4}, 'model': {'dtype': 'bfloat16'},
            'zero': {'stage': 2}, **extra}


def test_no_table_changes_nothing():
    config = {'pipeline_stages': 4, 'optimizer': {'type': 'automagic'}}
    apply_zero_config_defaults(config)
    assert config == {'pipeline_stages': 4, 'optimizer': {'type': 'automagic'}}
    assert zero_stage(config) is None


@pytest.mark.parametrize('stage', [2, 3])
def test_defaults_are_filled_in(stage):
    config = base(zero={'stage': stage})
    apply_zero_config_defaults(config)
    assert zero_stage(config) == stage
    assert overlaps(config['zero']) is (stage == 3) and config['zero']['reduce_bucket_size_mb'] == 200


@pytest.mark.parametrize('table, message', [
    ({}, 'stage must be 2'),
    ({'stage': 1}, 'stage must be 2'),
    ({'stage': 2, 'overlap': True}, r'unknown option\(s\) \[.overlap.\]'),
    ({'stage': 2, 'overlap_comm': 'yes'}, 'overlap_comm must be true or false'),
    ({'stage': 2, 'reduce_bucket_size_mb': 0}, 'reduce_bucket_size_mb must be a positive number'),
    ({'stage': 3, 'param_persistence_threshold': -1}, 'param_persistence_threshold must be a whole number'),
    ({'stage': 3, 'max_live_parameters_mb': 0}, 'max_live_parameters_mb must be a positive number'),
    ({'stage': 3, 'max_reuse_distance_mb': 'big'}, 'max_reuse_distance_mb must be a positive number'),
])
def test_a_bad_table_is_refused(table, message):
    with pytest.raises(ValueError, match=message):
        apply_zero_config_defaults(base(zero=table))


def test_pipeline_stages_above_one_is_ignored_with_a_warning(capfd):
    config = base(pipeline_stages=2)
    apply_zero_config_defaults(config)
    assert config['pipeline_stages'] == 1
    assert 'pipeline_stages = 2 is ignored' in capfd.readouterr().out


@pytest.mark.parametrize('name', ELEMENTWISE_OPTIMIZERS)
def test_the_elementwise_optimizers_are_accepted(name):
    apply_zero_config_defaults(base(optimizer={'type': name.upper(), 'lr': 1e-4}))


@pytest.mark.parametrize('name', ['genericoptim', 'automagic', 'stableadamw', 'prodigy', 'adafactor'])
def test_an_optimizer_that_needs_whole_parameters_is_refused(name):
    with pytest.raises(ValueError, match='needs whole parameters'):
        apply_zero_config_defaults(base(optimizer={'type': name, 'lr': 1e-4}))


def test_gradient_release_is_ignored_with_a_warning_and_loss_scale_is_refused(capfd):
    config = base(optimizer={'type': 'adamw', 'gradient_release': True})
    apply_zero_config_defaults(config)
    assert config['optimizer']['gradient_release'] is False
    assert 'gradient_release is ignored' in capfd.readouterr().out
    with pytest.raises(ValueError, match='loss scale'):
        apply_zero_config_defaults(base(loss_scale='dynamic'))


def test_what_edits_the_weights_is_ignored_with_a_warning(capfd):
    config = base(blocks_to_swap=4, skip_nonfinite_steps=True, log_update_norm=True, weight_decay_target='launch',
                  weight_decay_to_one='norm', outlier_decay={'rate': 0.1}, adapter={'oplora': True, 'dtype': 'float32'})
    apply_zero_config_defaults(config)
    out = capfd.readouterr().out
    for name in ('blocks_to_swap', 'skip_nonfinite_steps', 'outlier_decay', 'weight_decay_target', 'oplora', 'log_update_norm'):
        assert f'{name}' in out, name
    assert config['blocks_to_swap'] == 0 and config['skip_nonfinite_steps'] is False and 'outlier_decay' not in config
    assert config['weight_decay_target'] == 'zero' and config['weight_decay_to_one'] == ''
    assert config['adapter']['oplora'] is False and config['log_update_norm'] is False


def test_fp8_stays_on_except_what_stage_3_cannot_do(capfd):
    stage2 = base(fp8_training={'weights': 'direct', 'cache_frozen_weights': True})
    apply_zero_config_defaults(stage2)
    assert stage2['fp8_training'] == {'weights': 'direct', 'cache_frozen_weights': True}
    stage3 = base(zero={'stage': 3}, fp8_training={'weights': 'direct', 'cache_frozen_weights': True})
    apply_zero_config_defaults(stage3)
    assert stage3['fp8_training'] == {'weights': 'dequantize', 'cache_frozen_weights': False}
    assert '"direct"' in capfd.readouterr().out


@pytest.mark.parametrize('stage', [2, 3])
@pytest.mark.parametrize('value', [True, False])
def test_an_explicit_overlap_is_kept(stage, value):
    config = base(zero={'stage': stage, 'overlap_comm': value})
    apply_zero_config_defaults(config)
    assert overlaps(config['zero']) is value
    # DeepSpeed would say that it switches it off in stage 2: create_engine sets it there.
    assert zero_optimization_config(config['zero'])['overlap_comm'] is (value and stage == 3)


def test_the_deepspeed_section():
    config = base(zero={'stage': 3, 'reduce_bucket_size_mb': 100, 'prefetch_bucket_size_mb': 50})
    apply_zero_config_defaults(config)
    # DeepSpeed counts elements: 100 MB of float32 is a quarter of that many, of bfloat16 half.
    section = zero_optimization_config(config['zero'], element_bytes=4)
    assert section['stage'] == 3 and section['reduce_bucket_size'] == 100 * 1024 * 1024 // 4
    assert section['stage3_prefetch_bucket_size'] == 50 * 1024 * 1024 // 4
    assert zero_optimization_config(config['zero'], element_bytes=2)['reduce_bucket_size'] == 100 * 1024 * 1024 // 2
    assert section['stage3_param_persistence_threshold'] == 10000
    assert 'stage3_max_live_parameters' not in section and 'stage3_max_reuse_distance' not in section
    config = base(zero={'stage': 3, 'max_live_parameters_mb': 64, 'max_reuse_distance_mb': 32})
    apply_zero_config_defaults(config)
    section = zero_optimization_config(config['zero'], element_bytes=2)
    assert section['stage3_max_live_parameters'] == 64 * 1024 * 1024 // 2
    assert section['stage3_max_reuse_distance'] == 32 * 1024 * 1024 // 2
    config = base(zero={'stage': 2, 'max_live_parameters_mb': 64})
    apply_zero_config_defaults(config)
    assert 'stage3_max_live_parameters' not in zero_optimization_config(config['zero'])
    config = base()
    apply_zero_config_defaults(config)
    assert 'stage3_prefetch_bucket_size' not in zero_optimization_config(config['zero'])


@pytest.mark.parametrize('dtype, expected', [(torch.bfloat16, 'bf16'), (torch.float16, 'fp16'), (torch.float32, 'fp32')])
def test_gradients_are_reduced_in_the_trained_weights_dtype(dtype, expected):
    params = [torch.nn.Parameter(torch.zeros(2, dtype=dtype)) for _ in range(2)]
    assert communication_data_type(params) == expected


def test_gradients_of_mixed_dtype_weights_are_reduced_in_float32():
    params = [torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16)), torch.nn.Parameter(torch.zeros(2))]
    assert communication_data_type(params) == 'fp32'


def test_param_groups_are_split_by_dtype_and_keep_their_settings():
    bf16 = [torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16)) for _ in range(2)]
    fp32 = [torch.nn.Parameter(torch.zeros(2))]
    groups = split_groups_by_dtype([{'params': bf16 + fp32, 'lr': 0.5, 'weight_decay': 0.1},
                                    {'params': bf16[:1], 'lr': 1.0}])
    assert [len(g['params']) for g in groups] == [2, 1, 1]
    assert [g['lr'] for g in groups] == [0.5, 0.5, 1.0]
    assert groups[0]['weight_decay'] == 0.1 and groups[1]['weight_decay'] == 0.1
    assert all(len({p.dtype for p in g['params']}) == 1 for g in groups)


def test_param_group_layout_lists_names_per_group():
    module = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2))
    optimizer = torch.optim.SGD([{'params': [module[1].weight]}, {'params': [module[0].weight, module[0].bias]}], lr=0.1)
    assert param_group_layout(module, optimizer) == [['1.weight'], ['0.weight', '0.bias']]


def test_stage_3_refuses_trained_parameters_of_different_dtypes_and_stage_2_does_not():
    module = torch.nn.Linear(2, 2)
    mixed = [torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16)), torch.nn.Parameter(torch.zeros(2))]
    check_shardable(module, 2, mixed)
    check_shardable(module, 3, mixed[:1])
    with pytest.raises(ValueError, match='share one dtype'):
        check_shardable(module, 3, mixed)


def test_stage_3_refuses_float8_weights_and_stage_2_does_not():
    module = torch.nn.Linear(2, 2)
    module.weight.data = module.weight.data.to(torch.float8_e4m3fn)
    check_shardable(module, 2)
    with pytest.raises(ValueError, match='weight is torch.float8_e4m3fn'):
        check_shardable(module, 3)


def test_parameters_a_teacher_layer_shares_with_the_student_are_found():
    import torch
    from utils.model_teacher import shared_with_student

    encoder = torch.nn.Linear(2, 2)
    student = torch.nn.Sequential(encoder, torch.nn.Linear(2, 2))
    teacher_layers = [encoder, torch.nn.Linear(2, 2), lambda x: x]
    assert shared_with_student(student, teacher_layers) == ['0.weight', '0.bias']
    assert shared_with_student(student, [torch.nn.Linear(2, 2)]) == []
    assert shared_with_student(student, None) == []


def test_train_py_and_the_saver_record_and_check_the_param_groups():
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    assert 'PARAM_GROUPS_FILE' in (root / 'utils' / 'saver.py').read_text()
    train = (root / 'train.py').read_text()
    assert train.index('check_zero_param_groups(') < train.index('model_engine.load_checkpoint(')
    assert 'zero_engine.split_groups_by_dtype(' in train
    assert 'model_engine.param_group_layout = zero_layout' in train


def test_a_bucket_is_an_even_number_of_at_least_two_elements():
    from utils.zero_engine import bucket_elements
    assert bucket_elements(0.0, 4) == 2
    assert bucket_elements(1, 4) == 1024 * 1024 // 4
    assert bucket_elements(1 / 1024 / 1024 * 7, 1) == 6


@pytest.mark.parametrize('name', ELEMENTWISE_OPTIMIZERS)
def test_every_optimizer_ZeRO_accepts_resolves_to_a_class(name):
    from utils.optimizer_factory import resolve_optimizer_class
    if name == 'lion':
        pytest.importorskip('pytorch_optimizer')
    if name.startswith('adamw8bit'):
        pytest.importorskip('bitsandbytes')
    if name == 'adamw_optimi':
        pytest.importorskip('optimi')
    klass, _, _ = resolve_optimizer_class({'type': name, 'lr': 1e-4})
    assert callable(klass)


def test_options_that_look_at_a_whole_tensor_are_turned_off_with_a_warning(capfd):
    config = base(optimizer={'type': 'adamw8bit', 'lr': 1e-4, 'percentile_clipping': 5, 'max_unorm': 1.0, 'use_gc': True})
    apply_zero_config_defaults(config)
    assert config['optimizer'] == {'type': 'adamw8bit', 'lr': 1e-4, 'percentile_clipping': 100, 'max_unorm': 0.0,
                                   'use_gc': False}
    out = capfd.readouterr().out
    assert 'percentile_clipping is ignored' in out and 'max_unorm is ignored' in out and 'use_gc is ignored' in out
    config = base(optimizer={'type': 'adamw8bitkahan', 'lr': 1e-4, 'stabilize': True})
    apply_zero_config_defaults(config)
    assert config['optimizer']['stabilize'] is False and 'stabilize is ignored' in capfd.readouterr().out
    config = base(optimizer={'type': 'adamw8bit', 'lr': 1e-4, 'percentile_clipping': 100})
    apply_zero_config_defaults(config)
    assert 'percentile_clipping' not in capfd.readouterr().out


def test_a_gpu_average_is_moved_to_the_cpu_with_stage_3_only(capfd):
    config = base(zero={'stage': 3}, ema_decay=0.99, ema_device='gpu')
    apply_zero_config_defaults(config)
    assert config['ema_device'] == 'cpu'
    assert 'ema_device = "gpu" is ignored' in capfd.readouterr().out
    config = base(zero={'stage': 2}, ema_decay=0.99, ema_device='gpu')
    apply_zero_config_defaults(config)
    assert config['ema_device'] == 'gpu'
