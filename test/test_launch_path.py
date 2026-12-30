"""Parts of train.py's launch that no other test runs, because train.py is a script."""
import copy
import importlib.util
import inspect
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope='module')
def train():
    spec = importlib.util.spec_from_file_location('train_script', ROOT / 'train.py')
    module = importlib.util.module_from_spec(spec)
    with pytest.MonkeyPatch.context() as patch:
        # train.py parses its arguments when it is imported
        patch.setattr(sys, 'argv', ['train.py', '--config', 'x.toml'])
        spec.loader.exec_module(module)
    return module


def example_configs():
    import toml
    for path in sorted((ROOT / 'examples').rglob('*.toml')):
        config = toml.load(path)
        if 'model' in config and 'type' in config['model']:
            yield pytest.param(config, id=str(path.relative_to(ROOT / 'examples')))


def test_the_local_save_folder_is_checked_at_the_start(train):
    config = {'local_save_folder': 'scratch', 'pipeline_stages': 2, 'save_every_n_epochs': 1, 'optimizer': {'type': 'adamw'},
              'model': {'type': 'flux', 'dtype': 'bfloat16'}}
    with pytest.raises(ValueError, match='local_save_folder must be the full path'):
        train.set_config_defaults(config)


@pytest.mark.parametrize('config', example_configs())
def test_set_config_defaults_runs_before_the_process_group_exists(train, config):
    # set_config_defaults runs before deepspeed.init_distributed(): it must not ask for the rank. A [teacher]
    # table made it print its warnings through is_main_process(), which raised on every model.
    config = copy.deepcopy(config)
    config.setdefault('save_every_n_epochs', 1)
    config['teacher'] = {'loss_weight': 1.0}
    try:
        train.set_config_defaults(config)
    except (ValueError, NotImplementedError, KeyError, FileNotFoundError):
        pass  # a refusal of this config (a model that cannot use [teacher], a path); not the failure tested here
    else:
        # [rl] puts a [teacher] table aside and [turbo] takes it for itself.
        assert train.model_teacher.parse_model_teacher_config(config) is not None or 'rl' in config or 'turbo' in config or (
            config['model']['type'] in ('moss_image', 'anima_refiner'))


def test_a_number_of_examples_smaller_than_a_step_means_every_step(train, capsys):
    assert train.steps_of_examples('save_every_n_examples', 100, 32) == 3 and 'WARNING' not in capsys.readouterr().out
    assert train.steps_of_examples('save_every_n_examples', 100, 512) == 1
    assert 'save_every_n_examples = 100 is less than the 512 examples' in capsys.readouterr().out


@pytest.mark.parametrize('model, ignored', [('moss_image', False), ('ideogram46', True), ('flux', True)])
def test_max_reference_tokens_is_named_for_a_model_that_does_not_have_it(train, capsys, model, ignored):
    config = {'model': {'type': model, 'dtype': 'bfloat16', 'max_reference_tokens': 100}, 'save_every_n_epochs': 1}
    train.set_config_defaults(config)
    assert ('max_reference_tokens is ignored' in capsys.readouterr().out) == ignored


def test_the_teacher_warnings_are_printed_after_init_distributed(train):
    source = inspect.getsource(train).split("if __name__ == '__main__':", 1)[1]
    assert source.index('deepspeed.init_distributed(') < source.index('teacher_warnings:')


def test_regenerate_cache_can_come_from_the_config(train):
    assert train.parser.parse_args(['--config', 'x.toml']).regenerate_cache is None
    assert train.parser.parse_args(['--config', 'x.toml', '--regenerate_cache']).regenerate_cache is True


def test_dump_dataset_hands_post_init_the_batch_size_dicts(train):
    source = inspect.getsource(train)
    assert 'train_data.post_init(0, 1, micro_batch_size_per_gpu, 1, image_micro_batch_size_per_gpu)' in source


def test_flux2_control_latents_use_the_latent_format():
    source = (ROOT / 'models' / 'flux2.py').read_text()
    assert 'model_patcher' not in source
    assert 'self.latent_format.process_in(control_latents)' in source


def test_a_finished_runs_checkpoint_has_nothing_left_to_train(train):
    config = {'epochs': 3}
    assert not train.training_is_complete(1, 1, config)
    assert not train.training_is_complete(3, 500, config)
    # the loader moves to epoch 4 when the last epoch ends, and the final checkpoint keeps that
    assert train.training_is_complete(4, 500, config)
    # raising epochs continues the run
    assert not train.training_is_complete(4, 500, {'epochs': 5})
    # the final checkpoint of a max_steps run holds step = max_steps, and a resume starts at the next
    assert not train.training_is_complete(1, 100, {'epochs': 3, 'max_steps': 100})
    assert train.training_is_complete(1, 101, {'epochs': 3, 'max_steps': 100})
    assert not train.training_is_complete(1, 101, {'epochs': 3, 'max_steps': 200})


def test_what_arrives_during_an_eval_is_asked_for_again_after_it(train):
    source = inspect.getsource(train)
    loop = source[source.index('eval_due = '):]
    assert loop.index('evaluate(') < loop.index('saver.ask_again()') < loop.index('if finished_epoch:')


def test_the_loaders_get_the_device_and_the_teachers_batches_are_handed_over(train):
    source = inspect.getsource(train)
    calls = [call.partition('PipelineDataLoader(')[2] for call in source.split('dataset_util.')[1:] if call.startswith('PipelineDataLoader(')]
    assert len(calls) == 2 and all('device=inputs_device' in call[:500] for call in calls)
    assert 'pin_memory=batch_device.pins_memory(config, inputs_device, ' in calls[0][:500]
    attached = source.index('teacher_pipeline.attach(items)')
    assert 'iterator = hand_over(items)' in source[attached:attached + 200]


def test_the_pipeline_keeps_used_weights_only_where_they_are_stepped_in_between(train):
    source = inspect.getsource(train)
    [call] = [part[:600] for part in source.split('pipeline_model = ManualPipelineModule(')[1:]]
    assert 'keep_used_weights=steps_between_micro_batches(config),' in call
    release = {'pipeline_stages': 2, 'gradient_accumulation_steps': 2, 'optimizer': {'gradient_release': True}}
    assert train.steps_between_micro_batches(release) is True
    for other in ({'pipeline_stages': 1}, {'gradient_accumulation_steps': 1}, {'optimizer': {}}):
        assert train.steps_between_micro_batches({**release, **other}) is False


def test_the_loop_does_not_start_on_a_finished_checkpoint(train):
    source = inspect.getsource(train).split("if __name__ == '__main__':", 1)[1]
    assert 'already_complete = training_is_complete(epoch, step, config)' in source
    assert 'while not already_complete:' in source
    assert 'saved = checkpointed = already_complete' in source


def test_a_config_without_an_optimizer_table_is_refused_by_name(train):
    source = inspect.getsource(train)
    assert source.index("if 'optimizer' not in config and not (args.cache_only") < source.index("config.get('optimizer', {}).get('gradient_release'")


def test_parameters_of_a_model_without_original_names_are_grouped(train):
    source = inspect.getsource(train)
    assert "getattr(p, 'original_name', '')" in source
    assert 'p.original_name.startswith' not in source
