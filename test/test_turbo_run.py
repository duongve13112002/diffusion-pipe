"""Whole [turbo] runs of train.py with a tiny MOSS-Image on the CPU (train_tiny_moss.py)."""

import contextlib
import json
import re
import signal
import time

import pytest
import safetensors
import safetensors.torch
import torch

from test.test_train_end_to_end import launch, start, steps
from tools import turbo_smoke_test as smoke

LORA = {'adapter': {'type': 'lora', 'rank': 4, 'dtype': 'float32'}}
FLY = {'cache_latents': False, 'cache_text_embeddings': False}


class Runs:
    """Runs that see the same pictures in the same order, which depends on where they lie: all in one folder, whose caches they
    share. Each keeps its saves under its name; one that comes again under a name finds them, to resume."""

    def __init__(self, folder):
        self.folder, self.done = folder, {}
        smoke.write_networks(folder)
        self.root = folder / 'run'
        self.root.mkdir()

    def options(self, method, updates=2, turbo=None, **keys):
        return smoke.tiny_options(method, updates, self.folder, turbo, **keys)

    def out(self, name):
        return self.root / f'out_{name}'

    def go(self, name, options, *flags, ranks=1):
        """What rank 0 wrote."""
        with self.named(name):
            return launch(self.root, options, *flags, ranks=ranks)[0]

    @contextlib.contextmanager
    def named(self, name):
        if self.out(name).exists():
            self.out(name).rename(self.root / 'out')
        try:
            yield
        finally:
            if (self.root / 'out').exists():
                (self.root / 'out').rename(self.out(name))

    def once(self, name, options, ranks=1):
        """For what several tests compare with."""
        if name not in self.done:
            self.done[name] = self.go(name, options, ranks=ranks)
        return self.done[name]

    def saved(self, name):
        [run] = self.out(name).iterdir()
        return run


@pytest.fixture(scope='module')
def runs(tmp_path_factory):
    return Runs(tmp_path_factory.mktemp('turbo'))


def weights(folder):
    [file] = [path for path in folder.glob('*.safetensors') if path.name != 'turbo_head.safetensors']
    return safetensors.torch.load_file(file)


def same_steps(one, other, tolerance, *keys):
    assert len(one) == len(other) > 0
    for a, b in zip(one, other):
        for key in ('step', 'loss', 'grad_norm', *keys):
            assert a[key] == pytest.approx(b[key], rel=tolerance, abs=1e-6), (a['step'], key)


SCALARS = {'dmd': ['fake_loss', 'x0_std', 'ca_rms'], 'pfm': ['lpips', 'dino'], 'piflow': ['teacher_gap'], 'gmflow': ['teacher_gap']}


@pytest.mark.parametrize('method, trained', [('dmd', {}), ('dmd', LORA), ('pfm', {}), ('piflow', LORA), ('gmflow', {}), ('gmflow', LORA)],
                         ids=['dmd-full', 'dmd-lora', 'pfm-full', 'piflow-lora', 'gmflow-full', 'gmflow-lora'])
def test_two_pipeline_stages_make_the_steps_of_one(runs, method, trained):
    kind = f'{method}_{"lora" if trained else "full"}'
    one = steps(runs.once(kind, runs.options(method, **trained)))
    two = steps(runs.go(f'{kind}_stages', runs.options(method, pipeline_stages=2, **trained), ranks=2))
    assert [line['step'] for line in one] == [1, 2] and all(line['grad_norm'] > 0 for line in one)
    same_steps(one, two, 1e-3, *SCALARS[method])


@pytest.mark.parametrize('method', SCALARS)
def test_blocks_without_a_checkpoint_make_the_same_steps(runs, method):
    trained = LORA if method == 'piflow' else {}
    whole = steps(runs.once(f'{method}_{"lora" if trained else "full"}', runs.options(method, **trained)))
    text = runs.go(f'{method}_fraction', runs.options(method, activation_checkpointing_fraction=0.5, **trained))
    assert 'recomputes 2 of its 4 checkpointable layers' in text
    same_steps(whole, steps(text), 1e-3, *SCALARS[method])


@pytest.mark.parametrize('method, stage', [('dmd', 2), ('dmd', 3), ('pfm', 3), ('piflow', 3), ('gmflow', 3)])
def test_zero_shards_and_trains_as_plain_replicas_do(runs, method, stage):
    plain = steps(runs.once(f'{method}_replicas', runs.options(method), ranks=2))
    zero = steps(runs.go(f'{method}_zero{stage}', runs.options(method, zero={'stage': stage}), ranks=2))
    same_steps(plain, zero, 1e-3, *SCALARS[method])


@pytest.mark.parametrize('method', SCALARS)
def test_a_lora_goes_on_from_a_checkpoint_as_if_nothing_had_happened(runs, method):
    """On two replicas, with an average of the weights and nothing cached."""
    # Groups of captions follow from measured times, so they differ between runs, by rounding.
    keys = {**LORA, 'ema_decay': 0.5, 'model': FLY, 'text_encoder_batch_size': 1, 'checkpoint_every_n_steps': 2,
            'save_every_n_steps': 4, 'lr_scheduler': 'constant'}
    whole, part = f'{method}_whole', f'{method}_part'
    first = steps(runs.go(whole, runs.options(method, 4, **keys), ranks=2))
    runs.go(part, runs.options(method, 2, **keys), ranks=2)
    last = steps(runs.go(part, runs.options(method, 4, **keys), '--resume_from_checkpoint', ranks=2))
    assert [line['step'] for line in last] == [3, 4]
    same_steps(first[2:], last, 2e-4 if method == 'gmflow' else 1e-6, *SCALARS[method])
    for folder in ('.', 'ema'):
        one, two = (weights(runs.saved(name) / 'step4' / folder) for name in (whole, part))
        torch.testing.assert_close(one, two, atol=1e-5 if method == 'gmflow' else 0, rtol=0)


def test_what_a_saved_model_says_about_itself(runs):
    text = runs.go('says', runs.options('gmflow', 1, {'components': 3, 'steps': 3}, ema_decay=0.5, save_every_n_steps=1, **LORA))
    folder = runs.saved('says') / 'step1'
    names = {path.name for path in folder.iterdir()}
    assert names >= {'adapter_model.safetensors', 'turbo_head.safetensors', 'turbo.json', 'ema'}
    recipe = json.loads((folder / 'turbo.json').read_text())
    assert recipe['steps'] == 3 and recipe['method'] == 'piflow' and len(recipe['sigmas']) == 3 and recipe['sigmas'][0] == 1
    with safetensors.safe_open(folder / 'turbo_head.safetensors', 'pt') as file:
        settings = json.loads(file.metadata()['turbo'])
        assert settings['components'] == 3 and settings['shares'] == recipe['sigmas']
        assert file.get_tensor('means.weight').shape[0] == 3 * 128
    assert not any('turbo_head' in key for key in weights(folder))
    with safetensors.safe_open(folder / 'adapter_model.safetensors', 'pt') as file:
        assert file.metadata()['turbo.steps'] == '3'
    assert (folder / 'ema/turbo_head.safetensors').exists() and 'weights that are trained along' in text


@pytest.mark.parametrize('method', ['dmd', 'gmflow'])
def test_previews_and_evaluations_come_between_the_steps(runs, method):
    """train_tiny_moss.py checks that a preview changes nothing of the training."""
    keys = {'eval_datasets': [{'name': 'ref', 'config': str(runs.root / 'eval.toml')}], 'eval_before_first_step': True,
            'eval_every_n_steps': 1, 'ema_decay': 0.5,
            'preview': {'every_n_steps': 1, 'before_first_step': True, 'cfg': 5.0,
                        'sample': [{'prompt': 'a cat', 'width': 64, 'height': 64},
                                   {'prompt': 'the same', 'width': 64, 'height': 64, 'reference_images': ['{data}/ref1/0.png']}]}}
    plain = steps(runs.once(f'{method}_full', runs.options(method)))
    text = runs.go(f'{method}_previews', runs.options(method, **keys))
    same_steps(plain, steps(text), 2e-4)
    assert text.count('UNCHANGED BY make') == 3 and text.count('Running eval') == 3
    assert '[preview] cfg ignored' in text
    pictures = [path for path in runs.saved(f'{method}_previews').rglob('*') if path.suffix in ('.png', '.jpg', '.webp')]
    assert len(pictures) >= 6


@pytest.mark.parametrize('method', ['dmd', 'piflow'])
def test_another_model_as_the_teacher(runs, method):
    """[teacher] merge_adapters: the model the run starts from, with an adapter of a run before."""
    runs.once('first', runs.options('pfm', 2, save_every_n_steps=2, **LORA))
    adapter = runs.saved('first') / 'step2/adapter_model.safetensors'
    teacher = {'teacher': {'merge_adapters': [{'path': str(adapter), 'weight': 300.0}], 'loss_weight': 0.5}}
    own = steps(runs.once(f'{method}_lora', runs.options(method, **LORA)))
    found = []
    for stages in (1, 2):
        text = runs.go(f'{method}_teacher{stages}', runs.options(method, pipeline_stages=stages, **LORA, **teacher), ranks=stages)
        assert '[teacher] loss_weight ignored' in text
        found.append(steps(text))
    key = {'dmd': 'loss', 'piflow': 'teacher_gap'}[method]
    assert abs(own[0][key] - found[0][0][key]) > 1e-3 * abs(own[0][key])
    same_steps(*found, 1e-3, *SCALARS[method])


@pytest.mark.parametrize('method', ['dmd', 'gmflow'])
def test_a_sigterm_while_images_are_made_saves_the_step_before(runs, method):
    keys = {'gradient_accumulation_steps': 12, 'save_on_sigterm': True}
    with runs.named(f'{method}_sigterm'):
        [(process, log)] = start(runs.root, runs.options(method, 50, {'steps': 6}, **keys))
        try:
            deadline = time.time() + 300
            while not steps(log.read_text()):
                assert process.poll() is None and time.time() < deadline, log.read_text()[-5000:]
                time.sleep(0.05)
            time.sleep(0.5)
            process.send_signal(signal.SIGTERM)
            process.wait(timeout=60)
        finally:
            process.kill()
    text = log.read_text()
    [saved] = map(int, re.findall(r'SIGTERM: the training checkpoint of step (\d+) is saved', text))
    assert steps(text)[-1]['step'] == saved
    text = runs.go(f'{method}_sigterm', runs.options(method, saved + 1, {'steps': 6}, **keys), '--resume_from_checkpoint')
    assert [line['step'] for line in steps(text)] == [saved + 1]


def test_what_a_run_has_no_use_for_is_named_and_ignored(runs):
    keys = {'rl': {'method': 'rdm'}, 'teacher': {'loss_weight': 0.1}, 'uncond_fraction': 0.2,
            'model': {'timestep_sample_method': 'logit_normal', 'shift': 2.0}}
    text = runs.go('ignored', runs.options('dmd', 1, {'cfg_baking': 2.0, 'policy': 'gmflow', 'nonsense': 1}, **LORA, **keys))
    assert len(steps(text)) == 1
    for name in ('[rl] ignored', '[turbo] cfg_baking, policy ignored', 'nonsense', '[teacher] loss_weight ignored', 'timestep_sample_method',
                 'caption_dropout_rate ignored', 'uncond_fraction ignored'):
        assert name in text, name


def test_the_warm_up_takes_nothing_from_the_epochs(runs):
    keys = {'epochs': 2, 'micro_batch_size_per_gpu': 1, 'gradient_accumulation_steps': 1, **LORA}
    counts = []
    for warmup in (0, 20):
        options = runs.options('dmd', 2, {'fake_updates': 1, 'fake_warmup': warmup}, **keys)
        del options['max_steps']
        counts.append(len(steps(runs.go(f'epochs{warmup}', options))))
    assert counts[0] == counts[1] > 2


@pytest.mark.parametrize('keys', [{'skip_nonfinite_steps': True}, {'zero': {'stage': 2}}], ids=['guard', 'zero'])
def test_a_nan_costs_the_step_of_each_network(runs, keys):
    text = runs.go(f'nan_{"zero" in keys}', runs.options('dmd', 4, poisoned_step=1, **keys))
    lines = steps(text)
    assert text.count('a step of the auxiliary network was skipped') == 1 and re.search('^step 2: skipped', text, re.M)
    assert [line['step'] for line in lines][-2:] == [3, 4]
    assert all(line[key] == line[key] for line in lines[-2:] for key in ('loss', 'loss_avg', 'fake_loss', 'dm_rms'))


@pytest.mark.parametrize('method, keys', [('dmd', {}), ('dmd', {'zero': {'stage': 2}}), ('gmflow', LORA), ('piflow', {'zero': {'stage': 3}})],
                         ids=['dmd', 'dmd-zero', 'gmflow-lora', 'piflow-zero'])
def test_nan_in_the_forwards_of_one_gpu_costs_all_of_them_the_step(runs, method, keys):
    """skip_nonfinite_steps is on unless a config says otherwise."""
    text = runs.go(f'one_gpu_{method}_{"zero" in keys}', runs.options(method, 4, nan_forwards=[1, 1], **keys), ranks=2)
    lines = steps(text)
    assert re.search('^step 2: skipped', text, re.M) and [line['step'] for line in lines][-2:] == [3, 4]
    assert all(line[key] == line[key] for line in lines[-2:] for key in ('loss', 'loss_avg', *SCALARS[method]))


def broken_off(runs, name, options, ranks):
    """What each rank of a run that ends in an error wrote."""
    with runs.named(name):
        processes, logs = zip(*start(runs.root, options, ranks=ranks))
        try:
            for process in processes:
                assert process.wait(timeout=200) != 0
        finally:
            for process in processes:
                process.kill()
    return [log.read_text() for log in logs]


@pytest.mark.parametrize('keys', [{}, {'zero': {'stage': 2}}], ids=['guard', 'zero'])
def test_nothing_but_nan_ends_the_run(runs, keys):
    options = runs.options('dmd', 30, poisoned_from=1, nonfinite_patience=3, **keys)
    for text in broken_off(runs, f'only_nan_{"zero" in keys}', options, 2):
        assert 'NonFiniteStepsError' in text and re.search('optimizer steps (of the auxiliary network )?in a row', text)
        assert not steps(text) or steps(text)[-1]['step'] <= 4


def test_an_error_of_the_first_stage_ends_all_of_them(runs):
    texts = broken_off(runs, 'broken_rows', runs.options('pfm', 3, broken_rows=[1, 0], pipeline_stages=2), 2)
    assert 'these rows are broken' in texts[0] and all('Error' in text for text in texts)


def test_going_on_with_another_method_is_said(runs):
    runs.go('other', runs.options('piflow', 1, checkpoint_every_n_steps=1, **LORA))
    text = runs.go('other', runs.options('dmd', 2, **LORA), '--resume_from_checkpoint')
    assert [line['step'] for line in steps(text)] == [2]
    assert "method = 'piflow' -> 'dmd'" in text and 'it starts from the model as it is now, with its warm-up' in text


@pytest.mark.parametrize('method', ['dmd', 'gmflow', 'pfm'])
def test_swapped_blocks_make_the_same_steps(runs, method):
    plain = steps(runs.once(f'{method}_lora', runs.options(method, **LORA)))
    text = runs.go(f'{method}_swap', runs.options(method, blocks_to_swap=1, **LORA))
    assert int(re.search(r'SWAPPED (\d+) times', text)[1]) > 8
    same_steps(plain, steps(text), 1e-3, *SCALARS[method])


@pytest.mark.parametrize('keys', [{'fp8_training': {'recipe': 'mxfp8'}}, {'model': {'dtype': 'float16'}, 'loss_scale': {'init_scale': 1024.0}, **LORA}],
                         ids=['mxfp8', 'float16'])
@pytest.mark.parametrize('method', ['dmd', 'gmflow', 'pfm'])
def test_with_other_number_formats(runs, method, keys):
    """fp8 with a stand-in for Transformer Engine."""
    lines = steps(runs.go(f'{method}_{"_".join(keys)}', runs.options(method, **keys)))
    assert len(lines) == 2 and not smoke.problems_of(method, lines)


def test_the_tiny_dataset_has_a_batch_for_each_of_many_gpus(tmp_path):
    """The smoke test with --num_gpus: more replicas than half its pictures."""
    found = launch(tmp_path / 'run', smoke.tiny_options('piflow', 1, tmp_path), ranks=3)[0]
    assert len(steps(found)) == 1
