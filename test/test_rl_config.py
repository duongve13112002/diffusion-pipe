"""utils/rl/config.py: the [rl] table, its defaults, what it warns about and how a rollout is cut into steps. And the example
configs and tools/prompts_to_dataset.py."""

import json
import re
import sys
import types
from pathlib import Path

import pytest
import toml
import torch
from PIL import Image

from tools import prompts_to_dataset
from utils.rl import config as rl

REPO = Path(__file__).resolve().parent.parent
CUSTOM = {'rewards': ['custom'], 'custom': [{'function': 'math:sqrt'}]}


def applied(table=None, **keys):
    config = {'model': {'type': 'flux'}, 'rl': dict(table or {}), **keys}
    rl.apply_rl_config_defaults(config)
    return config


def kinds(config):
    return [kind for kind, _, _ in config['rl']['reward_tables']]


def test_an_empty_table_is_a_whole_run(capsys):
    table = applied()['rl']
    assert (table['method'], table['updates_per_rollout'], table['train_steps'], table['kl_beta']) == ('rdm', 2, 'all', 0.001)
    assert table['rewards'] == ['candor', 'adversarial']
    assert 'no rewards given: using candor + adversarial' in capsys.readouterr().out


def test_without_the_table_nothing_changes():
    config = {'model': {}, 'gradient_accumulation_steps': 3, 'teacher': {}}
    before = json.dumps(config)
    rl.apply_rl_config_defaults(config)
    assert json.dumps(config) == before and not rl.is_on(config) and not rl.needs_vae(config)


def test_prompts_alone_leave_candor_and_a_table_asks_for_its_reward(capsys):
    assert kinds(applied({'real_images': False})) == ['candor']
    assert kinds(applied({'custom': [{'function': 'math:sqrt'}]})) == ['candor', 'adversarial', 'custom']
    assert kinds(applied({'real_images': False, 'rewards': ['adversarial', 'candor']})) == ['candor']
    assert 'reward adversarial ignored' in capsys.readouterr().out
    with pytest.raises(ValueError, match='no reward is left'):
        applied({'real_images': False, 'rewards': ['adversarial']})


@pytest.mark.parametrize('method,values', [
    ('rdm', (2, 'all', 0.001, 16)), ('art', (2, 'all', 0.001, 16)), ('nft', (1, 4, 0.0, 16)), ('grpo', (1, 2, 0.0, 16)),
    ('spin', (1, 4, 0.0, 1))])
def test_each_method_has_defaults_that_a_value_replaces(method, values):
    keys = ('updates_per_rollout', 'train_steps', 'kl_beta', 'images_per_prompt')
    assert tuple(applied({'method': method})['rl'][key] for key in keys) == values
    assert applied({'method': method, 'train_steps': 3})['rl']['train_steps'] == 3


def test_spin_scores_nothing_and_depends_on_what_is_trained(capsys):
    full = applied({'method': 'spin', 'rewards': ['vlm'], 'vlm': [{'path': 'x'}], 'cfg': 4.0})['rl']
    assert (full['beta'], full['guard'], full['reward_tables'], full['cfg']) == (1000.0, 0.99, [], 1.0)
    out = capsys.readouterr().out
    assert 'rewards, vlm ignored' in out and "cfg ignored: method = 'spin'" in out
    adapter = applied({'method': 'spin'}, adapter={'type': 'lora'})['rl']
    assert (adapter['beta'], adapter['guard']) == (500.0, 0.9)
    with pytest.raises(ValueError, match='learns from the dataset'):
        applied({'method': 'spin', 'real_images': False})


def test_keys_that_do_not_apply_are_named_and_ignored(capsys):
    config = applied({'method': 'nft', 'eta': 2.0, 'clip_range': 1.0, 'nonsense': 1, 'vlm': [{}], 'rewards': ['candor'],
                      'candor': {'probe': 4}},
                     gradient_accumulation_steps=4, teacher={'path': 'x'}, image_micro_batch_size_per_gpu=2,
                     adapter={'type': 'lora', 'dropout': 0.1},
                     model={'type': 'moss_image', 'stream_loss': {}, 'flux_shift': True, 'train_pdd_head': 'all'})
    out = capsys.readouterr().out
    for words in ("clip_range, eta ignored: method = 'nft'", 'unknown keys, which are ignored: nonsense', '[rl.vlm] ignored',
                  'probe', 'gradient_accumulation_steps ignored', '[teacher] ignored', '[model.stream_loss] ignored',
                  'image_micro_batch_size_per_gpu ignored', '[adapter] dropout ignored', 'flux_shift ignored',
                  'train_pdd_head ignored'):
        assert words in out, words
    assert not {'gradient_accumulation_steps', 'teacher', 'image_micro_batch_size_per_gpu'} & set(config)
    assert config['adapter']['dropout'] == 0.0 and 'stream_loss' not in config['model']
    assert not {'eta', 'nonsense', 'vlm'} & set(config['rl'])


def test_settings_of_views_that_are_off(capsys):
    applied({'features_sigma': 0.3, 'kernel': 'linear', 'bandwidth': 1.0})
    out = capsys.readouterr().out
    assert "features_sigma ignored: features = 'latent'" in out and 'bandwidth ignored' in out


@pytest.mark.parametrize('table,words', [
    ({'method': 'ppo'}, 'method must be one of'), ({'steps': 1}, 'steps must be'), ({'images_per_prompt': 1}, 'at least 2'),
    ({'prompts_per_rollout': 2.0}, 'whole number'), ({'train_steps': 0}, 'train_steps'), ({'kl_beta': -1}, 'kl_beta'),
    ({'eta': 0}, 'eta'), ({'cfg': 'high'}, 'cfg'), ({'cfg': True}, 'cfg'), ({'rewards': ['beauty']}, 'unknown names: beauty'),
    ({'rewards': []}, 'list of names'), ({'candor': [{}]}, 'single brackets'), ({'vlm': 'x'}, 'must be a table'),
    ({'kernel': 'cubic'}, 'kernel'), ({'features_sigma': 1.5}, 'at most 1'), ({'real_images': 1}, 'real_images'),
    ({'method': 'nft', 'old_decay_max': 2}, 'at most 1'), ({'method': 'grpo', 'clip_range': 0}, 'clip_range'),
    ({'method': 'spin', 'refresh_every': 0}, 'refresh_every'), ({'seed': -1}, 'seed'), ({'rewards': ['vlm']}, 'exactly one of'),
    ({'rewards': ['custom'], 'custom': [{'function': 'a:b', 'name': 'x'}, {'function': 'a:c', 'name': 'x'}]}, 'two rewards')])
def test_values_that_make_no_sense_stop_the_run(table, words):
    with pytest.raises(ValueError, match=words):
        applied(table)


def cut(table, levels=10, replicas=1, rows=4):
    return rl.plan(applied({**CUSTOM, **table})['rl'], levels, replicas, rows)


def test_a_rollout_divides_into_steps(capsys):
    # rdm: each update has half of the prompts with all their images.
    plan = cut({}, replicas=4)
    assert (plan.prompts, plan.images, plan.updates, plan.rows, plan.accumulation) == (8, 16, 2, 4, 8 * 16 * 10 // (4 * 2))
    assert plan.images_per_step == 256
    # The others: half of the images of every prompt.
    assert cut({'method': 'art'}, replicas=4) == rl.Plan(8, 16, 2, 10, 4, 160, 4)
    assert 'rounded' not in capsys.readouterr().out
    # 7 replicas x 2 updates.
    plan = cut({'images_per_prompt': 15}, replicas=7)
    assert (plan.prompts * 7, plan.images) == (42, 16)
    assert 'prompts_per_rollout = 32 is rounded up to 42 and images_per_prompt = 15 is rounded up to 16' in capsys.readouterr().out
    # spin: a real picture and the model's own share a micro batch.
    plan = cut({'method': 'spin', 'images_per_prompt': 2}, levels=4, rows=4)
    assert (plan.rows, plan.images, plan.accumulation) == (4, 2, 64 * 2 * 4 // 2)
    assert cut({'method': 'spin'}, levels=4, rows=1).rows == 2


def test_few_prompts_in_a_step_are_worth_a_warning(capsys):
    cut({'prompts_per_rollout': 16})
    assert 'an optimizer step sees 8 different prompts' in capsys.readouterr().out
    cut({'method': 'grpo', 'prompts_per_rollout': 16})
    assert 'different prompts' not in capsys.readouterr().out


def test_the_sampler_takes_the_models_settings_and_then_those_of_the_table(capsys):
    class Model:
        preview_unused = ('guidance',)
        name = 'some-model'

        def __init__(self, **settings):
            self.settings = settings

        def preview_settings(self, edits):
            return {**self.settings, 'negative_prompt': '' if edits else 'bad'}

    def settings(model, **table):
        return rl.rollout_settings(model, applied({**CUSTOM, **table})['rl'], False)
    assert settings(Model(steps=28, cfg=4.0, shift=3.0))['steps'] == 10
    assert settings(Model(steps=4))['steps'] == 4
    assert 'ignored' not in capsys.readouterr().out
    made = settings(Model(steps=28, cfg=4.0, shift=3.0), steps=20, shift=1.5, guidance=2.0, cfg=2.0)
    assert (made['steps'], made['shift'], made['cfg'], 'guidance' in made) == (20, 1.5, 2.0, False)
    assert '[rl] guidance ignored: some-model has no use for it' in capsys.readouterr().out


def test_the_levels_there_are_to_train(capsys):
    def levels(method, **table):
        return rl.trained_levels(applied({**CUSTOM, 'method': method, **table})['rl'], 6)
    assert (levels('rdm'), levels('grpo'), levels('nft'), levels('nft', train_steps=9)) == (6, 2, 4, 9)
    assert levels('grpo', train_steps=6) == 5 and 'more than the 5 steps' in capsys.readouterr().out
    assert levels('art', train_steps=3) == 3


def test_sizes_with_micro_batches_of_their_own_share_the_smallest(capsys):
    assert rl.micro_batch_size(3) == 3 and rl.micro_batch_size({512: 8, 1024: 2}) == 2
    assert 'the smallest of micro_batch_size_per_gpu' in capsys.readouterr().out


EXAMPLES = sorted({*(REPO / 'examples/rl').glob('rl_*.toml'), *(REPO / 'examples/moss_image').glob('*_rl_*.toml')}
                  - {REPO / 'examples/moss_image/moss_image_rl_dataset.toml'})


@pytest.mark.parametrize('path', EXAMPLES, ids=lambda path: path.stem)
def test_the_examples_are_valid_and_nothing_in_them_is_ignored(path, capsys):
    config = toml.loads(path.read_text())
    assert (REPO / config['dataset']).is_file()
    rl.apply_rl_config_defaults(config)
    table = config['rl']
    micro = config['micro_batch_size_per_gpu']
    replicas = 7 if '8xb200' in path.stem else 1
    plan = rl.plan(table, rl.trained_levels(table, table['steps'] or 10), replicas, micro)
    out = capsys.readouterr().out
    assert 'ignored' not in out and 'rounded' not in out and 'different prompts' not in out, out
    assert plan.accumulation > 0
    # The commented tables too: what a reader uncomments has to be valid.
    text = re.sub(r"^#(\[\[rl\.vlm\]\]|endpoints = |max_questions|max_side|thinking|temperature|top_p|max_tokens)", r'\1',
                  path.read_text(), flags=re.M)
    config = toml.loads(text)
    if 'rewards' in config['rl']:
        config['rl']['rewards'] = [*config['rl']['rewards'], 'vlm']
        rl.apply_rl_config_defaults(config)
        assert 'vlm' in config['rl']['rewards'] and 'ignored' not in capsys.readouterr().out


def test_the_document_names_every_setting():
    """docs/rl.md is where the owner looks a key up."""
    from utils.rl.rewards import NAMES, reward_class
    text = (REPO / 'docs/rl.md').read_text()
    keys = {*rl.DEFAULTS, *(key for keys in rl.METHOD_DEFAULTS.values() for key in keys)}
    for name in NAMES:
        keys |= set(reward_class(name).defaults)
    assert not [key for key in sorted(keys) if f'`{key}`' not in text]


class TestPromptsToDataset:
    def run(self, monkeypatch, *arguments):
        monkeypatch.setattr(sys, 'argv', ['prompts_to_dataset.py', *map(str, arguments)])
        prompts_to_dataset.main()

    def test_lines_and_json_become_blank_pictures_with_texts(self, tmp_path, monkeypatch):
        (tmp_path / 'p.txt').write_text('a cat\n\n  zwei Hunde, ünter\n', encoding='utf-8')
        self.run(monkeypatch, tmp_path / 'p.txt', tmp_path / 'out', '--sizes', '64x32', '32x64')
        (tmp_path / 'p.jsonl').write_text(json.dumps({'prompt': 'two\nlines', 'width': 48, 'height': 80}) + '\n'
                                          + json.dumps({'caption': {'summary': 'x'}}) + '\n')
        self.run(monkeypatch, tmp_path / 'p.jsonl', tmp_path / 'out', '--sizes', '64x64')
        names = sorted(path.name for path in (tmp_path / 'out').glob('*.png'))
        assert names == [f'{i:08d}.png' for i in range(4)]
        assert [Image.open(tmp_path / 'out' / name).size for name in names] == [(64, 32), (32, 64), (48, 80), (64, 64)]
        texts = [(tmp_path / 'out' / name).with_suffix('.txt').read_text(encoding='utf-8') for name in names]
        assert texts == ['a cat', 'zwei Hunde, ünter', 'two\nlines', '{"summary": "x"}']

    @pytest.mark.parametrize('line', ['nonsense', '{"text": "x"}', '{"prompt": "x", "width": 5}', '["x"]'])
    def test_a_line_that_is_no_prompt_is_named(self, tmp_path, monkeypatch, line):
        (tmp_path / 'p.jsonl').write_text('{"prompt": "x"}\n' + line + '\n')
        with pytest.raises(SystemExit, match='line 2'):
            self.run(monkeypatch, tmp_path / 'p.jsonl', tmp_path / 'out')
        assert not (tmp_path / 'out').exists()


def test_weights_that_are_all_0_are_refused():
    with pytest.raises(ValueError, match='every reward .*candor.* has weight 0'):
        applied({'rewards': ['candor'], 'candor': {'weight': 0}})
    applied({'rewards': ['candor', 'custom'], 'candor': {'weight': 0}, 'custom': {'function': 'a:b'}})


class OneReplica:
    def all_reduce(self, tensor):
        return tensor


def combined(*scores, weights=(1.0, 1.0), floors=(0.1, 0.1), images=16):
    from types import SimpleNamespace

    from utils.rl.rewards import combine
    values = [torch.as_tensor(score, dtype=torch.float32).flatten() for score in scores]
    rewards = [SimpleNamespace(weight=weight, std_floor=floor) for weight, floor in zip(weights, floors)]

    class Batch(list):
        groups = torch.arange(len(values[0]) // images).repeat_interleave(images)
    total, differ = combine(values, rewards, Batch(values[0]), OneReplica())
    return total.reshape(-1, images), differ


def test_a_rare_good_image_does_not_shift_its_prompts_mean():
    # One prompt of ten has one good image among 100, the others say nothing.
    scores = torch.zeros(10, 100)
    scores[3, 7] = 1
    total, differ = combined(scores, images=100, floors=(0.05,))
    assert total[3, 7] == 5 and float(total[3].mean()) == pytest.approx(0, abs=1e-5)
    assert (total[3, :7] == total[3, 0]).all() and not total[[0, 9]].any()
    assert differ.tolist() == [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]
    from utils.rl.objectives import nft_share
    assert float(nft_share(total[3]).mean()) == pytest.approx(0.5, abs=1e-6)


def test_differences_below_the_floor_stay_small_even_when_no_prompt_has_others():
    noise = torch.randn(4, 16, generator=torch.Generator().manual_seed(0))
    noise = (noise - noise.mean(1, keepdim=True)) / noise.std(1, unbiased=False, keepdim=True)
    total, differ = combined(0.9 + 0.001 * noise)
    torch.testing.assert_close(differ, torch.full((4,), 0.01), atol=1e-4, rtol=0)
    torch.testing.assert_close(total, 0.01 * noise, atol=1e-4, rtol=0)
    # Above it the unit of the reward does not matter, nor how many rewards say the same, nor their weights.
    for scores, weights in (([3 * noise], (1.0,)), ([noise, 700 * noise], (1.0, 1.0)), ([noise, noise], (0.2, 5.0))):
        total, differ = combined(*scores, weights=weights)
        torch.testing.assert_close(total, noise, atol=1e-3, rtol=0)
        assert (differ == 1).all()
    # A reward that sees no difference leaves the word to the other; one without a weight does not count.
    total, differ = combined(noise, 0.5 + 0 * noise)
    torch.testing.assert_close(total, noise, atol=1e-3, rtol=0)
    assert (differ == 1).all()
    assert not combined(0 * noise, noise, weights=(1.0, 0.0))[1].any()


def test_an_image_without_a_score_leaves_the_others_centred():
    scores = torch.randn(2, 16, generator=torch.Generator().manual_seed(1))
    scores[0, 3] = float('nan')
    scores[1] = float('nan')
    total, differ = combined(scores)
    assert total[0].isnan().tolist() == [i == 3 for i in range(16)] and total[1].isnan().all()
    assert float(total[0].nansum()) == pytest.approx(0, abs=1e-5) and differ.tolist() == [1, 0]


class TestConfig:
    @pytest.mark.parametrize('table,words', [
        ({'shift': 0}, 'shift'), ({'guidance': -1}, 'guidance'), ({'bandwidth': 0}, 'bandwidth'),
        ({'features_weight': -1}, 'features_weight'), ({'features_layer': 0}, 'features_layer'), ({'features': 'dino'}, 'features'),
        ({'method': 'nft', 'beta': 0}, 'beta'), ({'method': 'nft', 'old_decay_step': -1}, 'old_decay_step'),
        ({'method': 'spin', 'guard': 1.5}, 'guard'), ({'method': 'spin', 'beta': 0}, 'beta')])
    def test_more_values_that_make_no_sense(self, table, words):
        with pytest.raises(ValueError, match=rf'\[rl\] {words} '):
            applied(table)

    def test_the_key_has_to_be_a_table(self):
        with pytest.raises(ValueError, match=r'write \[rl\]'):
            rl.apply_rl_config_defaults({'model': {}, 'rl': [{'method': 'rdm'}]})

    def test_the_vae_is_loaded_when_something_looks_at_the_images(self):
        def needs(**table):
            return rl.needs_vae(applied(table))
        assert not needs(rewards=['candor'], save_samples_every=0) and needs(rewards=['candor'])
        assert needs(**CUSTOM, save_samples_every=0) and not needs(method='spin', save_samples_every=0)

    def test_rewards_of_one_kind_are_numbered_and_one_name_is_a_list(self):
        two = [{'function': 'math:sqrt'}, {'function': 'math:exp'}]
        assert [name for _, name, _ in applied({'rewards': 'custom', 'custom': two})['rl']['reward_tables']] == ['custom1', 'custom2']
        assert applied({'rewards': 'candor'})['rl']['rewards'] == ['candor']

    def test_grpo_too_makes_its_images_without_guidance(self, capsys):
        assert applied({**CUSTOM, 'method': 'grpo', 'cfg': 4.0})['rl']['cfg'] == 1.0
        assert "cfg ignored: method = 'grpo'" in capsys.readouterr().out
        assert applied({**CUSTOM, 'method': 'nft', 'cfg': 4.0})['rl']['cfg'] == 4.0

    def test_what_is_put_aside_is_gone(self, capsys):
        config = applied(CUSTOM, adapter={'type': 'lora', 'rank_dropout': 0.2, 'dropout': 0.0},
                         model={'type': 'moss_image', 'train_pdd_head': 'all', 'clean_end_share': 0.3})
        out = capsys.readouterr().out
        assert config['adapter'] == {'type': 'lora', 'rank_dropout': 0.0, 'dropout': 0.0} and '[adapter] rank_dropout ignored' in out
        assert 'train_pdd_head' not in config['model'] and 'clean_end_share ignored' in out

    def test_all_steps_of_grpo_are_those_that_draw_noise_and_the_seed_reaches_the_sampler(self):
        table = applied({**CUSTOM, 'method': 'grpo', 'train_steps': 'all', 'seed': 7})['rl']
        assert rl.trained_levels(table, 6) == 5
        model = types.SimpleNamespace(preview_unused=(), preview_settings=lambda edits: {'steps': 30, 'seed': 0})
        assert rl.rollout_settings(model, table, False)['seed'] == 7

    def test_a_micro_batch_larger_than_a_group_does_not_make_more_images(self):
        plan = cut({'method': 'nft', 'images_per_prompt': 3, 'updates_per_rollout': 2}, levels=4, rows=8)
        assert (plan.images, plan.rows) == (4, 2)

    @pytest.mark.parametrize('model, top, named', [
        ({}, {'huber_delta': 0.1}, 'huber_delta'), ({}, {'smooth_l1_beta': 1.0}, 'smooth_l1_beta'),
        ({}, {'uncond_fraction': 0.1}, 'uncond_fraction'), ({'min_snr_gamma': 5}, {}, 'min_snr_gamma'),
        ({'debiased_estimation_loss': True}, {}, 'debiased_estimation_loss'), ({'diff_loss_weight': 2.0}, {}, 'diff_loss_weight'),
        ({'cfg_drop_rate': 0.1}, {}, 'cfg_drop_rate'), ({'repa_weight': 0.5}, {}, 'repa_weight'),
        ({'first_frame_conditioning_p': 0.5}, {}, 'first_frame_conditioning_p'), ({'shift': 3.0}, {}, 'shift'),
        ({'type': 'flux', 'min_t': 0.2}, {}, 'min_t'), ({'sigma_mean': 0.1}, {}, 'sigma_mean'),
        ({'clean_end_share_refresh_every': 5}, {}, 'clean_end_share_refresh_every'), ({'uniform_fraction': 0.1}, {}, 'uniform_fraction'),
        ({'text_loss_weight': 0.5}, {}, 'text_loss_weight'), ({'guidance': 3.5}, {}, '[model] guidance')])
    def test_settings_of_the_ordinary_loss_and_its_noise_are_named(self, capsys, model, top, named):
        config = applied(CUSTOM, model={'type': 'flux', **model}, **top)
        said = capsys.readouterr().out
        assert f'{named} ignored' in said and 'WARNING' in said
        assert not config['model'].get('repa_weight')

    def test_a_guidance_of_1_is_what_a_run_has(self, capsys):
        applied(CUSTOM, model={'type': 'flux', 'guidance': 1.0})
        assert 'guidance ignored' not in capsys.readouterr().out

    def test_an_expert_of_wan_keeps_its_range(self, capsys):
        applied(CUSTOM, model={'type': 'wan', 'min_t': 0.875, 'max_t': 1.0})
        assert 'min_t' not in capsys.readouterr().out

    def test_the_gradient_of_a_step_is_not_released_early(self, capsys):
        config = applied(CUSTOM, optimizer={'type': 'adamw', 'lr': 1e-4, 'gradient_release': True})
        assert config['optimizer']['gradient_release'] is False and 'gradient_release ignored' in capsys.readouterr().out
