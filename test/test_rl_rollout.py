"""utils/rl/run.py and source.py in one process: a network of a few hundred numbers on 2 x 2 latents makes images, is scored
and trained. What a whole run of train.py cannot show at a price a test may have (test_rl_run.py has those)."""

import copy
import gc
import threading
import time
import types
import weakref
from pathlib import Path

import pytest
import torch
from torch import nn

from models.base import BasePipeline
from utils.preview import Interrupted, Unsupported
from utils import row_loader
from utils.rl import objectives, source
from utils.rl import run as rl_run
from utils.rl.config import apply_rl_config_defaults
from utils.rl.rewards.base import RolloutBatch

SMOKE = Path(__file__).resolve().parent.parent / 'tools/rl_smoke_test.py'
STEPS = 4


class Toy(BasePipeline):
    name = 'toy'

    def __init__(self):
        self.model_config = {}

    def prepare_inputs(self, batch, timestep_quantile=None):
        x0 = batch['latents'].float()
        noise = torch.randn_like(x0)
        t = torch.full((len(x0), 1, 1, 1), float(timestep_quantile))
        return ((1 - t) * x0 + t * noise, t, batch['text']), (noise - x0, torch.tensor([]))

    def rl_decode(self, states, vae, sample):
        return states[:, :3].sigmoid().movedim(1, -1)


class Net(nn.Module):
    """The flow to half the state, and what is learned on top of it."""

    def __init__(self):
        super().__init__()
        with torch.random.fork_rng():
            torch.manual_seed(0)
            self.layers = nn.Sequential(nn.Linear(17 + 2, 32), nn.Tanh(), nn.Linear(32, 16))
        self.modes = []

    def forward(self, features):
        x, t, text = features
        self.modes.append((self.training, torch.is_grad_enabled()))
        learned = self.layers(torch.cat([x.flatten(1), t.flatten(1), text], 1)).reshape(x.shape)
        return 0.5 * x / t + 0.3 * learned


class Loader:
    """What a run asks of a PromptLoader."""

    def __init__(self, first=0):
        self.given, self.calls = first, []

    def mark(self):
        self.calls.append('mark')

    def hold(self):
        self.calls.append('hold')

    def release(self):
        self.calls.append('release')

    def __next__(self):
        n = self.given
        self.given += 1
        # The dataset's own pictures are bright.
        batch = {'latents': torch.full((1, 4, 2, 2), 1.5), 'caption': [f'prompt {n}'],
                 'text': torch.tensor([[1.0, n % 4 / 4]]), 'mask': None}
        return {'batch': batch, 'null': {**batch, 'caption': [''], 'text': torch.zeros(1, 2)}, 'size': (32, 32, 1),
                'references': [], 'name': f'{n}.png', 'edits': False}


@pytest.fixture(autouse=True)
def one_process(monkeypatch):
    monkeypatch.setattr(rl_run, 'is_main_process', lambda: True)
    # Its garbage collection takes most of the time of so small a run.
    monkeypatch.setattr('utils.rollout.empty_cuda_cache', lambda: None)
    monkeypatch.setattr('utils.preview.empty_cuda_cache', lambda: None)


def made(tmp_path, method, reward='bright', replica=0, replicas=1, resumed_from=None, net=None, micro=4, **table):
    config = {'model': {'type': 'toy'}, 'rl': {
        'method': method, 'prompts_per_rollout': 4, 'images_per_prompt': 8, 'steps': STEPS, 'kl_beta': 0.0,
        'save_samples_every': 0, 'rewards': ['custom'],
        'custom': [{'name': 'mock', 'function': f'{SMOKE}:{reward}'}], **table}}
    if method == 'spin':
        for key in ('rewards', 'custom'):
            del config['rl'][key]
        config['rl'].setdefault('beta', 20.0)
    apply_rl_config_defaults(config)
    model, net = Toy(), net or Net()
    for key, p in net.named_parameters():
        p.original_name = key
    run = rl_run.RLRun(config, model, {}, replicas, micro, vae=object())
    grid = types.SimpleNamespace(get_data_parallel_rank=lambda: 0, get_data_parallel_world_size=lambda: 1,
                                 get_data_parallel_group=lambda: None, get_pipe_parallel_rank=lambda: 0)
    engine = types.SimpleNamespace(grid=grid, num_stages=1, device=torch.device('cpu'), module=net)
    run.attach(engine, net, objectives.RLLoss(method, None, model))
    # As on this replica of several, with nobody to talk to.
    run.replica, run.replicas = replica, replicas
    run.net = net
    run.start(Loader(), tmp_path, vae_in_loader=True, resumed_from=resumed_from)
    run.context.world_size = 1
    run.optimizer = torch.optim.Adam(net.parameters(), lr=3e-3)
    return run


def train(run, steps):
    """[the scalars of each step]"""
    lines = []
    for _ in range(steps):
        items = run.next_step()
        run.net.modes.clear()
        for features, label in items:
            (run.loss_fn(run.net(features), label) / run.plan.accumulation).backward()
        run.optimizer.step()
        run.optimizer.zero_grad()
        lines.append(run.after_step())
    return lines


def values(net):
    return [p.detach().clone() for p in net.parameters()]


def equal(some, others):
    return all(map(torch.equal, some, others))


@pytest.mark.parametrize('method', ['rdm', 'art'])
def test_the_updates_of_a_rollout_share_out_its_prompts_or_its_images(tmp_path, method):
    run = made(tmp_path, method)
    run._roll()
    updates = [run._items(update) for update in range(2)]
    seen = [{(prompt.number, int(i)) for prompt, _, rows in items for i in rows} for items in updates]
    everything = {(number, i) for number in range(4) for i in range(8)}
    assert not seen[0] & seen[1] and seen[0] | seen[1] == everything
    # All of a prompt's images in one update, or some of every prompt's in each.
    assert [len({number for number, _ in part}) for part in seen] == ([2, 2] if method == 'rdm' else [4, 4])
    # Each image at every level, once.
    assert all(len({(p.number, s.step, int(i)) for p, s, rows in items for i in rows}) == run.plan.rows * len(items)
               for items in updates)


@pytest.mark.parametrize('method, table, micro', [
    ('rdm', {'updates_per_rollout': 3, 'images_per_prompt': 5}, 4), ('art', {'updates_per_rollout': 3, 'images_per_prompt': 7}, 4),
    ('nft', {'updates_per_rollout': 2, 'images_per_prompt': 3}, 8), ('grpo', {'images_per_prompt': 9}, 2),
    ('spin', {'images_per_prompt': 3, 'updates_per_rollout': 2}, 4), ('spin', {}, 1), ('spin', {'images_per_prompt': 5}, 6)])
def test_every_micro_batch_is_full_whatever_the_numbers(tmp_path, method, table, micro):
    run = made(tmp_path, method, micro=micro, **table)
    run._roll()
    for update in range(run.plan.updates):
        items = run._items(update)
        assert len(items) == run.plan.accumulation and {len(rows) for _, _, rows in items} == {run.plan.rows}
        assert run.plan.rows <= max(micro, 2)
        if method == 'spin':
            # A real image and the model's own from the same noise.
            for _, state, rows in items:
                assert (rows[0::2] % 2 == 0).all() and torch.equal(rows[1::2], rows[0::2] + 1)
                a, b = state.level.a, state.level.b
                noise = (state.x[rows][0::2] - a * 1.5) / b
                own = (state.x[rows][1::2] - b * noise) / a
                wanted = torch.cat([prompt.images for prompt in run.prompts])
                assert all((wanted - image).abs().flatten(1).max(1).values.min() < 1e-4 for image in own)


def test_a_group_of_art_points_by_all_its_images_whichever_update_trains_them(tmp_path):
    run = made(tmp_path, 'art')
    run._roll()
    for prompt in run.prompts:
        expected, _ = objectives.art_direction(prompt.images, prompt.scores)
        torch.testing.assert_close(prompt.direction, expected)


@pytest.mark.parametrize('method', ['rdm', 'nft', 'spin'])
def test_a_rollout_leaves_the_weights_and_the_mode_as_they_were(tmp_path, method):
    run = made(tmp_path, method, kl_beta=0.01, old_decay_step=0.1)
    train(run, 2)
    before, state = values(run.net), torch.get_rng_state()
    run.net.modes.clear()
    run.updates_left = 0
    items = list(run.next_step())
    assert equal(values(run.net), before) and run.net.training and torch.equal(torch.get_rng_state(), state)
    # The images were made in eval mode and without gradients.
    assert set(run.net.modes) == {(False, False)} and items


@pytest.mark.parametrize('method', ['nft', 'spin'])
def test_the_images_are_made_by_the_copy_that_follows(tmp_path, method):
    run = made(tmp_path, method, old_decay_step=0.2, old_decay_max=0.5, refresh_every=2)
    start = values(run.net)
    kept = [start]
    copies = []
    for step in range(3):
        old = copy.deepcopy(run.net)
        with torch.no_grad():
            for (name, p) in old.named_parameters():
                p.copy_(run.old.shadow[name])
        list_of = list(run.next_step())
        features, label = list_of[0]
        with torch.no_grad():
            torch.testing.assert_close(old(features), label[1], atol=1e-5, rtol=1e-5)
        for features, label in list_of:
            (run.loss_fn(run.net(features), label) / run.plan.accumulation).backward()
        run.optimizer.step()
        run.optimizer.zero_grad()
        run.after_step()
        kept.append(values(run.net))
        copies.append([value.clone() for value in run.old.shadow.values()])
    if method == 'nft':
        # copy = decay * copy + (1 - decay) * weights, with a decay of 0.2, 0.4 and then at most 0.5.
        expected = start
        for decay, weights, found in zip((0.2, 0.4, 0.5), kept[1:], copies, strict=True):
            expected = [decay * a + (1 - decay) * b for a, b in zip(expected, weights)]
            for a, b in zip(expected, found):
                torch.testing.assert_close(a, b)
    else:
        assert equal(copies[0], start) and equal(copies[1], kept[2]) and equal(copies[2], kept[2])


def test_the_penalty_and_the_reference_are_of_the_launch_weights(tmp_path):
    run = made(tmp_path, 'rdm', kl_beta=0.5)
    launch = copy.deepcopy(run.net)
    first = train(run, 3)
    assert first[0]['rl/reference'] == pytest.approx(0, abs=1e-5) and first[1]['rl/reference'] > 1e-3
    for features, (_, _, _, numbers, reference) in run.next_step():
        with torch.no_grad():
            torch.testing.assert_close(launch(features), reference, atol=1e-5, rtol=1e-5)
        assert (numbers[:, -1] == 0.5).all()


def test_every_replica_and_rollout_has_noise_of_its_own_whatever_their_number(tmp_path):
    def numbers(replica, replicas, prompts):
        run = made(tmp_path, 'art', replica=replica, replicas=replicas, prompts_per_rollout=prompts)
        found = []
        for _ in range(2):
            run._roll()
            found.append([prompt.number for prompt in run.prompts])
        return found
    one, two = numbers(0, 2, 8), numbers(1, 2, 8)
    assert [sorted(a + b) for a, b in zip(one, two)] == [list(range(8)), list(range(8, 16))] == numbers(0, 1, 8)
    # The same prompt number is the same noise.
    assert one[0] == [0, 2, 4, 6]


def test_the_scores_reach_the_images_they_are_of(tmp_path):
    """candor's numbers, which are measured while the images are made, and a reward's that is asked afterwards."""
    run = made(tmp_path, 'nft', rewards=['candor', 'custom'], candor={'probes': 2, 'levels': [0.5]})

    class Judge:
        name, weight, std_floor, remote, needs_real_images = 'candor', 1.0, 1e-4, False, False

        def measure(self, prompt, forward):
            return prompt.images.flatten(1).mean(1, keepdim=True).double()

        def finish(self, measured, context):
            return measured[:, 0].float()

        def applies(self, references):
            return True

        def score(self, batch):
            return batch.extra['candor']

        def chosen(self, batch):
            return torch.ones(len(batch), dtype=torch.bool)

        def learn(self, batch):
            pass

        def metrics(self):
            return {}
    run.candor = run.rewards[0] = Judge()
    run.rewards[1].weight = 0.0
    for _ in range(2):
        run._roll()
        for prompt in run.prompts:
            means = prompt.images.flatten(1).mean(1)
            assert prompt.scores.argsort().tolist() == means.argsort().tolist()
    # And in the labels: the share of a good image is above a half, that of a bad one below.
    for prompt, state, rows in run._items(0):
        share = run._label(prompt, state, rows)[3][:, 2]
        assert ((share > 0.5) == (prompt.scores[rows] > 0)).all()


def test_a_reward_scores_only_the_prompts_it_is_for_and_each_under_its_name(tmp_path):
    run = made(tmp_path, 'rdm')

    class Fixed:
        std_floor, weight = 1e-4, 1.0

        def __init__(self, name, value, remote, reference):
            self.name, self.value, self.remote, self.reference = name, value, remote, reference

        def score(self, batch):
            return torch.full((len(batch),), self.value)

        def chosen(self, batch):
            return torch.tensor([bool(r) or not self.reference for r in batch.references])
    run.rewards = [Fixed('a', 1.0, True, False), Fixed('b', 2.0, False, True), Fixed('c', 3.0, True, False)]
    image = torch.zeros(1, 2, 2, 3, dtype=torch.uint8)
    batch = RolloutBatch([image] * 2, ['x', 'y'], torch.tensor([0, 1]), [[], [image[0]]], [None, None])
    a, b, c = run._scores(batch)
    assert a.tolist() == [1, 1] and c.tolist() == [3, 3] and b[0].isnan() and b[1] == 2


def test_images_without_a_score_train_nothing(tmp_path):
    for method in ('art', 'nft', 'grpo'):
        run = made(tmp_path / method, method)
        run.rewards[0].function = lambda images, captions, references: [None, *(i ** 2 for i in range(len(images) - 1))]
        run._roll()
        first = run.prompts[0]
        assert first.scores[0].isnan()
        for prompt, state, rows in [item for update in range(run.plan.updates) for item in run._items(update)]:
            label = run._label(prompt, state, rows)
            assert label[1].isfinite().all() and label[3].isfinite().all()
            unscored = (rows == 0) & (prompt.number == 0)
            silent = label[3][:, 2] == 0 if method == 'grpo' else label[3][:, 4] == 0
            assert silent.tolist() == unscored.tolist()


def test_the_kernels_width_is_the_first_rollouts(tmp_path):
    run = made(tmp_path, 'rdm', bandwidth=0.25)
    run._roll()
    first = dict(run.distances)
    distances = [objectives.pair_distances(prompt.images).median() for prompt in run.prompts]
    assert first['latent'] == pytest.approx(float(torch.stack(distances).mean())) and set(first) == {'latent', 'pooled'}
    run._roll()
    assert run.distances == first and run.scalars['rl/distance_latent'] != pytest.approx(first['latent'], rel=1e-6)


def test_the_pooled_view_goes_back_as_its_own_derivative():
    images = torch.randn(2, 3, 20, 5, dtype=torch.float64)
    pooled, back = rl_run.pooled_view(images, lambda x: x)
    assert pooled.shape == (2, 3 * 8 * 5)
    change, step = torch.randn_like(pooled), torch.randn_like(images)
    moved = rl_run.pooled_view(images + step, lambda x: x)[0] - pooled
    torch.testing.assert_close((moved * change).sum(), (back(change) * step).sum())


def test_the_settings_of_a_method_reach_its_labels(tmp_path):
    for method, table, column in (('rdm', {'eta': 0.3}, 3), ('grpo', {'clip_range': 0.3}, 3), ('nft', {'beta': 0.3}, 3),
                                  ('spin', {'beta': 0.3}, 0), ('spin', {'guard': 0.3}, 2)):
        run = made(tmp_path, method, **table)
        assert all(torch.allclose(numbers[:, column], torch.tensor(0.3)) for _, (_, _, _, numbers, _) in run.next_step()), table


def test_some_steps_of_each_image_are_other_ones_for_every_prompt(tmp_path):
    run = made(tmp_path, 'art', train_steps=2)
    run._roll()
    steps = [tuple(state.step for state in prompt.states) for prompt in run.prompts]
    assert all(len(some) == 2 and some == tuple(sorted(set(some))) for some in steps) and len(set(steps)) > 1


def test_grpo_trains_neighbouring_steps_of_the_noisier_half(tmp_path):
    run = made(tmp_path, 'grpo', steps=8)
    windows = []
    for run.rollout in range(20):
        windows.append(run._kept_steps(types.SimpleNamespace(quantiles=[1.0] * 8, number=0)))
    assert {tuple(window) for window in windows} == {(0, 1), (1, 2), (2, 3)}


def test_nft_and_spin_spread_their_levels_over_the_schedule(tmp_path):
    prompt = types.SimpleNamespace(levels=[None] * 10, quantiles=[1.0] * 10, number=5)
    for method, end in (('nft', 6.0), ('spin', 10.0)):
        positions = made(tmp_path / method, method)._positions(prompt)
        assert len(positions) == 4 and all(i * end / 4 <= p < (i + 1) * end / 4 for i, p in enumerate(positions))


def test_a_checkpoint_carries_on_what_the_weights_do_not_hold(tmp_path):
    run = made(tmp_path, 'nft', old_decay_step=0.1)
    train(run, 3)
    run.distances = {'latent': 0.7}
    run.save(tmp_path / 'step3')
    again = made(tmp_path, 'nft', old_decay_step=0.1, net=copy.deepcopy(run.net), resumed_from=tmp_path / 'step3')
    assert (again.rollout, again.trained, again.steps_since_refresh, again.distances) == (3, 3, 3, {'latent': 0.7})
    assert equal(again.old.shadow.values(), run.old.shadow.values())
    assert not equal(again.old.shadow.values(), values(run.net))


def test_a_rollout_that_is_stopped_is_given_up(tmp_path, monkeypatch):
    run = made(tmp_path, 'nft', old_decay_step=0.1)
    train(run, 1)
    before = values(run.net)
    received = iter([False] * 5)
    monkeypatch.setattr('utils.stop_signal.received', lambda: next(received, True))
    with pytest.raises(Interrupted):
        run.next_step()
    # The weights are the trained ones again, for the checkpoint that is saved now.
    assert run.loader.calls == ['mark', 'hold', 'release', 'mark', 'hold'] and run.rollout == 1 and equal(values(run.net), before)
    assert run.net.training


def test_a_reward_that_is_not_ready_makes_rollouts_without_training(tmp_path, capsys):
    run = made(tmp_path, 'nft', old_decay_step=0.1)
    reward = run.rewards[0]
    learned = []
    reward.ready = False
    reward.learn = lambda batch: (learned.append(batch.rollout), setattr(reward, 'ready', len(learned) >= 3))
    lines = train(run, 1)
    # The scores of the third rollout were given before its head was ready.
    assert learned == [0, 1, 2, 3] and lines[0]['rl/rollout'] == 3 and run.trained == 1
    assert 'every reward is ready' in capsys.readouterr().out


class TestPromptLoader:
    class Dataset(torch.utils.data.Dataset):
        dataset_config = {}
        has_references = False

        def set_for_rl(self, name):
            self.marked = name

        def __len__(self):
            return 5

        def __getitem__(self, i):
            return {'latents': torch.full((1, 4, 2, 2), float(i)), 'caption': [f'c{i}'], 'text': torch.ones(1, 2) * i,
                    row_loader.FILES_KEY: [[f'r{i}']], row_loader.NULL_KEY: [{'text': torch.zeros(2)}], row_loader.NAME_KEY: [f'{i}.png']}

        def batch_size_bucket(self, i):
            return (1.0, 64, 32 + i, 1)

        def batch_kind(self, i):
            return 'reference' if i % 2 else 'no_reference'

    def loader(self):
        return source.PromptLoader(self.Dataset(), None, types.SimpleNamespace(rl_row=lambda row: row), num_dataloader_workers=0)

    def test_a_row_comes_with_its_size_its_files_and_its_empty_caption(self):
        loader = self.loader()
        assert loader.dataset.marked == 'rl'
        rows = [next(loader) for _ in range(6)]
        assert [row['name'] for row in rows] == ['0.png', '1.png', '2.png', '3.png', '4.png', '0.png']
        assert rows[3]['size'] == (64, 35, 1) and rows[3]['references'] == ['r3']
        assert [row['edits'] for row in rows[:3]] == [False, True, False]
        batch, null = rows[2]['batch'], rows[2]['null']
        assert batch['caption'] == ['c2'] and null['caption'] == [''] and batch['mask'] is None
        assert batch['text'].tolist() == [[2, 2]] and null['text'].tolist() == [[0, 0]] and null['latents'] is batch['latents']
        assert not {row_loader.FILES_KEY, row_loader.NULL_KEY, row_loader.NAME_KEY} & (set(batch) | set(null))

    def test_a_rollout_that_is_given_up_is_made_again_from_its_first_prompt(self):
        loader = self.loader()
        [next(loader) for _ in range(2)]
        loader.mark()
        given_up = [next(loader)['name'] for _ in range(2)]
        loader.hold()
        state = loader.state_dict()
        loader.release()
        assert state != loader.state_dict()
        resumed = self.loader()
        resumed.load_state_dict(state)
        # Stopped again before anything was pulled, or in the first rollout after the resume.
        assert resumed.state_dict() == state
        resumed.mark()
        assert [next(resumed)['name'] for _ in range(2)] == given_up == ['2.png', '3.png']
        resumed.hold()
        assert resumed.state_dict() == state

    def test_rows_that_were_not_for_the_runs_own_steps_come_again(self):
        loader = self.loader()
        [next(loader) for _ in range(2)]
        place = loader.state_dict()
        loader.mark()
        # Into the third epoch.
        for _ in range(2):
            [next(loader) for _ in range(5)]
            loader.hold()
        loader.go_back()
        assert loader.epoch == 1 and loader.state_dict() == place
        assert [next(loader)['name'] for _ in range(4)] == ['2.png', '3.png', '4.png', '0.png'] and loader.epoch == 2

    def test_an_epoch_ends_when_the_rollout_that_took_its_last_prompt_is_trained(self):
        loader = self.loader()
        loader.mark()
        [next(loader) for _ in range(12)]
        assert loader.epoch == 3
        loader.hold()
        assert loader.epoch == 1 and loader.state_dict()['epoch'] == 1
        # What sync_epoch does with the epochs all ranks show.
        loader.epoch = 1
        loader.release()
        assert loader.epoch == 3 and loader.state_dict()['epoch'] == 3


@pytest.mark.parametrize('method', ['rdm', 'art', 'nft', 'grpo'])
def test_the_images_follow_the_reward_both_ways(tmp_path, method):
    ends = {}
    for reward in ('bright', 'dark'):
        run = made(tmp_path / reward, method, reward)
        lines = train(run, 20 * run.plan.updates)
        assert lines[0]['rl/drift'] < 1e-6
        ends[reward] = lines[-1]['rl/mock_mean']
    assert ends['bright'] + ends['dark'] > 1.02, ends


def test_spin_goes_toward_the_datasets_pictures(tmp_path):
    run = made(tmp_path, 'spin', refresh_every=5)

    def distance():
        return float((torch.cat([prompt.images for prompt in run.prompts_seen]) - 1.5).square().mean())
    items = run._items
    run._items = lambda update: (setattr(run, 'prompts_seen', run.prompts), items(update))[1]
    train(run, 1)
    before = distance()
    train(run, 25)
    assert distance() < 0.9 * before


class Half(Toy):
    """One of two experts."""
    own = (0.6, 1.0)

    def rl_trained_levels(self):
        return self.own


@pytest.mark.parametrize('own', [(0.6, 1.0), (0.0, 0.6)])
@pytest.mark.parametrize('method', ['rdm', 'art', 'nft', 'grpo', 'spin'])
def test_a_model_for_a_part_of_the_noise_levels_is_trained_on_those(tmp_path, monkeypatch, capsys, method, own):
    monkeypatch.setitem(globals(), 'Toy', type('Expert', (Half,), {'own': own}))
    run = made(tmp_path, method, steps=8, rewards=['candor', 'custom'], candor={'probes': 2, 'levels': [0.7, 0.3]})
    assert '0.6' in capsys.readouterr().out
    if method != 'spin':
        assert run.candor.table['levels'] == [0.7 if own[1] == 1 else 0.3]
    for _ in range(3):
        run._roll()
        levels = [state.quantile for prompt in run.prompts for state in prompt.states]
        assert levels and all(own[0] - 1e-6 <= level <= own[1] + 1e-6 for level in levels)
        assert len(run._items(0)) == run.plan.accumulation


def test_candor_gets_levels_of_the_range_when_it_has_none(tmp_path, monkeypatch):
    monkeypatch.setitem(globals(), 'Toy', type('Expert', (Half,), {'own': (0.8, 1.0)}))
    run = made(tmp_path, 'rdm', steps=8, rewards=['candor'], candor={'probes': 2, 'levels': [0.7, 0.3]})
    assert run.candor.table['levels'] == pytest.approx([0.95, 0.9, 0.85])


def test_a_schedule_without_a_step_in_the_range_is_refused(tmp_path, monkeypatch):
    monkeypatch.setitem(globals(), 'Toy', type('Expert', (Half,), {'own': (0.0, 0.1)}))
    with pytest.raises(ValueError, match='raise .rl. steps'):
        made(tmp_path, 'rdm')


def test_the_width_of_the_kernels_is_a_setting_a_resumed_run_may_change(tmp_path):
    widths = []
    for name, keys in (('a', {}), ('b', {'bandwidth': 0.1})):
        run = made(tmp_path / name, 'rdm', resumed_from=tmp_path / 'saved' if widths else None, **keys)
        found = []
        real, rl_run.View = rl_run.View, lambda *args: (found.append(args[2]), real(*args))[1]
        try:
            run._roll()
        finally:
            rl_run.View = real
        widths.append(found[0])
        if name == 'a':
            run.save(tmp_path / 'saved')
    assert widths[1] == pytest.approx(widths[0] / 5)


def test_another_method_starts_its_copy_and_its_counts_afresh(tmp_path, capsys):
    run = made(tmp_path, 'nft', old_decay_step=0.1)
    train(run, 3)
    run.save(tmp_path / 'step3')
    again = made(tmp_path, 'spin', net=copy.deepcopy(run.net), resumed_from=tmp_path / 'step3')
    assert (again.rollout, again.trained, again.steps_since_refresh) == (3, 0, 0)
    assert equal(again.old.shadow.values(), values(run.net)) and "of method = 'nft'" in capsys.readouterr().out


def test_an_rl_run_that_goes_on_from_ordinary_training_holds_on_to_what_it_starts_from(tmp_path):
    """The launch copy is made before a checkpoint is loaded, here into the very network it is a copy of."""
    def resumed(net, folder):
        attach = rl_run.RLRun.attach

        def load_after(run, *args):
            attach(run, *args)
            run.net_loaded = [p.data.copy_(p.data + 1) for p in args[0].module.parameters()] if folder.name == 'sft' else None
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(rl_run.RLRun, 'attach', load_after)
            return made(tmp_path, 'rdm', kl_beta=0.5, net=net, resumed_from=folder)
    (tmp_path / 'sft').mkdir()
    run = resumed(Net(), tmp_path / 'sft')
    start = values(run.net)
    assert equal(run.launch.shadow.values(), start)
    train(run, 2)
    run.save(tmp_path / 'step2')
    assert equal(resumed(Net(), tmp_path / 'step2').launch.shadow.values(), start)


def test_nothing_is_learned_from_a_rollout_that_is_given_up(tmp_path, monkeypatch):
    run = made(tmp_path, 'rdm')
    learned = []
    run.rewards[0].learn = lambda batch: learned.append(batch.rollout)
    look = run._look
    monkeypatch.setattr(run, '_look', lambda prompts: (_ for _ in ()).throw(Interrupted()))
    with pytest.raises(Interrupted):
        run.next_step()
    assert not learned
    monkeypatch.setattr(run, '_look', look)
    run.next_step()
    assert learned == [0]


@pytest.mark.parametrize('remote', [False, True])
def test_a_sigterm_is_noticed_while_images_are_decoded_and_judged(tmp_path, monkeypatch, remote):
    from utils import stop_signal
    run = made(tmp_path, 'art')
    monkeypatch.setattr(stop_signal, 'requested', lambda: stop_signal.received())
    asked = threading.Event()

    def score(batch):
        monkeypatch.setattr(stop_signal, 'received', lambda: True)
        if remote:
            asked.wait(20)
        return torch.zeros(len(batch))
    reward = run.rewards[0]
    reward.remote = remote
    monkeypatch.setattr(reward, 'score', score)
    started = time.monotonic()
    with pytest.raises(Interrupted):
        run.next_step()
    # The request under way is not waited for.
    assert time.monotonic() - started < 10
    asked.set()
    decoded = []
    monkeypatch.setattr(stop_signal, 'received', lambda: len(decoded) > 2)
    monkeypatch.setattr(run, '_make', lambda raw: [run_prompt(run, n) for n in range(4)])
    monkeypatch.setattr(run, '_decode', lambda x, sample: decoded.append(1) or torch.zeros(1, 2, 2, 3).numpy())
    with pytest.raises(Interrupted):
        run.next_step()
    assert len(decoded) == 3


def run_prompt(run, n):
    return types.SimpleNamespace(images=torch.zeros(8, 4, 2, 2), sample=None, references=[], caption='x', name=str(n))


def test_a_sample_folder_that_cannot_be_written_costs_a_warning(tmp_path, capsys):
    run = made(tmp_path, 'art', save_samples_every=1)
    (tmp_path / 'rl_samples').write_text('in the way')
    train(run, 1)
    assert 'the images of rollout 0 are not all saved' in capsys.readouterr().out


def test_the_states_of_a_rollout_are_gone_when_the_next_one_is_made(tmp_path):
    run = made(tmp_path, 'nft')
    items = run.next_step()
    states = [weakref.ref(prompt.states[0].x) for prompt, _, _ in run._items_seen]
    for _ in range(run.plan.accumulation):
        # As the engine does, which never asks for more than it needs, so that the generator is not finished.
        next(items)
    run._items_seen = None
    gc.collect()
    assert states and not any(state() is not None for state in states)


@pytest.mark.parametrize('block_swap', [False, True])
@pytest.mark.parametrize('method', ['rdm', 'art', 'nft', 'grpo', 'spin'])
def test_a_rollout_leaves_nothing_to_the_garbage_collector(tmp_path, monkeypatch, method, block_swap):
    """The collection around its forwards is there for block swap alone."""
    collected = []
    monkeypatch.setattr('utils.rollout.empty_cuda_cache', lambda: collected.append(1))
    run = made(tmp_path, method)
    run.block_swap = block_swap

    def alive():
        return sum(type(o) is torch.Tensor for o in gc.get_objects())
    train(run, run.plan.updates)
    collected.clear()
    gc.collect()
    gc.disable()
    try:
        train(run, 3 * run.plan.updates)
        left = alive()
        gc.collect()
        assert left == alive()
    finally:
        gc.enable()
    assert bool(collected) == block_swap


@pytest.fixture(autouse=True)
def seen_items(monkeypatch):
    real = rl_run.RLRun._items

    def items(self, update):
        self._items_seen = real(self, update)
        return self._items_seen
    monkeypatch.setattr(rl_run.RLRun, '_items', items)


def test_a_prompt_whose_tokens_are_not_found_is_left_out_of_the_models_view(tmp_path, capsys):
    run = made(tmp_path, 'rdm')

    class Tap:
        lost = ()

        def of(self, prompt, seed):
            if prompt.number in self.lost:
                raise Unsupported('odd size')
            return prompt.images.flatten(1), lambda change: change.reshape(prompt.images.shape)
    run.tap = Tap()
    run.tap.lost = (1, 2)
    run._roll()
    assert run.tap is not None and set(run.distances) == {'latent', 'pooled', 'model'}
    assert 'left out for some prompts' in capsys.readouterr().out
    # A later rollout without a single one does not end it either.
    run.tap.lost = range(100)
    run._roll()
    assert run.tap is not None
    run = made(tmp_path, 'rdm')
    run.tap = Tap()
    run.tap.lost = range(100)
    run._roll()
    assert run.tap is None and "features = 'model' ignored" in capsys.readouterr().out


def test_what_the_model_is_said_to_be_good_for(tmp_path, monkeypatch, capsys):
    for own, expected in ((1.0, True), (4.0, False)):
        monkeypatch.setitem(globals(), 'Toy', type('Model', (Toy,), {'preview_defaults': {**BasePipeline.preview_defaults,
                                                                                         'cfg': own}}))
        made(tmp_path, 'rdm', rewards=['candor'], candor={'probes': 2})
        assert ('candor is a weak judge' in capsys.readouterr().out) == expected
    monkeypatch.setitem(globals(), 'Toy', type('Guided', (Toy,), {'cfg': 4.0}))
    made(tmp_path, 'rdm')
    assert 'cfg = 4 puts it back' in capsys.readouterr().out
    made(tmp_path, 'rdm', cfg=4.0)
    assert 'puts it back' not in capsys.readouterr().out


def test_the_models_features_count_as_much_as_they_are_told_to(tmp_path, monkeypatch):
    run = made(tmp_path, 'rdm', features_weight=0.25, bandwidth=0.5)
    run._roll()
    [prompt] = run.prompts[:1]
    prompt.views = {'latent': (prompt.images, None), 'model': (prompt.images, None)}
    run.distances['model'] = 3.0
    seen = []
    monkeypatch.setattr(objectives, 'rdm_direction', lambda images, scores, views: seen.extend(views) or (images, scores))
    run._point([prompt], [prompt.scores], torch.ones(1))
    assert [(view.weight, view.bandwidth) for view in seen] == [(1.0, 0.5 * run.distances['latent']), (0.25, 1.5)]


def test_the_masks_of_a_dataset_are_named_and_left(capsys):
    class Masked(TestPromptLoader.Dataset):
        def __getitem__(self, i):
            return {**super().__getitem__(i), 'mask': torch.ones(1, 8, 8) * (torch.arange(8) < limit)}

    def told():
        loader = source.PromptLoader(Masked(), None, types.SimpleNamespace(rl_row=lambda row: row), num_dataloader_workers=0)
        assert next(loader)['batch']['mask'] is None
        return 'masks of the dataset ignored' in capsys.readouterr().out
    # batch_fill_strategy = 'fill' has a weight for the whole row there.
    limit = 8
    assert not told()
    limit = 5
    assert told()


class TestTextOnTheFly:
    """Captions encoded in the training process: the empty one of a model that keeps the reference images has them too."""

    def rows(self, keeps):
        asked = []

        def encoding(batch):
            asked.append((batch['caption'], batch[row_loader.CONTROL_FILE_KEY]))
            rest = {key: value for key, value in batch.items() if key not in (row_loader.CONTROL_FILE_KEY, row_loader.IS_VIDEO_KEY)}
            return {**rest, 'text': torch.full((1, 2), float(len(asked)))}

        class Dataset(TestPromptLoader.Dataset):
            def __getitem__(self, i):
                row = super().__getitem__(i)
                del row['text'], row[row_loader.NULL_KEY]
                files = [f'r{i}'] if i % 2 else None
                return {**row, row_loader.FILES_KEY: [files or []], row_loader.IS_VIDEO_KEY: [False], row_loader.CONTROL_FILE_KEY: [files]}
        model = types.SimpleNamespace(rl_row=lambda row: row, keeps_references_on_caption_dropout=keeps)
        loader = source.PromptLoader(Dataset(), None, model, text_encoding=encoding, num_dataloader_workers=0)
        rows = [next(loader) for _ in range(4)]
        assert all(row['null']['caption'] == [''] and not torch.equal(row['null']['text'], row['batch']['text']) for row in rows)
        return [files for caption, files in asked if caption == ['']]

    def test_the_empty_caption_is_encoded_once(self):
        assert self.rows(False) == [[None]]

    def test_the_empty_caption_is_encoded_with_the_pictures_of_each_row(self):
        assert self.rows(True) == [[None], [['r1']], [['r3']]]
