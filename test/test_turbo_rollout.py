"""utils/turbo/run.py in one process with a network of a few thousand numbers on 4 x 4 latents: what each method trains, against
the same thing worked out by hand. test_turbo_run.py has whole runs of train.py."""

import contextlib
import gc
import json
import types

import pytest
import safetensors.torch
import torch
from torch import nn
import torch.nn.functional as F

from models.base import BasePipeline
from test.turbo_fixtures import configured, made, step, without_networks
from utils.preview import Interrupted
from utils.turbo import mixture
from utils.turbo.run import ALARM_AFTER, SPREAD_UPDATES

ROWS = 3
SHIFT = 3.0


@pytest.fixture(autouse=True)
def one_process(monkeypatch):
    without_networks(monkeypatch)
    monkeypatch.setattr('utils.common.is_main_process', lambda: True)


class Toy(BasePipeline):
    name = 'toy'
    teacher_denoiser_attrs = ('net',)
    turbo_head = ('out', 'modulation')
    preview_defaults = {'cfg': 3.0, 'shift': SHIFT}
    levels = (0, 1)

    def __init__(self, net=None, **model_config):
        self.model_config = model_config
        self.net = net or Net()
        self.loss_scaler = None

    def prepare_inputs(self, batch, timestep_quantile=None):
        x0 = batch['latents'].float()
        noise = torch.randn_like(x0)
        t = torch.full((len(x0), 1, 1, 1), float(timestep_quantile))
        guidance = torch.full((len(x0), 1), float(self.model_config.get('guidance', 1.0)))
        return ((1 - t) * x0 + t * noise, t, batch['text'], guidance), (noise - x0, torch.tensor([]))

    def rl_trained_levels(self):
        return self.levels

    def turbo_vae(self, device):
        return None


class Net(nn.Module):
    """[B, 4, 4, 4] as four tokens of 2 x 2 pixels."""

    def __init__(self, width=24, seed=0):
        super().__init__()
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.into = nn.Linear(16, width)
            self.condition = nn.Linear(4, 6)
            self.middle = nn.Linear(width, width)
            self.modulation = nn.Linear(6, 2 * width)
            self.out = nn.Linear(width, 16)

    def forward(self, features):
        x, t, text, guidance = features
        b = len(x)
        tokens = x.reshape(b, 4, 2, 2, 2, 2).permute(0, 2, 4, 1, 3, 5).reshape(b, 4, 16)
        condition = self.condition(torch.cat([t.flatten(1), text, 0.1 * guidance], 1)).tanh()
        shift, scale = self.modulation(condition)[:, None].chunk(2, -1)
        h = self.into(tokens)
        h = (h + self.middle(h.tanh())) * (1 + scale) + shift
        return self.out(h.tanh() + h).reshape(b, 2, 2, 4, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(b, 4, 4, 4)


def batch(n, rows=ROWS, edits=False, size=(32, 32, 1), mask=None):
    draw = torch.Generator().manual_seed(1000 + n)
    clean = 0.4 * torch.randn(rows, 4, 4, 4, generator=draw) + 0.7
    text = torch.rand(rows, 2, generator=draw)
    here = {'latents': clean, 'text': text, 'mask': mask}
    return {'batch': here, 'null': {**here, 'text': torch.zeros(rows, 2)}, 'size': size, 'references': [()] * rows,
            'names': [f'{n}_{i}.png' for i in range(rows)], 'edits': edits}


def run_of(tmp_path, method, pipe=None, make=batch, **settings):
    pipe = pipe or Toy()
    return made(tmp_path, pipe, pipe.net, make, method, layers=[pipe.net], rows=ROWS, **settings)


def ask(net, x, s, text, guidance=1.0, weights=None):
    """The prediction with the net's own weights, or these."""
    features = x, torch.full((len(x), 1, 1, 1), float(s)), text, torch.full((len(x), 1), float(guidance))
    return net(features) if weights is None else torch.func.functional_call(net, weights, (features,))


def copy_of(net):
    return {key: p.detach().clone() for key, p in net.state_dict().items()}


@contextlib.contextmanager
def with_weights(net, state):
    before = copy_of(net)
    net.load_state_dict(state)
    yield
    net.load_state_dict(before)


def gradients_of(net, loss):
    names, params = zip(*((name, p) for name, p in net.named_parameters() if p.requires_grad))
    return dict(zip(names, torch.autograd.grad(loss, params, allow_unused=True)))


def assert_same_gradients(found, expected):
    assert any(g is not None and g.abs().sum() > 0 for g in expected.values())
    size = max(float(g.abs().max()) for g in expected.values() if g is not None)
    for name, gradient in expected.items():
        if gradient is None:
            assert name not in found or not found[name].any()
        else:
            torch.testing.assert_close(found[name], gradient, atol=2e-4 * size, rtol=1e-3, msg=lambda m, name=name: f'{name}: {m}')


def shares_of(run):
    return [SHIFT * p / (1 + (SHIFT - 1) * p) for p in (1 - i / run.table['steps'] for i in range(run.table['steps']))]


def sampled(net, noise, text, shares, last, sampler='euler', fresh=None):
    """(the state at step `last`, the picture predicted there), as any flow sampler makes it."""
    x = noise
    for i, s in enumerate(shares[:last + 1]):
        x0 = x - s * ask(net, x, s, text)
        if i == last:
            return x, x0
        after = shares[i + 1]
        n = fresh[i] if sampler == 'lcm' else (x - (1 - s) * x0) / s
        x = (1 - after) * x0 + after * n


# dmd


@pytest.mark.parametrize('sampler', ['euler', 'lcm'])
@pytest.mark.parametrize('normalize', ['joint', 'separate'])
def test_dmd_moves_the_picture_by_the_two_scores_and_the_guidance(tmp_path, normalize, sampler):
    pipe = Toy()
    run = run_of(tmp_path, 'dmd', pipe, normalize=normalize, sampler=sampler, steps=3)
    net, launch = pipe.net, copy_of(pipe.net)
    step(run)
    assert any(not torch.equal(value, launch[key]) for key, value in copy_of(net).items())
    seen = {assert_dmd_step(run, net, launch, normalize, sampler) for _ in range(3)}
    assert seen == {0, 1, 2}


def assert_dmd_step(run, net, launch, normalize, sampler):
    student = copy_of(net)
    items, loss, found, _ = step(run)
    with run.twin.in_place():
        fake = copy_of(net)
    assert any(not torch.equal(fake[key], launch[key]) and not torch.equal(fake[key], student[key]) for key in launch)

    shares, total, value = shares_of(run), 0.0, 0.0
    with with_weights(net, student):
        for item in items:
            rows, text = item.rows, item.rows.denoiser.batches['cond']['text']
            empty = torch.zeros_like(text)
            fresh = [rows.noise('step', i) for i in range(3)]
            with torch.no_grad():
                x, before = sampled(net, rows.noise('start'), text, shares, rows.step, sampler, fresh)
            torch.testing.assert_close(item.x, x)
            assert item.quantile == pytest.approx(shares[rows.step])
            x0 = x - shares[rows.step] * ask(net, x, shares[rows.step], text)
            s, noise = rows.match_share, rows.noise('match')
            state = (1 - s) * before + s * noise
            with torch.no_grad():
                teacher = state - s * ask(net, state, s, text, weights=launch)
                # Its guidance at a level of its own, below that of the step.
                place = 0.02 + (min(rows.schedule.position(shares[rows.step]), 0.98) - 0.02) * rows.draw('guide')
                g = SHIFT * place / (1 + (SHIFT - 1) * place)
                assert g < shares[rows.step] + 1e-6
                there = (1 - g) * before + g * rows.noise('guide')
                conditional = there - g * ask(net, there, g, text, weights=launch)
                pull = 2.0 * (conditional - (there - g * ask(net, there, g, empty, weights=launch)))
                match = teacher - (state - s * ask(net, state, s, text, weights=fake))

            def size(t):
                return t.abs().mean((1, 2, 3), keepdim=True)
            if normalize == 'joint':
                way = (match + pull) / size(before - teacher - pull)
            else:
                way = match / size(before - teacher) + pull / size(before - conditional)
            total = total + 0.5 * ((x0 - before - way) ** 2).mean() / len(items)
            value += float(0.5 * (way ** 2).mean()) / len(items)
        expected = gradients_of(net, total)
    assert loss == pytest.approx(value, rel=1e-3)
    assert_same_gradients(found, expected)
    return items[0].rows.step


def test_dmd_with_one_level_for_both_parts(tmp_path):
    run = run_of(tmp_path, 'dmd', schedule='shared')
    items = step(run)[0]
    asked = []
    rows = items[0].rows
    run._one = lambda features, *command: asked.append(float(features[1][0])) or rows.denoiser.pack(torch.zeros(rows.shape))
    run._ask_teacher(rows)
    # One question with the caption and one without.
    assert len(asked) == 2 and len(set(asked)) == 1 and asked[0] == pytest.approx(rows.match_share)


def test_the_auxiliary_network_learns_the_pictures_of_the_few_step_model(tmp_path, monkeypatch):
    pipe = Toy()
    run = run_of(tmp_path, 'dmd', pipe, fake_updates=2, fake_warmup=3, fake_lr_ratio=0.5)
    net, launch, seen = pipe.net, copy_of(pipe.net), []
    made_items = run._fake_item
    monkeypatch.setattr(run, '_fake_item', lambda rows: seen.append((rows, made_items(rows))) or seen[-1][1])
    trained = run.engine.train_batch

    def train_batch(iterator):
        assert run.twin.active and run.loss_fn.on_fake
        assert run.engine.optimizer.param_groups[0]['lr'] == pytest.approx(0.5e-3)
        before = copy_of(net)
        loss = trained(iterator)
        after = copy_of(net)
        # What an optimizer step on their mean square error does.
        with with_weights(net, before):
            total = sum(F.mse_loss(ask(net, item.x, item.quantile, rows.denoiser.batches['cond']['text']),
                                   rows.noise('fake') - rows.x0) for rows, item in seen[-2:]) / 2
            expected = gradients_of(net, total)
        assert loss == pytest.approx(float(total), rel=1e-4)
        assert_same_gradients({key: (before[key] - after[key]) / 0.5e-3 for key in before}, expected)
        return loss
    monkeypatch.setattr(run.engine, 'train_batch', train_batch)
    items = run.next_step()
    # A warm-up of 3 steps and the two of this step, for which the dataset starts again.
    assert len(run.engine.losses) == 5 and run.warmed == 3 and run.count == 6 + run.plan.pulled
    assert run.loader.given == run.plan.pulled and run.loader.calls.count('go_back') == 1
    assert all(torch.equal(p, launch[key]) for key, p in net.state_dict().items())
    levels = [item.quantile for _, item in seen]
    assert len(set(levels)) == len(levels) == 10
    for rows, item in seen:
        s = item.quantile
        torch.testing.assert_close(item.x, (1 - s) * rows.x0 + s * rows.noise('fake'), atol=1e-5, rtol=1e-4)
    assert not run.loss_fn.on_fake and run.engine.optimizer is run.optimizer and len(list(items)) == 2


def test_every_step_is_trained_as_often_as_the_others(tmp_path):
    run = run_of(tmp_path, 'dmd', steps=4, fake_warmup=0)
    steps = [run._start_step(turn, [0, 1, 2, 3]) for turn in range(16)]
    assert all(sorted(steps[i:i + 4]) == [0, 1, 2, 3] for i in range(0, 16, 4)) and steps[:4] != steps[4:8] != steps[8:12]


def test_the_auxiliary_network_sees_the_sampling_step_the_model_is_trained_on(tmp_path, monkeypatch):
    run = run_of(tmp_path, 'dmd', steps=4, fake_updates=3, fake_warmup=6)
    seen, made_items = [], run._fake_item
    monkeypatch.setattr(run, '_fake_item', lambda rows: seen.append(rows.step) or made_items(rows))
    trained = []
    for update in range(8):
        items = step(run)[0]
        if not update:
            # Before the first update it has to know all of them: 6 steps of 2 micro batches.
            assert len(seen) == 12 + 6 and all(seen[:12].count(i) == 3 for i in range(4))
            del seen[:12]
        assert len(seen) == 6 and len(items) == 2 and {item.rows.step for item in items} == set(seen)
        trained.append(seen[0])
        seen.clear()
    assert sorted(trained[:4]) == sorted(trained[4:]) == [0, 1, 2, 3]
    # Two GPUs wait for each other: they need as many forwards.
    run.replicas = 2
    picked = []
    monkeypatch.setattr(run, '_span', lambda rows: ([0, 1, 2, 3], 0.0, 1.0))
    for numbers in ((8, 10), (9, 11)):
        batches = [types.SimpleNamespace(number=n, rollout=lambda run, last, first: (None, None, None)) for n in numbers]
        run._roll_out(batches)
        picked.append([rows.step for rows in batches])
    assert picked[0] == picked[1]


@pytest.mark.parametrize('end', [1.5, 0.6])
def test_pictures_that_spread_more_and_more_or_less_and_less_are_told_once(tmp_path, capsys, end):
    run = run_of(tmp_path, 'dmd')

    def updates(spread, count, step=0):
        for _ in range(count):
            run._watch_spread(step, spread)
        return capsys.readouterr().out.count('running away')
    assert updates(1.0, ALARM_AFTER) == 0
    # One odd batch is no alarm, nor is another step, which has its own usual spread.
    assert updates(4.0, 1) + updates(0.98, ALARM_AFTER) + updates(end, 2 * ALARM_AFTER, step=1) == 0
    for _ in range(ALARM_AFTER):
        run._watch_spread(0, end)
    out = capsys.readouterr().out
    assert out.count('running away') == 1 and 'images of step 1 ' in out
    assert updates(end, 3 * ALARM_AFTER) == 0
    # It gets worse, and after it was well again it goes wrong a second time.
    assert updates(end ** 2, ALARM_AFTER) == 1
    assert updates(1.0, 2 * ALARM_AFTER) == 0 and updates(end, ALARM_AFTER) == 1


def test_the_log_shows_the_pictures_of_each_step(tmp_path):
    run = run_of(tmp_path, 'dmd', steps=2, fake_warmup=0)
    seen = {}
    for _ in range(2):
        items, _, _, scalars = step(run)
        number = items[0].rows.step + 1
        assert scalars['turbo/x0_std'] == scalars[f'turbo/x0_std_step{number}'] and f'turbo/x0_mean_step{number}' in scalars
        assert f'turbo/x0_std_step{3 - number}' not in scalars
        seen[number] = scalars
    assert set(seen) == {1, 2}


# piflow


def test_piflow_learns_the_teachers_mean_velocity_on_the_way_of_each_step(tmp_path):
    pipe = Toy()
    run = run_of(tmp_path, 'piflow', pipe, steps=3, states=2)
    net, launch = pipe.net, copy_of(pipe.net)
    step(run)
    student = copy_of(net)
    items, loss, found, _ = step(run)
    shares = shares_of(run)
    assert len(items) == run.plan.accumulation == 6
    with with_weights(net, student):
        total = 0.0
        for item in items:
            rows, text = item.rows, item.rows.denoiser.batches['cond']['text']
            number = shares.index(min(shares, key=lambda s: abs(s - item.quantile)))
            s, end = shares[number], (*shares, 0.0)[number + 1]
            with torch.no_grad():
                x, x0 = sampled(net, rows.noise('start'), text, shares, number)
            torch.testing.assert_close(item.x, x)
            velocity, places = 0.0, []
            for i in range(2):
                share = s + (end - s) * (i + rows.draw('query', number, i)) / 2
                places.append(share)
                state = (1 - share) * x0 + share * (x - (1 - s) * x0) / s
                with torch.no_grad():
                    plain, empty = (ask(net, state, share, words, weights=launch) for words in (text, torch.zeros_like(text)))
                    velocity = velocity + (empty + 3.0 * (plain - empty)) / 2
            assert s >= places[0] >= (s + end) / 2 >= places[1] >= end
            total = total + F.mse_loss(ask(net, x, s, text), velocity) / len(items)
        expected = gradients_of(net, total)
    assert loss == pytest.approx(float(total), rel=1e-3)
    assert_same_gradients(found, expected)


def test_repulsion_of_an_embedded_guidance_goes_past_the_guided_velocity(tmp_path):
    class Embedded(Toy):
        preview_defaults = {'cfg': 1.0, 'shift': SHIFT, 'guidance': 4.0}
        preview_unused = ()
    pipe = Embedded(guidance=1.0)
    run = run_of(tmp_path, 'piflow', pipe, repulsion=0.5, states=1)
    net, launch = pipe.net, copy_of(pipe.net)
    items = step(run)[0]
    item = items[0]
    rows, text = item.rows, item.rows.denoiser.batches['cond']['text']
    # The few-step model is asked with the guidance it is made for.
    assert float(rows.features(item.x, 0.5)[3][0]) == 4.0
    velocity = item.label[1]
    with torch.no_grad(), with_weights(net, launch):
        x0 = item.x - ask(net, item.x, 1.0, text, 4.0)
        share = 1 + (shares_of(run)[1] - 1) * rows.draw('query', 0, 0)
        state = (1 - share) * x0 + share * item.x
        guided, plain = ask(net, state, share, text, 4.0), ask(net, state, share, text, 1.0)
    torch.testing.assert_close(velocity, guided + (guided - plain), atol=1e-4, rtol=1e-3)


# pfm


@pytest.mark.parametrize('baking', [None, 1.0])
def test_pfm_compares_the_picture_of_one_step(tmp_path, baking):
    pipe = Toy()
    run = run_of(tmp_path, 'pfm', pipe, noise_shift=5.0, caption_dropout=0.0, **({} if baking is None else {'cfg_baking': baking}))
    net, scale = pipe.net, baking or 2.0
    assert run.launch is None and run.twin is None and run.table['sampler'] == 'lcm'
    step(run)
    student = copy_of(net)
    items, loss, found, _ = step(run)
    with with_weights(net, student):
        total, places = 0.0, []
        for item in items:
            rows, text, s = item.rows, item.rows.denoiser.batches['cond']['text'], item.quantile
            places.append(s / (5 - 4 * s))
            clean = rows.denoiser.batches['cond']['latents']
            x = (1 - s) * clean + s * rows.noise('state')
            torch.testing.assert_close(item.x, x)
            y = ask(net, x, s, text)
            with torch.no_grad():
                empty = ask(net, x, s, torch.zeros_like(text))
            # y is the guided prediction, and what it stands for without the guidance is compared.
            total = total + F.mse_loss(x - s * (empty + (y - empty) / scale), clean) / len(items)
        expected = gradients_of(net, total)
    assert sorted(int(2 * place) for place in places) == [0, 1]
    assert loss == pytest.approx(float(total), rel=1e-3)
    assert_same_gradients(found, expected)


def test_latents_that_spread_more_than_the_datasets_are_told_once(tmp_path, capsys):
    run = run_of(tmp_path, 'pfm')

    def updates(spread, count):
        for _ in range(count):
            run.loss_fn.note('x0_spread', 2 * spread, 2)
            assert run.after_step()['turbo/x0_spread'] == pytest.approx(spread)
    updates(1.1, SPREAD_UPDATES)
    updates(1.5, 5)
    assert 'drift' not in capsys.readouterr().out
    updates(1.5, SPREAD_UPDATES)
    assert capsys.readouterr().out.count('they drift') == 1


def test_pfm_weights_and_dropped_captions(tmp_path):
    run = run_of(tmp_path, 'pfm', sigma_weight='inverse', caption_dropout=1.0)
    for features, label in run.next_step():
        # Without a caption the network is trained as it is: there is nothing to guide with.
        assert not features[2].any() and not label[3].numel() and float(label[4][5]) == 1.0
        y = torch.randn(ROWS, 4, 4, 4, requires_grad=True)
        s = float(features[1][0, 0, 0, 0])
        loss = run.loss_fn(y, label)
        expected = ((features[0] - s * y - label[2]) ** 2).mean() / max(s, 0.05)
        assert float(loss) == pytest.approx(float(expected), rel=1e-3)
        assert float((torch.autograd.grad(loss, y)[0] - torch.autograd.grad(expected, y)[0]).abs().max()) < 1e-6


def test_edits_have_a_baking_of_their_own(tmp_path):
    run = run_of(tmp_path, 'pfm', make=lambda n: batch(n, edits=n % 2 == 1), edit_cfg_baking=1.5, caption_dropout=0.0)
    bakes = [round(1 / float(label[4][5]), 3) for _, label in run.next_step()]
    assert bakes == [2.0, 1.5]


# gmflow


def mixed_run(tmp_path, pipe=None, **settings):
    pipe = pipe or Toy()
    return run_of(tmp_path, 'piflow', pipe, policy='gmflow',
                  **{'components': 3, 'policy_dropout': 0.0, 'policy_substeps': 32, 'final_step_scale': 1.0, **settings}), pipe


@pytest.mark.parametrize('named', ['folder', 'file'])
def test_a_mixture_goes_on_from_the_one_beside_an_adapter(tmp_path, named, capsys):
    run, _ = mixed_run(tmp_path)
    step(run)
    trained = {key: value.detach().clone() for key, value in run.head.tensors().items()}
    folder = tmp_path / 'step1'
    folder.mkdir()
    adapter = folder / 'adapter_model.safetensors'
    safetensors.torch.save_file({'x': torch.zeros(1)}, adapter)
    start = {'seed': 0, 'components': 3}

    def installed(**table):
        return mixture.install(Toy(), {**start, **table}, str(folder if named == 'folder' else adapter)).tensors()
    fresh = installed()
    assert any(not torch.equal(fresh[key], trained[key]) for key in trained)
    safetensors.torch.save_file(trained, folder / mixture.FILE, metadata={'turbo': json.dumps({'components': 3})})
    found = installed()
    assert found.keys() == trained.keys()
    for key, p in found.items():
        assert torch.equal(p, trained[key]) and p.requires_grad
    assert 'goes on from' in capsys.readouterr().out
    with pytest.raises(ValueError, match='it has 3 components for each pixel, this run 4'):
        installed(components=4)


def test_the_mixture_is_trained_toward_the_teacher_along_its_own_way(tmp_path):
    run, pipe = mixed_run(tmp_path, steps=2, states=2)
    net, head = pipe.net, run.head
    launch = copy_of(net)
    step(run)
    student = copy_of(net)
    assert all(torch.equal(launch[key], student[key]) for key in launch if '.original.' in key)
    items, loss, found, scalars = step(run)
    assert head.mode == 'plain' and set(found) >= {'turbo_head.means.weight', 'turbo_head.logweights.weight',
                                                   'turbo_head.logstds.0.weight', 'turbo_head.logstds.1.bias'}
    shares = shares_of(run)
    with with_weights(net, student):
        total, lengths = 0.0, []
        for item in items:
            rows, text = item.rows, item.rows.denoiser.batches['cond']['text']
            _, x, numbers, states_shares, states, targets, *_ = item.label
            head.mode = 'mixture'
            raw = ask(net, x, item.quantile, text)
            policy = mixture.policy_of(raw, x, rows.schedule.levels[shares.index(min(shares, key=lambda s: abs(s - item.quantile)))],
                                       lambda y: y, 3, 1)
            lengths.append(float(numbers[4]))
            for way, z, target in zip(states_shares.tolist(), states, targets):
                # On the way the policy goes from the start of the step.
                far = policy.follow(x, torch.linspace(item.quantile, way[0], 200).tolist())
                assert (far - z).abs().max() < 0.05
                head.mode = 'original'
                with torch.no_grad():
                    plain, empty = (ask(net, z, way[0], words, weights=launch) for words in (text, torch.zeros_like(text)))
                torch.testing.assert_close(target, empty + 3.0 * (plain - empty), atol=1e-4, rtol=1e-3)
                assert way[0] <= item.quantile + 1e-6 and way[-1] >= -1e-9 and len(way) == 4
                # Three of the 32 parts the way from noise to picture is divided into.
                start, stop = (share / (SHIFT - (SHIFT - 1) * share) for share in (way[0], way[-1]))
                assert start - stop == pytest.approx(3 / 32, abs=1e-5)
                ahead = policy.follow(z, way)
                total = total + lengths[-1] * F.mse_loss((z - ahead) / (way[0] - way[-1]), target) / 2 / len(items)
        head.mode = 'mixture'
        expected = {p.original_name: g for (_, p), g in zip(
            [(n, p) for n, p in net.named_parameters() if p.requires_grad],
            torch.autograd.grad(total, [p for p in net.parameters() if p.requires_grad], allow_unused=True))}
        head.mode = 'plain'
    assert sum(lengths) / len(lengths) == pytest.approx(1.0)
    assert loss == pytest.approx(float(total), rel=1e-3)
    assert_same_gradients(found, expected)
    assert scalars['turbo/teacher_gap'] > 0


def test_the_last_step_of_a_mixture_may_be_shorter(tmp_path):
    run, _ = mixed_run(tmp_path, steps=4, final_step_scale=0.5)
    items = step(run)[0]
    places = [p for p in mixture.positions_of(items[0].rows.schedule)]
    assert places == pytest.approx([1, 5 / 7, 3 / 7, 1 / 7, 0], abs=1e-5)
    weights = sorted(float(item.label[2][4]) for item in items)
    assert weights == pytest.approx([4 / 7] * 2 + [8 / 7] * 6, abs=1e-5)


def test_a_mixture_starts_at_the_first_of_the_noise_levels_given(tmp_path):
    run, _ = mixed_run(tmp_path, sigmas=[0.9, 0.5])
    items = step(run)[0]
    for item in items:
        shares = item.label[3]
        assert shares.max() <= 0.9 + 1e-6
        assert float(item.label[2][5]) == 1
    x = next(item.x for item in items if item.quantile == pytest.approx(0.9))
    start = items[0].rows.schedule
    path = start.share(mixture.positions_of(start)[0])
    assert path == pytest.approx(0.9) and x.isfinite().all()


def test_another_order_of_the_channels_is_refused(tmp_path):
    class Wrong(Toy):
        turbo_head_pixels_first = True
    run, _ = mixed_run(tmp_path, Wrong())
    with pytest.raises(ValueError, match='another order'):
        run.next_step()


def test_training_brings_the_mixture_to_the_teacher(tmp_path):
    run, pipe = mixed_run(tmp_path, lr=4e-3, optimizer=torch.optim.Adam, cfg=1.0)
    gaps = [step(run)[3]['turbo/teacher_gap'] for _ in range(120)]
    assert sum(gaps[-10:]) < 0.75 * sum(gaps[:10])


@pytest.mark.parametrize('temperature, meant', [(None, 0.1), (0.6, 0.6), (1.0, 1.0)])
def test_the_previews_of_a_mixture_follow_it(tmp_path, temperature, meant):
    """sample_mixture, against the policy followed in many small steps."""
    from utils.turbo.config import turbo_settings
    from utils.turbo.schedule import sample_for
    run, pipe = mixed_run(tmp_path, steps=2, policy_temperature=temperature)
    step(run)
    item, net = batch(0, rows=1), pipe.net
    sample = sample_for({**turbo_settings(pipe, run.table, False), 'seed': 5, 'policy_substeps': 2000}, (32, 32, 1))
    sample.batches = {'cond': item['batch'], 'uncond': item['null']}
    noise = torch.randn((1, 4, 4, 4), generator=torch.Generator().manual_seed(5))
    with torch.no_grad(), mixture.mode(pipe, 'mixture'):
        found = pipe.preview_sample(sample, lambda features, *_: net(features))
        x, (first, second) = noise, shares_of(run)
        for s, end in ((first, second), (second, 0.0)):
            level = run.schedules[((32, 32, 1), False)].levels[0 if s == first else 1]
            policy = mixture.policy_of(ask(net, x, s, item['batch']['text']), x, level, lambda y: y, 3, 1)
            if end:
                policy = policy.cooled(meant)
            x = policy.follow(x, torch.linspace(s, end, 4001).tolist())
    torch.testing.assert_close(found, x, atol=5e-3, rtol=5e-3)


# All of them


METHODS = {'dmd': {'fake_updates': 1, 'fake_warmup': 2}, 'pfm': {}, 'piflow': {}, 'gmflow': {'policy': 'gmflow', 'components': 2, 'final_step_scale': 1.0}}


def method_run(tmp_path, name, **settings):
    return run_of(tmp_path, 'piflow' if name == 'gmflow' else name, optimizer=torch.optim.Adam, **METHODS[name], **settings)


@pytest.mark.parametrize('method', METHODS)
def test_a_resumed_run_goes_on_to_the_very_same_weights(tmp_path, method):
    whole = method_run(tmp_path, method)
    lines = [step(whole)[1] for _ in range(4)]
    half = method_run(tmp_path, method)
    # The backward of the mixture adds up in an order that depends on where the memory is.
    close = {'atol': 2e-4, 'rtol': 2e-4} if method == 'gmflow' else {'atol': 0, 'rtol': 0}
    torch.testing.assert_close([step(half)[1] for _ in range(2)], lines[:2], **close)
    folder = tmp_path / 'checkpoint'
    half.save(folder)
    # DeepSpeed's part.
    weights, optimizer = copy_of(half.net), half.engine.optimizer.state_dict()
    pipe = Toy()
    config = configured('piflow' if method == 'gmflow' else method, **METHODS[method])
    again = made(tmp_path, pipe, pipe.net, batch, None, layers=[pipe.net], rows=ROWS, config=config, optimizer=torch.optim.Adam)
    pipe.net.load_state_dict(weights)
    again.engine.optimizer.load_state_dict(optimizer)
    again.start(again.loader, tmp_path, resumed_from=folder)
    again.loader.given = half.loader.given
    assert again.updates == 2 and again.count == half.count
    torch.testing.assert_close([step(again)[1] for _ in range(2)], lines[2:], **close)
    torch.testing.assert_close(list(pipe.net.parameters()), list(whole.net.parameters()), **close)


def tensors_alive():
    return sum(type(o) is torch.Tensor for o in gc.get_objects())


@pytest.mark.parametrize('method', METHODS)
def test_the_tensors_of_a_step_go_without_the_garbage_collector(tmp_path, monkeypatch, method):
    """The collection around the forwards of a rollout is left out without block swap: nothing may need it."""
    collected = []
    monkeypatch.setattr('utils.rollout.empty_cuda_cache', lambda: collected.append(1))
    run = method_run(tmp_path, method)
    step(run)
    gc.collect()
    gc.disable()
    try:
        alive = []
        for _ in range(4):
            step(run)
            alive.append(tensors_alive())
        gc.collect()
        assert alive == [tensors_alive()] * 4
    finally:
        gc.enable()
    assert not collected


def test_tensors_in_a_circle_are_seen_by_the_count():
    gc.collect()
    gc.disable()
    try:
        before = tensors_alive()
        circle = [torch.zeros(1)]
        circle.append(circle)
        del circle
        assert tensors_alive() == before + 1
    finally:
        gc.enable()
        gc.collect()


@pytest.mark.parametrize('method, passes', [('dmd', 3), ('pfm', 1), ('piflow', 2), ('gmflow', 2)])
def test_block_swap_keeps_the_room_it_needs_around_a_rollout(tmp_path, monkeypatch, method, passes):
    collected = []
    monkeypatch.setattr('utils.rollout.empty_cuda_cache', lambda: collected.append(1))
    run = method_run(tmp_path, method)
    step(run)
    run.block_swap = True
    step(run)
    assert len(collected) == 2 * passes


def test_sigterm_in_the_middle_of_a_dmd_step_trains_the_auxiliary_network_once(tmp_path, monkeypatch):
    whole = method_run(tmp_path, 'dmd')
    lines = [step(whole)[1] for _ in range(2)]
    run = method_run(tmp_path, 'dmd')
    assert step(run)[1] == lines[0]
    trained = len(run.engine.losses)
    asked = run._ask_fake
    monkeypatch.setattr(run, '_ask_fake', lambda rows: (_ for _ in ()).throw(Interrupted()))
    with pytest.raises(Interrupted):
        run.next_step()
    assert run.fake_done and len(run.engine.losses) == trained + 1 and not run.twin.active and not run.loss_fn.on_fake
    count = run.count
    run.save(tmp_path / 'checkpoint')
    assert torch.load(tmp_path / 'checkpoint/turbo_stage_00.pt', weights_only=True)['fake_done']
    # The same rows again.
    run.loader.given -= run.plan.pulled
    monkeypatch.setattr(run, '_ask_fake', asked)
    assert step(run)[1] == lines[1] and len(run.engine.losses) == trained + 1 and run.count == count + run.plan.pulled
    for one, other in zip(whole.net.parameters(), run.net.parameters()):
        assert torch.equal(one, other)


@pytest.mark.parametrize('method', METHODS)
def test_two_replicas_train_what_one_does_with_twice_the_accumulation(tmp_path, method):
    """The numbers of the micro batches, and with them their noise, do not depend on the number of GPUs."""
    alone = method_run(tmp_path, method)
    labels = [label for _, label in alone.next_step()]
    config = configured('piflow' if method == 'gmflow' else method, **METHODS[method])
    pulled = alone.plan.pulled // 2
    several = []
    for replica in range(2):
        pipe = Toy()
        # Each takes every second batch of the dataset.
        run = made(tmp_path, pipe, pipe.net, lambda n, replica=replica: batch(2 * n + replica), None, layers=[pipe.net], rows=ROWS,
                   config={**config, 'gradient_accumulation_steps': 1}, optimizer=torch.optim.Adam)
        run.replica, run.replicas = replica, 2
        # What it knows of the few-step model's pictures would differ.
        run.warmed = alone.warmed
        assert run.plan.pulled == pulled or method == 'dmd'
        several.append(run)
    if method == 'dmd':
        assert [run._rows(run._pull(2))[1].number for run in several] == [2, 3]
        return
    found = [[label for _, label in run.next_step()] for run in several]
    mixed = [label for pair in zip(*found) for label in pair] if method == 'pfm' else [label for part in found for label in part]
    assert len(mixed) == len(labels)
    for one, other in zip(mixed, labels):
        for a, b in zip(one, other):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize('method', METHODS)
def test_a_model_of_the_low_noise_levels_starts_from_noised_pictures(tmp_path, method, capsys):
    """One of Wan 2.2's two models."""
    class Low(Toy):
        levels = (0, 0.8)
    pipe = Low()
    run = made(tmp_path, pipe, pipe.net, batch, 'piflow' if method == 'gmflow' else method, layers=[pipe.net], rows=ROWS, steps=4,
               **METHODS[method])
    assert 'step(s) 3, 4 of 4' in capsys.readouterr().out
    low = 0.75
    items = step(run)[0]
    shares = shares_of(run)
    assert shares == pytest.approx([1, 0.9, 0.75, 0.5]) and all(item.quantile <= 0.8 for item in items)
    if method != 'pfm':
        assert {round(item.quantile, 3) for item in items} <= {0.75, 0.5}
        if method == 'dmd':
            # One of the steps in each update.
            items = [*items, *step(run)[0]]
        start = next(item for item in items if item.quantile == pytest.approx(low))
        torch.testing.assert_close(start.x, (1 - low) * start.rows.clean() + low * start.rows.noise('start'))


def test_a_model_without_any_of_the_steps_is_refused(tmp_path):
    class High(Toy):
        levels = (0.95, 0.99)
    with pytest.raises(ValueError, match='none of the 2 steps'):
        run_of(tmp_path, 'piflow', High())


@pytest.mark.parametrize('method', METHODS)
def test_a_run_without_adapter_leaves_the_teacher_as_it_was(tmp_path, method):
    run = method_run(tmp_path, method)
    before = {key: value.clone() for key, value in run.launch.shadow.items()} if run.launch else {}
    step(run)
    assert bool(before) == (method != 'pfm') and all(torch.equal(value, run.launch.shadow[key]) for key, value in before.items())


def test_nan_from_the_model_says_where(tmp_path):
    pipe = Toy()
    run = run_of(tmp_path, 'piflow', pipe)
    with torch.no_grad():
        pipe.net.out.weight.fill_(float('nan'))
    with pytest.raises(FloatingPointError, match='noise level 1.000'):
        run.next_step()


def test_the_vae_is_told_whether_steps_with_nan_are_left_out(tmp_path):
    for guarded in (False, True):
        run = run_of(tmp_path, 'pfm')
        run.engine.nonfinite_guard = object() if guarded else None
        run.start(run.loader, tmp_path)
        assert run.skips_nan == run.pictures.skips_nan == guarded


@pytest.mark.parametrize('method', METHODS)
def test_a_step_with_nan_is_left_to_the_step_guard(tmp_path, method):
    pipe = Toy()
    run = method_run(tmp_path, method, pipe=pipe)
    step(run)
    run.skips_nan = True
    draw, before = run._as_rows, dict(run.spread)
    # In one of the micro batches the model trains on.
    broken = run.count + run.plan.pulled - 1

    def poisoned(item, number):
        rows = draw(item, number)
        if number == broken:
            rows.noise = lambda kind, *key: float('nan') * type(rows).noise(rows, kind, *key)
        return rows
    run._as_rows = poisoned
    batches = list(run.next_step())
    losses = [float(run.loss_fn(run.net(features), label).detach()) for features, label in batches]
    assert any(loss != loss for loss in losses) and any(loss == loss for loss in losses)
    run.after_step()
    assert {key: len(value) for key, value in run.spread.items()} == {key: len(value) for key, value in before.items()}


def test_steps_of_the_auxiliary_network_that_are_left_out_are_counted(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr('utils.turbo.run.is_main_process', lambda: True)
    run = run_of(tmp_path, 'dmd', fake_warmup=0, fake_updates=2)
    guard = types.SimpleNamespace(step_skipped=True, scale_overflow=False, consecutive=1, check_patience=lambda: None)
    run.twin.other['nonfinite_guard'] = guard
    assert step(run)[3]['turbo/fake_skipped'] == 2
    guard.step_skipped = False
    assert step(run)[3]['turbo/fake_skipped'] == 2
    # A loss scale that was too great.
    guard.step_skipped = guard.scale_overflow = True
    assert step(run)[3]['turbo/fake_skipped'] == 2
    assert capsys.readouterr().out.count('a step of the auxiliary network was skipped') == 2


def test_new_optimizer_settings_keep_the_state_of_the_auxiliary_network(tmp_path):
    run = method_run(tmp_path, 'dmd')
    step(run)
    run.save(tmp_path / 'checkpoint')
    states = [value['exp_avg'].clone() for value in run.twin.optimizer.state.values()]
    for new_params, decay in ((False, 0), (True, 0.3)):
        other = method_run(tmp_path, 'dmd')
        for group in other.twin.optimizer.param_groups:
            group['weight_decay'] = 0.3
        other._load(tmp_path / 'checkpoint', False, new_params)
        assert {group['weight_decay'] for group in other.twin.optimizer.param_groups} == {decay}
        torch.testing.assert_close([value['exp_avg'] for value in other.twin.optimizer.state.values()], states, atol=0, rtol=0)


def test_the_noise_levels_of_pfm_are_spread_over_a_step(tmp_path):
    run = run_of(tmp_path, 'pfm', caption_dropout=0.0, cfg_baking=1.0, seed=3)
    run.plan.accumulation = 8
    items = run._pfm(run._rows([batch(n) for n in range(8)]))
    places = [item.rows.schedule.position(item.quantile) for item in items]
    assert sorted(int(place * 8) for place in places) == list(range(8)) and places != sorted(places)


def test_a_policy_is_asked_within_its_step(tmp_path):
    run, _ = mixed_run(tmp_path, policy_substeps=4, steps=4)
    step(run)
    for item in run.given_items:
        schedule = item.rows.schedule
        positions = mixture.positions_of(schedule)
        i = schedule.quantiles.index(item.quantile)
        found = [schedule.position(float(share)) for share in item.label[3].flatten()]
        assert max(found) <= positions[i] + 1e-6 and min(found) >= positions[i + 1] - 1e-6


def test_the_teacher_is_told_which_step_it_is_asked_for(tmp_path):
    class Embedded(Toy):
        preview_defaults = {'cfg': 1.0, 'shift': SHIFT, 'guidance': 4.0}
        preview_unused = ()
    run = run_of(tmp_path, 'piflow', Embedded(guidance=1.0), repulsion=0.4)
    rows, asked = step(run)[0][0].rows, []
    rows.predict = lambda run, x, quantile, step, *args, **kwargs: asked.append(step) or torch.zeros_like(x)
    for number, share in enumerate(rows.schedule.shares):
        quantile, level = rows.schedule.at(rows.denoiser, share * 0.9)
        run._teacher_velocity(rows, rows.noise('start'), quantile, level, number)
        assert asked and set(asked) == {number}
        asked.clear()


def scheduler_of(optimizer, warmup):
    from torch.optim.lr_scheduler import ConstantLR, LinearLR, SequentialLR
    parts = LinearLR(optimizer, 0.1, total_iters=warmup), ConstantLR(optimizer, 0.5, total_iters=100)
    return SequentialLR(optimizer, list(parts), [warmup])


def test_the_auxiliary_network_does_not_take_part_in_the_warm_up_of_the_learning_rate(tmp_path):
    run = run_of(tmp_path, 'dmd', fake_lr_ratio=2.0, lr=1e-3)
    run.engine.lr_scheduler = scheduler = scheduler_of(run.engine.optimizer, 4)
    # Whatever the number of the update is: with --reset_optimizer the warm-up comes again.
    run.updates = 50
    rates = []
    for _ in range(6):
        rates += run._fake_rates()
        run.engine.optimizer.step()
        scheduler.step()
    assert rates == pytest.approx([2e-3] * 4 + [1e-3] * 2)


def test_the_average_of_the_weights_is_read_before_the_auxiliary_network_takes_their_place(tmp_path):
    run, waited = run_of(tmp_path, 'dmd'), []
    run.ema = types.SimpleNamespace(wait=lambda: waited.append(run.twin.active))
    step(run)
    assert waited and not any(waited)


def test_the_auxiliary_network_of_another_split_starts_again(tmp_path, capsys):
    run = method_run(tmp_path, 'dmd')
    step(run)
    run.save(tmp_path / 'checkpoint')

    def resumed(**layout):
        path = tmp_path / 'checkpoint/turbo_fake_stage_00.pt'
        state = torch.load(path, weights_only=False)
        torch.save({**state, 'layout': {**state['layout'], **layout}}, path)
        other = method_run(tmp_path, 'dmd')
        other._load(tmp_path / 'checkpoint', False)
        return other, [torch.equal(a, b) for a, b in zip(other.twin.spare, run.twin.spare)]
    other, same = resumed()
    assert all(same) and other.warmed == run.warmed == 2
    assert 'no auxiliary network that fits' not in capsys.readouterr().out
    other, same = resumed(stages=2)
    assert not any(same) and other.warmed == 0 and not other.fake_done
    assert 'no auxiliary network that fits' in capsys.readouterr().out


def test_the_teacher_of_a_run_that_goes_on_from_other_weights_is_kept(tmp_path):
    """From a checkpoint without [turbo] the teacher is what it holds, and a resume finds it again."""
    pipe = Toy(Net(seed=5))
    (tmp_path / 'plain').mkdir()
    run = run_of(tmp_path, 'piflow', pipe, resumed_from=tmp_path / 'plain')
    start = copy_of(pipe.net)
    step(run)
    run.save(tmp_path / 'checkpoint')
    again = run_of(tmp_path, 'piflow')
    assert not torch.equal(again.launch.shadow['into.weight'], start['into.weight'])
    again._load(tmp_path / 'checkpoint', False)
    assert again.launch.shadow and all(torch.equal(value, start[key]) for key, value in again.launch.shadow.items())
    # Of a run whose teacher is the model of the config nothing has to be kept.
    plain = run_of(tmp_path, 'piflow')
    plain.save(tmp_path / 'other')
    assert torch.load(tmp_path / 'other/turbo_stage_00.pt', weights_only=True)['launch'] == {}


def test_the_teacher_is_kept_through_a_run_that_has_none(tmp_path, capsys):
    pipe = Toy(Net(seed=5))
    (tmp_path / 'plain').mkdir()
    run_of(tmp_path, 'piflow', pipe, resumed_from=tmp_path / 'plain').save(tmp_path / 'first')
    start = copy_of(pipe.net)
    between = run_of(tmp_path, 'pfm', resumed_from=tmp_path / 'first')
    between.save(tmp_path / 'second')
    # With another output layer, too, which the teacher does not have.
    after, _ = mixed_run(tmp_path)
    original = {key: value.clone() for key, value in after.launch.shadow.items() if key.startswith('turbo_head.')}
    after._load(tmp_path / 'second', True)
    assert original and all(torch.equal(value, {**start, **original}[key]) for key, value in after.launch.shadow.items())
    assert "the teacher is the model of [model]'s files" not in capsys.readouterr().out
    # Where nothing was kept it is said, now and at every resume.
    run_of(tmp_path, 'pfm', Toy(Net(seed=5)), resumed_from=tmp_path / 'plain').save(tmp_path / 'third')
    last = run_of(tmp_path, 'dmd', resumed_from=tmp_path / 'third')
    assert "the teacher is the model of [model]'s files" in capsys.readouterr().out
    last.save(tmp_path / 'fourth')
    assert run_of(tmp_path, 'dmd', resumed_from=tmp_path / 'fourth').launch_lost


@pytest.mark.parametrize('looped', [False, True], ids=['ordinary', 'looped'])
def test_the_teacher_is_called_by_its_name(tmp_path, looped, capsys):
    """On a run from [loop] path it is that model, whose name goes there; adapters are merged into the original."""
    config = configured('piflow')
    if looped:
        config['loop'] = {'path': 'looped.safetensors'}
    (tmp_path / 'plain').mkdir()
    pipe = Toy()
    run = made(tmp_path, pipe, pipe.net, batch, 'piflow', layers=[pipe.net], rows=ROWS, config=config)
    assert 'The teacher is the model this run starts from, ' in capsys.readouterr().out
    run.launch, run.teacher = None, object()
    run._load(tmp_path / 'plain', False)
    out = capsys.readouterr().out
    assert ('the looped model of [loop] path, not the checkpoint' in out) == ('whose [loop] path names it' in out) == looped
    assert ("the model of [model]'s files, not the checkpoint" in out) == ('whose [model] names it' in out) == (not looped)
    run.table['teacher_adapters'] = [{'path': 'style.safetensors'}]
    run._describe()
    assert ('The teacher is the original of [model] with the adapters' in capsys.readouterr().out) == looped
    run._load(tmp_path / 'plain', False)
    assert ('not the checkpoint' in capsys.readouterr().out) == (not looped)
    # After a run of a method without a teacher.
    last = made(tmp_path, pipe, pipe.net, batch, 'piflow', layers=[pipe.net], rows=ROWS, config=config)
    capsys.readouterr()
    path = tmp_path / 'third'
    made(tmp_path, Toy(), Toy().net, batch, 'pfm', rows=ROWS, resumed_from=tmp_path / 'plain').save(path)
    last._load(path, False)
    out = capsys.readouterr().out
    assert ('start a new run whose [loop] path names them' in out) == looped and ('name them in [teacher] path' in out) == (not looped)


def test_other_noise_levels_at_a_resume_are_the_ones_that_are_told(tmp_path):
    class WithoutShift(Toy):
        preview_defaults = {'cfg': 3.0}
        preview_unused = ('guidance', 'shift')

        def turbo_sigmas(self, sample):
            return [1 - i / sample['steps'] for i in range(sample['steps'])]

        preview_sigmas = turbo_sigmas
    for number, (pipe, before, now) in enumerate(((Toy, {'sigmas': [1.0, 0.75]}, {'sigmas': [1.0, 0.4]}),
                                                  (WithoutShift, {'steps': 2}, {'steps': 4}))):
        run = run_of(tmp_path, 'piflow', pipe(), **before)
        step(run)
        folder = tmp_path / str(number)
        run.save(folder)
        same = run_of(tmp_path, 'piflow', pipe(), resumed_from=folder, **before)
        assert same.recipe_for_samplers()['sigmas'] == run.recipe_for_samplers()['sigmas']
        other = run_of(tmp_path, 'piflow', pipe(), resumed_from=folder, **now)
        schedule = step(other)[0][0].rows.schedule
        recipe = other.recipe_for_samplers()
        assert recipe['sigmas'] == pytest.approx(schedule.shares, abs=1e-5) and len(recipe['sigmas']) == recipe['steps']
        assert schedule.shares[1] == pytest.approx(0.4 if number == 0 else 0.75, abs=1e-5)


def test_a_setting_the_checkpoint_does_not_know_is_no_change(tmp_path, capsys):
    run = method_run(tmp_path, 'dmd')
    step(run)
    run.save(tmp_path / 'checkpoint')
    path = tmp_path / 'checkpoint/turbo_stage_00.pt'
    state = torch.load(path, weights_only=True)
    for key in ('policy', 'components', 'final_step_scale'):
        del state['recipe'][key]
    torch.save(state, path)
    other = method_run(tmp_path, 'dmd')
    other._load(tmp_path / 'checkpoint', False)
    assert other.warmed == run.warmed == 2 and other.updates == 1 and other.spread
    assert 'other settings' not in capsys.readouterr().out


def test_an_auxiliary_network_that_one_gpu_lacks_starts_again_on_all(tmp_path):
    run = method_run(tmp_path, 'dmd')
    step(run)
    run.save(tmp_path / 'checkpoint')
    other = method_run(tmp_path, 'dmd')
    other._everywhere = lambda fits: False
    other._load(tmp_path / 'checkpoint', False)
    assert other.twin.other['global_steps'] == 0 and not other.twin.optimizer.state and other.warmed == 0


def test_a_longer_warm_up_at_a_resume_says_where_it_is(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr('utils.turbo.run.is_main_process', lambda: True)
    step(run := run_of(tmp_path, 'dmd', fake_warmup=1))
    assert "takes 1 steps before the model's first" in capsys.readouterr().out
    run.table['fake_warmup'] = 3
    step(run)
    assert "takes 2 steps before the model's next" in capsys.readouterr().out


def test_images_that_are_all_one_value_are_an_alarm_and_no_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr('utils.turbo.run.is_main_process', lambda: True)
    run = run_of(tmp_path, 'dmd')
    for spread in (1.0, 0.0):
        for _ in range(ALARM_AFTER):
            run._watch_spread(0, spread)
    assert 'standard deviation of 0.000' in capsys.readouterr().out


def test_a_checkpoint_with_another_output_layer_is_refused_before_it_is_loaded(tmp_path):
    mixed, _ = mixed_run(tmp_path)
    mixed.save(tmp_path / 'mixed')
    stock = run_of(tmp_path, 'piflow')
    stock.save(tmp_path / 'stock')
    mixed.check_checkpoint(tmp_path / 'mixed', False)
    stock.check_checkpoint(tmp_path / 'stock', False)
    for run, folder in ((stock, 'mixed'), (mixed, 'stock')):
        with pytest.raises(ValueError, match='another output layer.*--reset_optimizer'):
            run.check_checkpoint(tmp_path / folder, False)
        run.check_checkpoint(tmp_path / folder, True)
    # Of an ordinary run.
    stock.check_checkpoint(tmp_path / 'none', False)
    mixed.check_checkpoint(tmp_path / 'none', True)
    with pytest.raises(ValueError, match='is not of a .turbo. run.*--reset_optimizer'):
        mixed.check_checkpoint(tmp_path / 'none', False)
    more, _ = mixed_run(tmp_path, components=4)
    with pytest.raises(ValueError, match='3 components for each pixel and this run 4'):
        more.check_checkpoint(tmp_path / 'mixed', True)
    # Of before the key was written.
    path = tmp_path / 'mixed/turbo_stage_00.pt'
    state = torch.load(path, weights_only=True)
    del state['recipe']['policy']
    torch.save(state, path)
    mixed.check_checkpoint(tmp_path / 'mixed', False)


def test_a_mixture_a_model_cannot_have_is_no_reason_to_refuse_its_own_checkpoint(tmp_path):
    class Whole(Toy):
        turbo_head = None
    run, _ = mixed_run(tmp_path, Whole())
    assert run.head is None and run._recipe()['policy'] == 'stock'
    run.save(tmp_path / 'checkpoint')
    run.check_checkpoint(tmp_path / 'checkpoint', False)


def test_the_output_layer_beside_an_adapter_is_named(tmp_path, capsys):
    adapter = tmp_path / 'step1'
    adapter.mkdir()
    config = {**configured('piflow'), 'adapter': {'type': 'lora', 'init_from_existing': str(adapter)}}

    def start(config):
        pipe = Toy()
        made(tmp_path, pipe, pipe.net, batch, None, layers=[pipe.net], rows=ROWS, config=config)
        return capsys.readouterr().out
    assert 'ignored' not in start(config)
    run, _ = mixed_run(tmp_path)
    safetensors.torch.save_file({key: value.detach().contiguous() for key, value in run.head.tensors().items()}, adapter / mixture.FILE)
    assert f'{mixture.FILE} ignored' in start(config)
    config = {**configured('piflow', policy='gmflow', components=3), 'adapter': config['adapter']}
    out = start(config)
    assert 'goes on from' in out and 'Name the model the first run learned from in [teacher]' in out


def test_the_loss_of_a_step_with_and_without_reference_images_is_logged_apart(tmp_path):
    run = run_of(tmp_path, 'dmd', make=lambda n: batch(n, edits=n in (2, 3, 7)), fake_warmup=0)
    kinds = []
    for both in (False, True, True):
        run.both_kinds = both
        step(run)
        # Of the four micro batches of a step the last two train the model.
        kinds.append(run.loader.kind)
    assert run.plan.pulled == 4 and kinds == [None, None, 'no_reference']
    run.loader.given = 0
    step(run)
    assert run.loader.kind == 'reference'


def test_what_an_embedded_guidance_is_in_each_forward(tmp_path):
    class Embedded(Toy):
        preview_defaults = {'cfg': 1.0, 'shift': SHIFT, 'guidance': 4.0}
        preview_unused = ()
    run = run_of(tmp_path, 'dmd', Embedded(guidance=1.0), fake_warmup=0)
    asked, forward = [], run._one
    run._one = lambda features, *command: asked.append(float(features[3][0])) or forward(features, *command)
    items = step(run)[0]
    # The sampler's own forwards have it, and so has the teacher's guided prediction; no other.
    rows = items[0].rows
    asked.clear()
    run._ask_fake(rows)
    assert asked == [1.0] and run._fake_item(rows).guidance == 1.0
    asked.clear()
    run._ask_teacher(rows)
    assert asked == [1.0, 1.0, 4.0] and float(rows.pull.abs().max()) > 0


def test_a_guidance_nothing_reads_is_told(tmp_path, capsys):
    run_of(tmp_path, 'dmd', cfg=1.0)
    assert 'no guidance to build into the few-step model' in capsys.readouterr().out


def test_a_teacher_is_guided_by_how_far_the_sampler_is(tmp_path):
    seen = []

    class Watched(Toy):
        def preview_guidance(self, predict, position, count, sample):
            seen.append(position)
            return super().preview_guidance(predict, position, count, sample)
    run = run_of(tmp_path, 'dmd', Watched(), schedule='shared', noise_shift=5.0, fake_warmup=0)
    rows = step(run)[0][-1].rows
    # 0 at pure noise, whatever shift the levels are drawn with.
    share = rows.match_share
    assert seen[-1] == pytest.approx(1 - share / (SHIFT - (SHIFT - 1) * share))


def test_the_step_a_noise_level_belongs_to(tmp_path):
    run = run_of(tmp_path, 'dmd', steps=4, fake_warmup=0)
    schedule = step(run)[0][0].rows.schedule
    shares = shares_of(run)
    assert [schedule.step_of(s + small) for s in shares for small in (-1e-5, 1e-5)] == [0, 0, 1, 1, 2, 2, 3, 3]
    assert schedule.step_of(shares[1] + 0.01) == 0 and schedule.step_of(0.01) == 3


def test_the_loss_scale_is_that_of_the_network_which_is_trained(tmp_path):
    run = run_of(tmp_path, 'dmd')
    items = run.next_step()
    features, label = next(iter(items))
    y = run.net(features)
    plain = float(run.loss_fn(y, label))
    mine, other = (types.SimpleNamespace(scale_loss=lambda loss, factor=factor: factor * loss) for factor in (8, 32))
    run.model.loss_scaler = run.engine.loss_scaler = mine
    run.twin.other['loss_scaler'] = other
    assert float(run.loss_fn(y, label)) == pytest.approx(8 * plain)
    with run.twin.in_place():
        assert run.model.loss_scaler is other and float(run.loss_fn(y, label)) == pytest.approx(32 * plain)
    assert run.model.loss_scaler is mine


# Saved models


@pytest.mark.parametrize('method', METHODS)
def test_a_saved_model_says_how_it_is_sampled(tmp_path, method):
    run = method_run(tmp_path, method, steps=4, adapter=True)
    step(run)
    state = {p.original_name: p.detach().clone() for p in run.net.parameters()}
    names = {name for name in state if not name.startswith('turbo_head.')}
    (tmp_path / 'saved').mkdir()
    finish = run.saving(state)
    assert set(state) == names
    safetensors.torch.save_file(state, tmp_path / 'saved/adapter_model.safetensors', metadata={'format': 'pt', 'of': 'mine'})
    finish(tmp_path / 'saved')
    recipe = json.loads((tmp_path / 'saved/turbo.json').read_text())
    assert recipe['steps'] == 4 and recipe['cfg'] == 1.0 and recipe['shift'] == SHIFT and recipe['updates'] == 1
    assert recipe['sampler'] == ('lcm' if method == 'pfm' else 'euler') and 'curve' not in recipe
    with safetensors.safe_open(tmp_path / 'saved/adapter_model.safetensors', 'pt') as f:
        assert f.metadata()['turbo.steps'] == '4' and f.metadata()['of'] == 'mine' and set(f.keys()) == names
        assert all(torch.equal(f.get_tensor(name), state[name]) for name in names)
    assert (tmp_path / 'saved' / mixture.FILE).exists() == (method == 'gmflow')
    if method == 'gmflow':
        with safetensors.safe_open(tmp_path / 'saved' / mixture.FILE, 'pt') as f:
            settings = json.loads(f.metadata()['turbo'])
            assert set(f.keys()) == set(run.head.tensors())
        assert settings['steps'] == 4 and settings['components'] == 2 and settings['shift'] == SHIFT
        assert settings['head_comfy'] == ['out', 'modulation'] and settings['fold'] == 1


def test_a_model_with_a_schedule_names_its_noise_levels(tmp_path):
    class Scheduled(Toy):
        preview_unused = ('guidance', 'shift')

        def preview_sigmas(self, sample):
            return [(1 - i / sample['steps']) ** 0.5 for i in range(sample['steps'])]
    run, _ = mixed_run(tmp_path, Scheduled(), steps=2)
    assert run.recipe_for_samplers() is None
    run.saving({})(tmp_path)
    assert not (tmp_path / 'turbo.json').exists()
    step(run)
    (tmp_path / 'saved').mkdir()
    state = {p.original_name: p.detach() for p in run.net.parameters()}
    run.saving(state)(tmp_path / 'saved')
    recipe = json.loads((tmp_path / 'saved/turbo.json').read_text())
    assert recipe['shift'] is None and recipe['comfyui_sigmas'] == pytest.approx([1, 0.5 ** 0.5, 0], abs=1e-5)
    with safetensors.safe_open(tmp_path / 'saved' / mixture.FILE, 'pt') as f:
        positions, shares = json.loads(f.metadata()['turbo'])['curve']
    assert positions[0] == 0 and positions[-1] == 1 and shares[10] == pytest.approx(0.5 ** 0.5, abs=1e-4)
