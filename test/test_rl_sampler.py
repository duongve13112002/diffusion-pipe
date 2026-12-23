"""utils/rl/sampler.py, candor.py and features.py on every model's own prepare_inputs, without the networks themselves."""

import contextlib
import math

import pytest
import torch

from test import beers_fixtures
from test.test_beers_pipeline import u8
from test.test_preview_models import FLOW, OTHERS, built, importable  # noqa: F401
from utils.preview import Unsupported, sampling_noise_levels
from utils.rl import objectives
from utils.rl.features import ModelFeatures, _image_tokens
from utils.rl.rewards.base import RunContext, fill_table
from utils.rl.rewards.candor import Candor
from utils.rl.sampler import PromptImages, expand, generator

every_model = pytest.mark.parametrize('built', FLOW + OTHERS, indirect=True, ids=lambda f: f.__name__)
TABLE = {'method': 'rdm', 'rollout_batch_size': 2, 'seed': 3}


@pytest.fixture(autouse=True)
def as_in_a_rollout(request):
    with torch.no_grad():
        yield


def images_of(pipe, sample, number=0, **table):
    if getattr(pipe, 'output_heads', None):
        pipe.output_heads = 6
    batch = sample.batches['cond']
    settings = {key: value for key, value in sample.settings.items() if key not in ('width', 'height', 'frames')}
    return PromptImages(pipe, batch, {**batch, 'caption': ['']}, (128, 96, 1), {**settings, 'steps': 6, 'cfg': 1.0}, [], number,
                        {**TABLE, **table})


class Oracle:
    """run() of a network that knows the clean latents of every row it is asked about."""

    def __init__(self, prompt, clean, shift=0.0):
        self.prompt, self.clean, self.shift, self.asked = prompt, clean, shift, []
        made = prompt.denoiser

        def watched(rows):
            denoiser = made(rows)
            if not hasattr(denoiser, 'watched'):
                features = denoiser.features

                def remember(x, quantile, branch):
                    self.state = denoiser, x, quantile, branch
                    return features(x, quantile, branch)
                denoiser.features, denoiser.watched = remember, True
            return denoiser
        prompt.denoiser = watched

    def __call__(self, features, branch, step, fresh):
        denoiser, x, quantile, conditioning = self.state
        self.asked.append((quantile, branch, step, fresh, conditioning, len(x)))
        a, b, c, d = denoiser.level(quantile)
        clean = self.clean(x, quantile, conditioning) if callable(self.clean) else self.clean.expand_as(x)
        return denoiser.pack(c * clean + d * (x - a * clean) / b + self.shift)


@every_model
def test_a_right_network_makes_the_clean_images_and_states_that_say_so(built):  # noqa: F811
    pipe, sample = built
    with sampling_noise_levels(pipe):
        prompt = images_of(pipe, sample)
        x0 = torch.randn(1, *prompt.shape)
        oracle = Oracle(prompt, x0)
        count = len(prompt.levels)
        images = prompt.make(oracle, 3, keep=range(count))
        expected = [prompt.denoiser(3).pack(level.c * x0 + level.d * (state.x - level.a * x0) / level.b)
                    for state, level in zip(prompt.states, prompt.levels)]
        found = [prompt.denoiser(1).level(state.quantile) for state in prompt.states]
    torch.testing.assert_close(images, x0.expand_as(images), atol=3e-3, rtol=3e-3)
    # Two chunks of at most two rows; a chunk's first forward says that nothing of the one before applies.
    assert [asked[5] for asked in oracle.asked] == [2] * count + [1] * count
    assert [asked[3] for asked in oracle.asked] == [step == 0 for step in range(count)] * 2
    assert len(prompt.states) == count
    for state, level, target, numbers in zip(prompt.states, prompt.levels, expected, found):
        torch.testing.assert_close(state.y, target, atol=3e-3, rtol=3e-3)
        # The noise level the state is trained at is the one it was made at.
        assert numbers == pytest.approx((level.a, level.b, level.c, level.d))


@every_model
def test_the_first_step_is_held_as_tightly_as_the_papers(built):  # noqa: F811
    pipe, sample = built
    with sampling_noise_levels(pipe):
        level = images_of(pipe, sample).levels[0]
    if level.s <= 0.999:
        pytest.skip(f'starts at a noise share of {level.s:.4f}')
    c, var = level.trust()
    limit = math.sqrt(2 * var * objectives.TRUST_LIMIT) / c
    assert limit == pytest.approx(math.sqrt(2 * 0.64 * 1e-5) / (level.s - level.s_next), rel=1e-6)


@every_model
def test_noise_added_again_gives_the_training_target_of_the_model(built):  # noqa: F811
    pipe, sample = built
    with sampling_noise_levels(pipe):
        prompt = images_of(pipe, sample)
        clean = torch.randn(4, *prompt.shape)
        noise = torch.randn(4, *prompt.shape)
        quantile, step = prompt.between(2.5)
        assert step == 2 and prompt.levels[2].s > objectives.Level(*prompt.denoiser(1).level(quantile)).s > prompt.levels[3].s
        oracle = Oracle(prompt, lambda x, q, branch: clean[:len(x)] * 0 + 1.0)
        prompt.add_noised(oracle, clean, noise, quantile, step)
        [state] = prompt.states
        a, b, c, d = prompt.denoiser(1).level(quantile)
        torch.testing.assert_close(state.x, a * clean + b * noise)
        torch.testing.assert_close(state.second, prompt.denoiser(4).pack(c * clean + d * noise), atol=1e-4, rtol=1e-4)
        prompt.add_reference(oracle)
        torch.testing.assert_close(state.reference, state.y)


@every_model
def test_a_change_of_the_clean_image_packs_as_the_target_changes(built):  # noqa: F811
    """What art and rdm rely on: pack() is linear and the same for the prediction and a direction."""
    pipe, sample = built
    with sampling_noise_levels(pipe):
        denoiser = images_of(pipe, sample).denoiser(2)
        one, other = torch.randn(2, 2, *denoiser.like.shape[1:])
        torch.testing.assert_close(denoiser.pack(one + 2 * other), denoiser.pack(one) + 2 * denoiser.pack(other), atol=1e-4,
                                   rtol=1e-4)
        torch.testing.assert_close(denoiser.unpack(denoiser.pack(one)), one, atol=1e-3, rtol=1e-3)
        wide = denoiser.spatial(one)
        assert wide.numel() == one.numel() and wide.shape[0] == 2
        torch.testing.assert_close(wide.square().sum(), one.square().sum())


@every_model
def test_candor_prefers_the_image_its_prompt_explains(built):  # noqa: F811
    pipe, sample = built
    with sampling_noise_levels(pipe):
        prompt = images_of(pipe, sample)
        prompt.images = torch.randn(3, *prompt.shape)
        images = prompt.images
        # The network sees each image with its prompt a little and without it a lot worse, the third the other way round.
        error = {'cond': [0.1, 0.2, 0.5], 'uncond': [0.5, 0.5, 0.1]}
        rows = []

        def clean(x, quantile, branch):
            start = rows.pop(0) if rows else 0
            return images[start:start + len(x)] + torch.tensor(error[branch][start:start + len(x)]).reshape(
                -1, *[1] * (x.dim() - 1))
        oracle = Oracle(prompt, clean)
        judge = Candor(fill_table('candor', {'probes': 2, 'levels': [0.7, 0.4]}, Candor.defaults), 'candor')
        rows += [0, 0, 2, 2] * 4
        found = judge.measure(prompt, oracle)
    assert found.shape == (3, 2)
    expected = [2 * torch.tensor(without / given).log() for without, given in zip(error['uncond'], error['cond'])]
    for column in found.T:
        torch.testing.assert_close(column.float(), torch.stack(expected), atol=0.02, rtol=0.02)
    assert len(oracle.asked) == 2 * judge.table['probes'] * 2 * 2 and judge.forwards() == 8
    assert {asked[1] for asked in oracle.asked} == {'cond'} and [a[4] for a in oracle.asked[:2]] == ['uncond', 'cond']
    # The state is at the noise share that was asked for.
    a, b, _, _ = prompt.denoiser(1).level(oracle.asked[0][0])
    assert b / (a + b) == pytest.approx(0.7, abs=2e-3)


@pytest.mark.parametrize('built', [FLOW[0]], indirect=True, ids=['flux'])
class TestOneModel:
    def test_images_do_not_depend_on_the_chunks_or_the_global_seed(self, built):  # noqa: F811
        pipe, sample = built
        made = []
        with sampling_noise_levels(pipe):
            for size in (1, 4):
                torch.manual_seed(size)
                prompt = images_of(pipe, sample, rollout_batch_size=size)
                made.append(prompt.make(Oracle(prompt, lambda x, q, branch: 0.5 * x), 4))
            torch.testing.assert_close(made[0], made[1])
            other = images_of(pipe, sample, number=1)
            assert not torch.allclose(other.noise('start', [0]), prompt.noise('start', [0]))
        assert made[0].flatten(1).std(0).min() > 0

    def test_grpo_images_start_alike_and_part_at_the_step_that_draws(self, built):  # noqa: F811
        pipe, sample = built
        with sampling_noise_levels(pipe):
            prompt = images_of(pipe, sample, method='grpo', rollout_batch_size=4)
            prompt.make(Oracle(prompt, lambda x, q, branch: 0.1 * x), 3, keep=[1, 2], drawn=[1, 2])
        first, second = prompt.states
        assert [state.step for state in prompt.states] == [1, 2]
        torch.testing.assert_close(first.x[0], first.x[1])
        assert not torch.allclose(second.x[0], second.x[1])
        # What the loss reads as the noise is what moved the state.
        unpack = prompt.denoiser(3).unpack
        moved = objectives.step(first.level, first.x, unpack(first.y), unpack(first.second))
        torch.testing.assert_close(moved, second.x, atol=1e-4, rtol=1e-4)

    def test_guidance_moves_the_images_and_not_what_is_trained(self, built):  # noqa: F811
        pipe, sample = built
        with sampling_noise_levels(pipe):
            prompt = images_of(pipe, sample)
            prompt.sample.settings['cfg'] = 3.0
            oracle = Oracle(prompt, lambda x, q, branch: torch.full_like(x, 0.5 if branch == 'cond' else 0.25))
            images = prompt.make(oracle, 2, keep=range(len(prompt.levels)))
            assert images.mean() == pytest.approx(0.25 + 3 * 0.25, abs=1e-3)
            for state in prompt.states:
                x0, _ = state.level.split(state.x, prompt.denoiser(2).unpack(state.y))
                assert x0.mean() == pytest.approx(0.5, abs=1e-3)
        assert [asked[3] for asked in oracle.asked[:4]] == [True, False, False, False]

    def test_candor_looks_without_the_guidance_embedding_and_puts_it_back(self, built):  # noqa: F811
        pipe, sample = built
        with sampling_noise_levels(pipe):
            prompt = images_of(pipe, sample)
            prompt.guidance = 3.5
            prompt.images = torch.randn(2, *prompt.shape)
            seen = []
            oracle = Oracle(prompt, torch.zeros(1, *prompt.shape))

            def run(features, *command):
                seen.append(prompt.guidance)
                return oracle(features, *command)
            judge = Candor(fill_table('candor', {'probes': 2, 'levels': [0.5]}, Candor.defaults), 'candor')
            result = judge.measure(prompt, run)
        assert set(seen) == {1.0} and prompt.guidance == 3.5
        # Both prompts led to the same prediction.
        assert result.abs().max() < 1e-9
        prompt.caption = ' '
        assert judge.measure(prompt, run).isnan().all()

    def test_a_prediction_that_is_not_finite_stops_the_rollout(self, built):  # noqa: F811
        pipe, sample = built
        with sampling_noise_levels(pipe):
            prompt = images_of(pipe, sample)
            with pytest.raises(FloatingPointError, match='NaN or inf at noise level'):
                prompt.make(Oracle(prompt, torch.zeros(1, *prompt.shape), shift=float('nan')), 2)


def test_beers_pixels_are_states_too(tmp_path, monkeypatch):
    beers_fixtures.write_checkpoint(tmp_path / 'ckpt')
    monkeypatch.setattr('models.beers.is_main_process', lambda *a, **k: False)
    pipe = beers_fixtures.make_pipeline(tmp_path / 'ckpt', monkeypatch)
    layers = pipe.to_layers()
    image = u8(1, 3, 64, 96)
    batch = {'latents': image, 'caption': ['a cat'], 'mask': None}
    settings = {**pipe.preview_settings(False), 'steps': 4, 'cfg': 1.0}
    prompt = PromptImages(pipe, batch, {**batch, 'caption': ['']}, (96, 64, 1), settings, [], 0, TABLE)

    def run(features, *command):
        # Beers returns losses next to the prediction.
        return beers_fixtures.run_layers(layers, features)[0].float()

    images = prompt.make(run, 2, keep=range(len(prompt.levels)))
    assert images.shape == (2, 24, 768) and images.isfinite().all()
    # Its real image is the one of the dataset, and comes back as it was.
    decoded = pipe.rl_decode(prompt.real(), None, prompt.sample)
    assert decoded.shape[-2:] == (64, 96) or decoded.shape[1:3] == (64, 96)
    assert prompt.denoiser(1).spatial(images).shape == (2, 768, 4, 6)
    # The rollout's own prediction is what a training forward on the same state gives.
    state = prompt.states[1]
    again = run(prompt.denoiser(2).features(state.x, state.quantile, 'cond'))
    torch.testing.assert_close(again, state.y, atol=1e-4, rtol=1e-4)
    judge = Candor(fill_table('candor', {'probes': 2, 'levels': [0.6]}, Candor.defaults), 'candor')
    assert judge.measure(prompt, run).isfinite().all()


def test_expand_repeats_rows_and_leaves_the_rest():
    batch = {'a': torch.arange(3)[None], 'b': ['x'], 'c': None, 'd': [torch.zeros(2)], 'e': torch.tensor(5)}
    wide = expand(batch, 3)
    assert wide['a'].tolist() == [[0, 1, 2]] * 3 and wide['b'] == ['x'] * 3 and len(wide['d']) == 3
    assert wide['c'] is None and wide['e'] is batch['e']


def test_generators_differ_by_key_and_repeat():
    draws = [float(torch.rand(1, generator=generator(*key))) for key in ((0, 'a', 1), (0, 'a', 2), (0, 'b', 1), (1, 'a', 1))]
    assert len(set(draws)) == 4 and draws[0] == float(torch.rand(1, generator=generator(0, 'a', 1)))


class TestCandorScores:
    def judge(self, **table):
        return Candor(fill_table('candor', table, Candor.defaults), 'candor')

    def test_levels_count_by_their_spread_over_all_replicas(self):
        measured = torch.tensor([[1.0, 10.0], [3.0, 50.0], [float('nan')] * 2], dtype=torch.float64)

        class Two(RunContext):
            def all_reduce(self, tensor):
                return tensor.mul_(2)
        single = self.judge().finish(measured, RunContext(torch.device('cpu')))
        double = self.judge().finish(measured, Two(torch.device('cpu')))
        assert single[:2].tolist() == pytest.approx([-1, 1]) and single[2].isnan()
        torch.testing.assert_close(single, double, equal_nan=True)
        plain = self.judge(per_level_scale=False).finish(measured, RunContext(torch.device('cpu')))
        assert plain[:2].tolist() == [5.5, 26.5]

    @pytest.mark.parametrize('table', [{'probes': 3}, {'probes': 0}, {'levels': []}, {'levels': [1.0]}, {'levels': 0.5},
                                       {'per_level_scale': 1}])
    def test_values_that_make_no_sense_are_refused(self, table):
        with pytest.raises(ValueError):
            self.judge(**table)


class Embed(torch.nn.Module):
    """Text first, then the image, in one tensor; the untouched input travels along."""

    def forward(self, inputs):
        x, text = inputs
        return torch.cat([text, x.flatten(2).transpose(1, 2)], 1), x


class Block(torch.nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(4, 4, generator=torch.Generator().manual_seed(seed)))

    def forward(self, inputs):
        hidden, x = inputs
        return hidden + torch.tanh(hidden @ self.weight), x


class LatentPrompt:
    """What ModelFeatures asks of a PromptImages, for x = (1 - s) x0 + s n on 4-channel latents."""
    number = 0

    def __init__(self, images):
        self.images = images
        self.like = torch.zeros(1, *images.shape[1:])

    def denoiser(self, rows):
        return self

    def level(self, quantile):
        return 1 - quantile, quantile, -1.0, 1.0

    def spatial(self, states):
        return states

    def features(self, x, quantile, branch):
        return x, torch.ones(1, 5, 4)

    def at_share(self, share):
        return share, 0

    def conditioning(self):
        return contextlib.nullcontext()


class TestFeatures:
    def tap(self, layers, layer=None, names=('Block',)):
        class Model:
            checkpointable_layers = list(names)

            def rl_branch(self, branch, step, fresh):
                return contextlib.nullcontext()

        class Pipeline:
            forward_funcs = layers
        return ModelFeatures(Model(), Pipeline(), torch.device('cpu'), layer)

    def test_the_image_tokens_are_found_behind_the_text(self):
        layers = [Embed(), *map(Block, range(6)), torch.nn.Identity()]
        tap = self.tap(layers)
        assert tap.block == 2 and tap.last == 2
        prompt = LatentPrompt(torch.randn(3, 4, 6, 8))
        features, back = tap.of(prompt, seed=1)
        assert features.shape == (3, 1, 4, 6, 8)
        index, positions, grid = tap._places[0]
        assert index == 0 and positions.tolist() == [False] * 5 + [True] * 48 and grid == (1, 6, 8)
        # The way back is the transpose of the derivative.
        change, step = torch.randn_like(features), torch.randn_like(prompt.images)
        moved = LatentPrompt(prompt.images + 1e-3 * step)
        other, _ = self.tap(layers).of(moved, seed=1)
        slope = float(((other - features) * change).sum()) / 1e-3
        assert float((back(change) * step).sum()) == pytest.approx(slope, rel=0.03)

    def test_a_large_grid_is_pooled(self):
        features, _ = self.tap([Embed(), Block(0), Block(1)]).of(LatentPrompt(torch.randn(2, 4, 32, 20)), 0)
        assert features.shape == (2, 1, 4, 16, 16)

    def test_a_model_without_blocks_or_with_tokens_no_one_can_place_is_unsupported(self):
        with pytest.raises(Unsupported, match='has 0 blocks'):
            self.tap([Embed(), Block(0)])
        with pytest.raises(Unsupported, match='has 2 blocks'):
            self.tap([Embed(), Block(0), Block(1)], layer=3)

        class Odd(LatentPrompt):
            def spatial(self, states):
                return states[..., :5, :5]
        with pytest.raises(Unsupported, match='48 image tokens are no grid'):
            self.tap([Embed(), Block(0), Block(1)]).of(Odd(torch.randn(2, 4, 6, 8)), 0)

    def test_two_tensors_that_follow_the_image_are_not_guessed_between(self):
        a, b = torch.zeros(1, 4, 2), torch.ones(1, 4, 2)
        with pytest.raises(Unsupported, match='^2 of'):
            _image_tokens((a, a), (b, b), (b, b))
        index, _ = _image_tokens((a, a), (b, b), (a, b))
        assert index == 1
