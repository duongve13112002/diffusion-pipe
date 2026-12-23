"""models/beers_sampling.py: the Euler step on the x0 prediction and the guidance combinations, on functions with known answers."""

import math

import pytest
import torch

from models import beers_sampling as sampling


def constant(value):
    return lambda x, t: torch.full_like(x, value)


def run(steps=1, **kwargs):
    return sampling.sample(kwargs.pop('cond'), 2, 2, torch.Generator().manual_seed(0), 'cpu', steps=steps, **kwargs)


@pytest.mark.parametrize('steps', [1, 4, 25])
def test_a_model_that_always_predicts_the_same_image_ends_on_it(steps):
    out = run(steps, cond=constant(0.25), cfg_scale=1.0)
    torch.testing.assert_close(out, torch.full_like(out, 0.25), atol=1e-5, rtol=0)


def test_each_step_moves_toward_the_prediction_by_the_sigma_ratio():
    seen = []

    def cond(x, t):
        seen.append((x.clone(), float(t)))
        return torch.zeros_like(x)

    run(3, cond=cond, cfg_scale=1.0)
    sigmas = [s / 1000 for _, s in seen]
    assert sigmas[0] == pytest.approx(1.0) and sigmas == sorted(sigmas, reverse=True)
    (x0, _), (x1, _) = seen[0], seen[1]
    # the prediction is 0, so x_next = x * next_sigma / sigma
    torch.testing.assert_close(x1, x0 * sigmas[1] / sigmas[0], rtol=1e-4, atol=1e-6)


def test_lcm_takes_fresh_noise_to_the_next_level():
    seen = []

    def cond(x, t):
        seen.append(x.clone())
        return torch.full_like(x, 0.25)

    out = run(3, cond=cond, cfg_scale=1.0, sampler='lcm')
    sigmas = sampling.cheers_sigmas(3, sampling.DEFAULT_SHIFT, sampling.DEFAULT_KAPPA)
    draws = torch.Generator().manual_seed(0)
    noises = [sampling.initial_noise(2, 2, draws, 'cpu') for _ in range(3)]
    for x, sigma, noise in zip(seen, sigmas, noises):
        torch.testing.assert_close(x, (1 - sigma) * 0.25 + sigma * noise if sigma < 1 else noise)
    torch.testing.assert_close(out, torch.full_like(out, 0.25))


def test_initial_noise_is_scaled_by_the_token_count():
    g = torch.Generator().manual_seed(0)
    small = sampling.initial_noise(8, 8, g, 'cpu')
    large = sampling.initial_noise(64, 64, torch.Generator().manual_seed(0), 'cpu')
    assert small.std() == pytest.approx(math.sqrt(64 / 256), rel=0.05)
    assert large.std() == pytest.approx(4.0, rel=0.05)


def test_text_guidance_extrapolates_from_the_unconditional_prediction():
    out = run(cond=constant(0.2), uncond_fn=constant(-0.1), cfg_scale=2.0)
    torch.testing.assert_close(out, torch.full_like(out, 0.5), atol=1e-6, rtol=0)


def test_an_edit_guides_against_the_prediction_that_keeps_the_images():
    out = run(cond=constant(0.2), uncond_fn=constant(-0.1), image_only_fn=constant(0.1), cfg_scale=2.0)
    torch.testing.assert_close(out, torch.full_like(out, 0.3), atol=1e-6, rtol=0)


def test_image_guidance_adds_a_second_scale():
    out = run(cond=constant(0.2), uncond_fn=constant(-0.1), image_only_fn=constant(0.1), cfg_scale=2.0,
              image_cfg_scale=1.5)
    torch.testing.assert_close(out, torch.full_like(out, 0.4), atol=1e-6, rtol=0)


def test_guidance_needs_the_unconditional_function():
    with pytest.raises(ValueError, match='unconditional'):
        run(cond=constant(0.0), cfg_scale=4.0)


def test_ssg_pushes_the_prediction_away_from_the_swapped_image():
    calls = []

    def predictor(x, t):
        calls.append(x)
        return torch.full_like(x, 0.2 if len(calls) % 2 else 0.0)

    out = run(cond=predictor, cfg_scale=1.0, ssg_scale=2.0)
    # cond = 0.2, perturbed = 0.0: 0.2 + (2 - 1) * (0.2 - 0.0)
    torch.testing.assert_close(out, torch.full_like(out, 0.4), atol=1e-6, rtol=0)
    assert len(calls) == 2 and not torch.equal(calls[0], calls[1])


def test_the_result_is_clamped_to_the_pixel_range():
    out = run(cond=constant(5.0), cfg_scale=1.0)
    assert out.max() == 1.0


def test_swapping_pixels_keeps_the_multiset_of_pixels():
    tokens = torch.randn(1, 16, 768)
    swapped = sampling.swap_pixels(tokens, 4, 4, torch.Generator().manual_seed(1), ratio=0.25)
    assert not torch.equal(tokens, swapped)
    assert torch.allclose(tokens.sum(), swapped.sum(), atol=1e-3)
    assert torch.equal(torch.sort(tokens.flatten()).values, torch.sort(swapped.flatten()).values)


def test_image_guidance_alone_still_runs_both_branches():
    out = run(cond=constant(0.3), uncond_fn=constant(-0.3), image_only_fn=constant(0.0), cfg_scale=1.0,
              image_cfg_scale=1.5)
    # uncond + image_cfg (image - uncond) + cfg (cond - image) = -0.3 + 1.5 * 0.3 + 1 * 0.3
    torch.testing.assert_close(out, torch.full_like(out, 0.45), atol=1e-6, rtol=0)
