"""The mixture policy of [turbo] policy = 'gmflow' (tools/comfyui_turbo_gmflow/gmflow.py): its closed form against integrals
over a grid, and the output layer that gives it."""

import math

import einops
import pytest
import torch
from torch import nn

from tools.comfyui_turbo_gmflow import gmflow
from tools.comfyui_turbo_gmflow.gmflow import Mixture, MixtureHead, grid, mixture_of, pixel_groups, substeps, unfolded


def mixture(s=0.8, channels=2, k=3, pixels=(1, 1), dtype=torch.float32, rows=1):
    torch.manual_seed(1)
    logweights = torch.randn(rows, k, 1, *pixels).expand(-1, -1, channels, *pixels)
    return Mixture(torch.randn(rows, channels, *pixels, dtype=dtype), s, torch.randn(rows, k, channels, *pixels) * 1.5,
                   logweights, torch.full((rows, 1, 1, 1, 1), math.log(0.6)))


@pytest.mark.parametrize('s', [0.7, 0.4, 0.1])
def test_the_clean_mean_is_that_of_bayes_rule(s):
    """The mixture says what the picture is given the state z0. Another state on the same way adds what it says itself, over what
    z0 had said already."""
    policy = mixture()
    z = torch.tensor([0.3, -0.5]).view(1, 2, 1, 1)
    axis = torch.linspace(-9, 9, 1201, dtype=torch.float64)
    x0 = torch.stack(torch.meshgrid(axis, axis, indexing='ij'), -1)

    def log_state(state, share):
        return -((state.flatten().double() - (1 - share) * x0) ** 2).sum(-1) / (2 * share ** 2)
    variance = float(policy.variance)
    prior = sum(float(policy.logweights[0, k, 0].exp()) *
                torch.exp(-((x0 - policy.x0[0, k].flatten().double()) ** 2).sum(-1) / (2 * variance)) for k in range(3))
    density = prior * torch.exp(log_state(z, s) - log_state(policy.z, policy.s))
    expected = (density[..., None] * x0).sum((0, 1)) / density.sum()
    torch.testing.assert_close(policy.clean(z, s).flatten().double(), expected, atol=1e-3, rtol=1e-3)


def test_at_the_state_it_was_made_for_the_mean_is_the_weighted_one():
    policy = mixture(pixels=(2, 3), rows=2)
    expected = (policy.logweights.exp() * policy.x0).sum(1)
    torch.testing.assert_close(policy.clean(policy.z, policy.s), expected)
    torch.testing.assert_close(policy.velocity(policy.z, policy.s), (policy.z - expected) / policy.s)


def test_one_narrow_component_goes_straight():
    policy = mixture(s=1.0, k=1)
    policy = policy.copy(variance=torch.zeros_like(policy.variance))
    end = policy.follow(policy.z, substeps(1.0, 0.25, lambda p: p, 32))
    torch.testing.assert_close(end, 0.75 * policy.x0[:, 0] + 0.25 * policy.z, atol=1e-4, rtol=1e-4)
    # From pure noise to the picture itself.
    torch.testing.assert_close(policy.follow(policy.z, [1.0, 0.5, 0.0]), policy.x0[:, 0], atol=1e-4, rtol=1e-4)


def test_a_single_wide_component_follows_the_exact_way_of_a_gaussian():
    # At s = 1 the state says nothing, so the mixture is the distribution of the pictures itself.
    policy = mixture(s=1.0, k=1)
    v, mean = float(policy.variance), policy.x0[:, 0]
    end = policy.follow(policy.z, substeps(1.0, 0.1, lambda p: p, 4000))
    spread = math.sqrt(0.9 ** 2 * v + 0.1 ** 2)
    torch.testing.assert_close(end, 0.9 * mean + spread * policy.z, atol=2e-3, rtol=2e-3)


def test_dropped_components_have_no_part_and_a_row_that_would_lose_all_keeps_all():
    policy = mixture(rows=2)
    kept = policy.dropped(torch.tensor([[False, True, False], [False, False, False]]))
    torch.testing.assert_close(kept.clean(policy.z, policy.s)[0], policy.x0[0, 1])
    torch.testing.assert_close(kept.clean(policy.z, policy.s)[1], policy.clean(policy.z, policy.s)[1])


def test_a_low_temperature_takes_the_likeliest_component():
    policy = mixture()
    assert policy.cooled(1.0) is policy
    best = int(policy.logweights[0, :, 0].argmax())
    torch.testing.assert_close(policy.cooled(0.0).clean(policy.z, policy.s)[0], policy.x0[0, best])
    assert float(policy.cooled(0.3).variance) == pytest.approx(0.3 * float(policy.variance))
    assert [gmflow.temperature_for(n) for n in (1, 2, 4, 8, 20)] == pytest.approx([0, 0.1, 0.3, 0.7, 1])


def test_the_steps_and_what_lies_between():
    assert grid(4, 0.5) == pytest.approx([1, 5 / 7, 3 / 7, 1 / 7])
    assert grid(4, 1.0) == pytest.approx([1, 0.75, 0.5, 0.25]) and grid(1, 0.5) == [1]
    assert substeps(1.0, 0.75, lambda p: p, 8) == pytest.approx([1, 0.875, 0.75])
    assert substeps(0.5, 0.499, lambda p: 2 * p, 8) == pytest.approx([1, 0.998])


@pytest.mark.parametrize('middle', [(), (3,)])
def test_unfolded_is_the_pixel_layout_of_the_flux2_vae(middle):
    x = torch.randn(2, 12, *middle, 4, 6)
    frames = 't ' if middle else ''
    expected = einops.rearrange(x, f'b (c i j) {frames}h w -> b c {frames}(h i) (w j)', i=2, j=2)
    assert torch.equal(unfolded(x, 2), expected) and torch.equal(unfolded(expected, 2, back=True), x)
    assert unfolded(x, 1) is x


def test_mixtures_with_folded_channels_have_their_weights_by_pixel():
    k, latents = 2, torch.randn(1, 8, 3, 4)
    raw = torch.randn(1, 2 * k + 1, 8, 3, 4)
    policy = mixture_of(raw, k, lambda y: y, lambda y: 2 * y, latents, 0.6, 2)
    assert policy.x0.shape == (1, k, 2, 6, 8)
    torch.testing.assert_close(policy.x0[:, 1], unfolded(2 * raw[:, 1], 2))
    torch.testing.assert_close(policy.variance.flatten(), (2 * raw[0, -1, 0, 0, 0]).exp()[None] * 0.36)


class Net(nn.Module):
    """A small transformer's end. The tokens hold 2 x 2 pixels of 3 channels."""

    def __init__(self, order='(h i) (w j) c', bias=True):
        super().__init__()
        self.modulation = nn.Linear(6, 16)
        self.out = nn.Linear(8, 12, bias=bias)
        self.order = order

    def forward(self, x, condition, height=3):
        shift, scale = self.modulation(nn.functional.silu(condition)).chunk(2, -1)
        x = self.out(x * (1 + scale[:, None]) + shift[:, None])
        groups = '(c i j)' if self.order == 'channels first' else '(i j c)'
        return einops.rearrange(x, f'b (h w) {groups} -> b c (h i) (w j)', h=height, i=2, j=2)


def headed(k=3, order='channels first', modulated=True, bias=True, seed=0):
    torch.manual_seed(seed)
    net = Net(order, bias)
    plain = net(*inputs())
    head = MixtureHead(net.out, k, 4, net.modulation if modulated else None, pixels_first=order != 'channels first')
    net.out = head
    net.forward = head.around(net.forward)
    return net, head, plain


def inputs(rows=2):
    with torch.random.fork_rng():
        torch.manual_seed(5)
        return torch.randn(rows, 12, 8), torch.randn(rows, 6)


@pytest.mark.parametrize('bias', [True, False])
@pytest.mark.parametrize('order', ['channels first', 'pixels first'])
def test_a_new_output_layer_predicts_what_the_old_one_did(order, bias):
    net, head, plain = headed(order=order, bias=bias)
    torch.testing.assert_close(net(*inputs()), plain)
    head.spread(generator=torch.Generator().manual_seed(0))
    now = net(*inputs())
    assert not torch.allclose(now, plain) and (now - plain).abs().max() < 0.2
    head.mode = 'original'
    assert torch.equal(net(*inputs()), plain)


def trained(net, head):
    with torch.no_grad():
        for p in head.tensors().values():
            p += 0.3 * torch.randn_like(p)


@pytest.mark.parametrize('order', ['channels first', 'pixels first'])
def test_the_mixture_comes_out_where_the_layers_lay_their_output(order):
    net, head, _ = headed(order=order)
    trained(net, head)
    plain = net(*inputs())
    head.mode = 'mixture'
    raw = net(*inputs())
    assert raw.shape == (2, 2 * 3 + 1, 3, 6, 8)
    torch.testing.assert_close(head.mean_of(raw), plain)
    # A weight is for a pixel, whichever channel it stands at, and a pixel's own.
    weights = raw[:, 3:6]
    assert torch.equal(weights[:, :, 0], weights[:, :, 1]) and torch.equal(weights[:, :, 0], weights[:, :, 2])
    assert weights[0, 0, 0].flatten().unique().numel() == 48
    # One width for each picture, from what it is conditioned on.
    widths = raw[:, -1].flatten(1)
    assert (widths == widths[:, :1]).all() and widths[0, 0] != widths[1, 0]
    # The rows do not mix.
    alone = net(*[t[1:] for t in inputs()])
    torch.testing.assert_close(alone[0], raw[1])


def test_every_new_weight_gets_its_gradient_and_the_old_layer_none():
    net, head, _ = headed()
    trained(net, head)
    head.mode = 'mixture'
    raw = net(*inputs())
    raw.square().sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in head.tensors().values())
    assert head.original.weight.grad is None and set(head.tensors()) == {
        *(f'{a}.{b}' for a in ('means', 'logweights', 'logstds.0', 'logstds.1') for b in ('weight', 'bias'))}
    # Against finite differences, in one direction for all.
    way = {name: torch.randn_like(p) for name, p in head.tensors().items()}
    ends = []
    for sign in (1, -1):
        with torch.no_grad():
            for name, p in head.tensors().items():
                p += sign * 1e-3 * way[name]
            ends.append(float(net(*inputs()).double().square().sum()))
            for name, p in head.tensors().items():
                p -= sign * 1e-3 * way[name]
    expected = sum(float((p.grad * way[name]).sum()) for name, p in head.tensors().items())
    assert (ends[0] - ends[1]) / 2e-3 == pytest.approx(expected, rel=1e-2)


def test_without_a_modulation_one_width_serves_all():
    net, head, _ = headed(modulated=False)
    head.mode = 'mixture'
    raw = net(*inputs())
    assert raw[:, -1].unique().tolist() == pytest.approx([math.log(0.05)])
    raw[:, -1].sum().backward()
    assert head.layers.logstds[0].bias.grad.abs() > 0


def test_a_layer_that_changes_the_sign_is_followed_and_one_that_changes_the_values_refused():
    net, head, _ = headed()
    inner = Net.forward
    trained(net, head)
    net.forward = head.around(lambda *a: -inner(net, *a))
    plain = net(*inputs())
    head.mode = 'mixture'
    torch.testing.assert_close(head.mean_of(net(*inputs())), plain)
    net.forward = head.around(lambda *a: 2 * inner(net, *a))
    with pytest.raises(ValueError, match='change its values'):
        net(*inputs())
    net.forward = head.around(lambda *a: inner(net, *a).to(torch.bfloat16))
    with pytest.raises(ValueError, match='change its values'):
        net(*inputs())


def test_a_convolution_can_be_replaced_too():
    torch.manual_seed(0)
    conv = nn.Conv2d(8, 4, 3, padding=1)
    x = torch.randn(2, 8, 5, 6)
    head = MixtureHead(conv, 3, 1)
    run = head.around(lambda x: head(x))
    torch.testing.assert_close(run(x), conv(x))
    trained(None, head)
    plain = run(x)
    head.mode = 'mixture'
    raw = run(x)
    assert raw.shape == (2, 7, 4, 5, 6)
    torch.testing.assert_close(head.mean_of(raw), plain)
    assert torch.equal(raw[:, 3, 0], raw[:, 3, 3])


@pytest.mark.parametrize('order', ['channels first', 'pixels first'])
def test_the_pixels_of_the_channels_are_read_off_a_forward(order):
    net, head, _ = headed(order=order)
    head.mode = 'channels'
    found = net(*inputs()).round().long() - 1
    assert torch.equal(pixel_groups(found, 12), head.groups)
    wrong = MixtureHead(nn.Linear(8, 12), 2, 4, pixels_first=order == 'channels first')
    assert not torch.equal(pixel_groups(found, 12), wrong.groups)


def test_trained_weights_go_through_a_file():
    net, head, _ = headed()
    trained(net, head)
    expected = net(*inputs())
    other, fresh, _ = headed()
    fresh.take({name: p.detach().clone() for name, p in head.tensors().items()})
    torch.testing.assert_close(other(*inputs()), expected)
    assert not any(p.requires_grad for p in fresh.parameters())


def test_the_width_must_be_whole_pixels():
    with pytest.raises(ValueError, match='not 5 pixels'):
        MixtureHead(nn.Linear(8, 12), 2, 5)
