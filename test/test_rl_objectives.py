"""The mathematics of the [rl] methods (utils/rl/objectives.py) against the papers' formulas written out for a flow model,
and the same numbers for every way a model can be parameterised."""

import math
import types

import pytest
import torch

from utils.rl import objectives as rl

K = 6
SHAPE = (4, 6, 8)


def numbers_of(kind, s):
    """(a, b, c, d) at the flow-equivalent level s."""
    if kind == 'flow':
        return 1 - s, s, -1.0, 1.0
    if kind == 'reversed flow':
        return 1 - s, s, 1.0, -1.0
    if kind == 'x0':
        return 1 - s, s, 1.0, 0.0
    size = math.sqrt((1 - s) ** 2 + s ** 2)
    a, b = (1 - s) / size, s / size
    return (a, b, 0.0, 1.0) if kind == 'eps' else (a, b, -b, a)


KINDS = ('flow', 'reversed flow', 'x0', 'eps', 'v')


def level_of(kind, s, s_next):
    return rl.Level(*numbers_of(kind, s), *(numbers_of(kind, s_next)[:2] if s_next else (1.0, 0.0)))


def prediction(level, x0, noise):
    return level.c * x0 + level.d * noise


def draw(*shape, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize('kind', KINDS)
def test_a_step_is_the_same_whatever_the_model_predicts(kind):
    x0, noise, fresh = draw(K, *SHAPE), draw(K, *SHAPE, seed=1), draw(K, *SHAPE, seed=2)
    level = level_of(kind, 0.7, 0.5)
    x = level.a * x0 + level.b * noise
    y = prediction(level, x0, noise)
    assert level.s == pytest.approx(0.7) and level.s_next == pytest.approx(0.5)
    found = level.split(x, y)
    torch.testing.assert_close(found[0], x0, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(found[1], noise, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(rl.step(level, x, y), level.a_next * x0 + level.b_next * noise, atol=1e-5, rtol=1e-5)
    # The stochastic step has as much noise in all as the plain one, and its mean moves with the output by the slope.
    kept, std, slope = level.stochastic()
    assert kept ** 2 + std ** 2 == pytest.approx(level.b_next ** 2)
    torch.testing.assert_close(rl.step(level, x, y, fresh), level.a_next * x0 + kept * noise + std * fresh, atol=1e-5, rtol=1e-5)
    change = draw(K, *SHAPE, seed=3)
    torch.testing.assert_close(rl.step(level, x, y + change, fresh) - rl.step(level, x, y, fresh), slope * change,
                               atol=1e-5, rtol=1e-5)
    # gain and x0_slope
    x0_moved, noise_moved = level.split(x, y + change)
    torch.testing.assert_close((noise_moved - x0_moved) - (noise - x0), level.gain * change, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x0_moved - x0, level.x0_slope() * change, atol=1e-5, rtol=1e-5)


def test_the_last_step_gives_the_clean_image():
    level = level_of('flow', 0.3, 0)
    x0, noise = draw(2, *SHAPE), draw(2, *SHAPE, seed=1)
    torch.testing.assert_close(rl.step(level, 0.7 * x0 + 0.3 * noise, noise - x0), x0, atol=1e-6, rtol=1e-5)
    assert level.s_next == 0


def test_art_direction_is_the_covariance_with_the_reward():
    latents, rewards = draw(K, *SHAPE), draw(K, seed=1)
    covariance = sum((rewards[k] - rewards.mean()) * (latents[k] - latents.mean(0)) for k in range(K)) / (K - 1)
    expected = covariance / covariance.square().mean().sqrt()
    direction, active = rl.art_direction(latents, rewards)
    assert active.all()
    for k in range(K):
        torch.testing.assert_close(direction[k], expected, atol=1e-4, rtol=1e-4)
    # The scale and the zero of a reward do not matter.
    torch.testing.assert_close(rl.art_direction(latents, 100 * rewards - 7)[0], direction, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize('method', ['art', 'rdm', 'linear'])
def test_groups_that_say_nothing_give_no_direction(method):
    latents = draw(K, *SHAPE)

    def run(rewards):
        if method == 'art':
            return rl.art_direction(latents, rewards)
        return rl.rdm_direction(latents, rewards, [rl.View(latents, bandwidth=0.7 if method == 'rdm' else None)])

    nan = float('nan')
    for rewards in (torch.full((K,), 0.1), torch.full((K,), nan), torch.tensor([0.3] + [nan] * (K - 1))):
        direction, active = run(rewards)
        assert not active.any() and not direction.any()
    # An image without a score is left out: the direction of the others is as if it had never been made.
    rewards = draw(K, seed=1)
    rewards[2] = nan
    direction, active = run(rewards)
    assert active.tolist() == [k != 2 for k in range(K)]
    others = [k for k in range(K) if k != 2]
    latents, kept = latents[others], direction[others]
    torch.testing.assert_close(run(rewards[others])[0], kept, atol=1e-5, rtol=1e-4)


def test_kernel_direction_is_the_gradient_of_the_witness():
    features, rewards = draw(K, 5, 7).double(), draw(K, seed=1)
    weights = rl.group_weights(rewards, torch.ones(K, dtype=torch.bool))
    assert float(weights.sum()) == pytest.approx(0, abs=1e-12)
    bandwidth = 0.8
    moving = features.clone().requires_grad_()
    distances = (moving.flatten(1)[:, None] - features.flatten(1)[None]).square().sum(-1)
    witness = (weights * torch.exp(-distances / (2 * bandwidth ** 2 * 35))).sum()
    (expected,) = torch.autograd.grad(witness, moving)
    torch.testing.assert_close(rl.kernel_direction(features, weights, bandwidth), expected, atol=1e-10, rtol=1e-8)


def test_rdm_with_a_linear_kernel_on_the_latents_is_art():
    latents, rewards = draw(K, *SHAPE), draw(K, seed=1)
    art, _ = rl.art_direction(latents, rewards)
    rdm, active = rl.rdm_direction(latents, rewards, [rl.View(latents)])
    assert active.all()
    torch.testing.assert_close(rdm, art, atol=1e-5, rtol=1e-5)
    # So is a kernel so wide that all images look equally near.
    wide, _ = rl.rdm_direction(latents, rewards, [rl.View(latents, bandwidth=1e4)])
    torch.testing.assert_close(wide - wide.mean(0), torch.zeros_like(wide), atol=1e-3, rtol=0)
    torch.testing.assert_close(wide, art, atol=1e-2, rtol=1e-2)


def test_rdm_goes_to_the_nearest_good_image():
    # Two clusters, each with a good and a bad image: art averages over them, the kernel moves each inside its own.
    near = torch.tensor([[0.0, 0.0], [0.0, 1.0], [50.0, 0.0], [50.0, -1.0]])
    rewards = torch.tensor([0.0, 1.0, 0.0, 1.0])
    direction, _ = rl.rdm_direction(near, rewards, [rl.View(near, bandwidth=1.0)])
    assert direction[0, 1] > 0.5 and direction[2, 1] < -0.5
    # The whole group has a root mean square of 1, not every image.
    assert float(direction.square().mean()) == pytest.approx(1, abs=1e-5)


def test_rdm_adds_its_views_at_the_same_size():
    latents, rewards = draw(K, *SHAPE), draw(K, seed=1)
    pooled = torch.nn.functional.adaptive_avg_pool2d(latents, 2)

    def spread(change):
        return change.repeat_interleave(3, -2).repeat_interleave(4, -1) / 12

    views = [rl.View(latents, bandwidth=0.7), rl.View(1000 * pooled, lambda c: 1000 * spread(c), bandwidth=700.0)]
    both, _ = rl.rdm_direction(latents, rewards, views)
    alone = [rl.rdm_direction(latents, rewards, [view])[0] for view in views]
    total = alone[0] + alone[1]
    torch.testing.assert_close(both, total / total.square().mean().sqrt(), atol=1e-4, rtol=1e-4)
    views[1].weight = 0.0
    torch.testing.assert_close(rl.rdm_direction(latents, rewards, views)[0], alone[0], atol=1e-5, rtol=1e-5)


def test_pair_distances_do_not_grow_with_the_size():
    small, large = draw(8, 100), draw(8, 40000, seed=1)
    assert float(rl.pair_distances(small).median()) == pytest.approx(math.sqrt(2), rel=0.1)
    assert float(rl.pair_distances(large).median()) == pytest.approx(math.sqrt(2), rel=0.02)


def rows(level, count, make):
    return torch.tensor([make(level, k) for k in range(count)], dtype=torch.float32)


def flow_case(kind, s=0.7, s_next=0.5, moved=0.01, seed=5):
    """The level, and the old and the new prediction of the same change of the velocity, in the model's own terms."""
    level = level_of(kind, s, s_next)
    old_v = draw(K, *SHAPE, seed=seed)
    # At a state of zero, y = v / gain.
    return level, old_v / level.gain, (old_v + moved * draw(K, *SHAPE, seed=seed + 1)) / level.gain, old_v


@pytest.mark.parametrize('kind', KINDS)
def test_direction_loss_is_the_papers_for_every_parameterisation(kind):
    direction = draw(K, *SHAPE, seed=9)
    level, old, new, old_v = flow_case(kind, moved=1e-4)
    loss, stats = rl.direction_loss(new, old, direction, rows(level, K, lambda l, k: rl.direction_numbers(l, True, 0.5)))
    new_v = new * level.gain
    expected = 0.7 * (new_v - (old_v - 0.5 * direction)).square().flatten(1).mean(1)
    torch.testing.assert_close(loss, expected, atol=1e-5, rtol=1e-4)
    assert stats['kept'].all()
    torch.testing.assert_close(stats['drift'], (new_v - old_v).square().flatten(1).mean(1).sqrt(), atol=1e-6, rtol=1e-2)


@pytest.mark.parametrize('s, s_next, limit', [(1.0, .964, .100), (.999999, .964, .100), (.9999, .964, .100), (.875, .818, .030), (.25, 0, .003)])
def test_the_trust_region_is_as_wide_as_the_papers(s, s_next, limit):
    # The velocity change at which kl reaches 1e-5, for 10 steps with shift 3.
    level = level_of('flow', s, s_next)
    c, var = level.trust()
    assert math.sqrt(2 * var * rl.TRUST_LIMIT) / c == pytest.approx(limit, rel=0.12)


def test_items_outside_the_trust_region_stop_only_while_they_move_outward():
    direction = draw(1, *SHAPE).expand(4, *SHAPE)
    level = level_of('flow', 0.5, 0.4)
    old = draw(4, *SHAPE, seed=1)
    # The target is old - direction. Row 0 hardly moved, row 1 is far on its way, row 2 went the wrong way, row 3 beyond.
    new = old - direction * torch.tensor([1e-4, 0.5, -0.5, 1.5]).view(4, 1, 1, 1)
    numbers = rows(level, 4, lambda l, k: rl.direction_numbers(l, True))
    loss, stats = rl.direction_loss(new.requires_grad_(), old, direction, numbers)
    assert stats['kept'].tolist() == [1, 0, 1, 1]
    assert loss[1] == 0 and (loss[[0, 2, 3]] > 0).all()
    # An image without a direction trains nothing.
    numbers = rows(level, 4, lambda l, k: rl.direction_numbers(l, False))
    assert not rl.direction_loss(new, old, direction, numbers)[0].any()


@pytest.mark.parametrize('kind', KINDS)
def test_nft_loss_is_the_papers_in_x0(kind):
    level, old, new, _ = flow_case(kind, moved=0.3)
    x = draw(K, *SHAPE, seed=20)
    x0, share = draw(K, *SHAPE, seed=21), torch.linspace(0.2, 0.8, K)
    beta = 0.7
    noise = (x - level.a * x0) / level.b
    true = prediction(level, x0, noise)
    x_old, x_new = level.split(x, old)[0], level.split(x, new)[0]
    positive, negative = x_old + beta * (x_new - x_old), x_old - beta * (x_new - x_old)

    def part(side):
        error = (side - x0).flatten(1)
        return error.square().mean(1) / error.abs().mean(1).clamp(min=1e-5)

    expected = 5 / beta * (share * part(positive) + (1 - share) * part(negative))
    numbers = rows(level, K, lambda l, k: rl.nft_numbers(l, float(share[k]), True, beta))
    torch.testing.assert_close(rl.nft_loss(new, old, true, numbers)[0], expected, atol=1e-3, rtol=1e-3)


def test_nft_leaves_a_group_without_a_preference_where_it_is():
    level, old, _, _ = flow_case('flow')
    true, new = draw(K, *SHAPE, seed=21), old.clone().requires_grad_()
    numbers = rows(level, K, lambda l, k: rl.nft_numbers(l, 0.5, True))
    rl.nft_loss(new, old, true, numbers)[0].sum().backward()
    assert float(new.grad.abs().max()) < 1e-6
    assert rl.nft_share(torch.tensor([-9.0, 0.0, 2.5])).tolist() == [0.0, 0.5, 0.75]
    # A better image pulls toward itself: the prediction goes from old toward the true target.
    new = old.clone().requires_grad_()
    numbers = rows(level, K, lambda l, k: rl.nft_numbers(l, 0.9, True))
    rl.nft_loss(new, old, true, numbers)[0].sum().backward()
    assert float((-new.grad * (true - old)).sum()) > 0


@pytest.mark.parametrize('kind', KINDS)
def test_grpo_ratio_is_the_linear_part_of_the_gaussians(kind):
    level, old, new, _ = flow_case(kind, moved=1e-3)
    x, noise = draw(K, *SHAPE, seed=20).double(), draw(K, *SHAPE, seed=21).double()
    old, new = old.double(), new.double()
    _, std, slope = level.stochastic()
    reached = rl.step(level, x, old, noise)
    # log p of the state the rollout reached, under the step of the new prediction and of the old one, times std squared.
    new_mean, old_mean = rl.step(level, x, new, 0 * noise), rl.step(level, x, old, 0 * noise)
    difference = (-(reached - new_mean) ** 2 + (reached - old_mean) ** 2) / (2 * std ** 2)
    square = (new_mean - old_mean) ** 2 / (2 * std ** 2)
    expected = std * (difference + square).flatten(1).mean(1)
    advantage = 1.0
    numbers = rows(level, K, lambda l, k: rl.grpo_numbers(l, advantage, 1e9))
    loss, _ = rl.grpo_loss(new.float(), old.float(), noise.float(), numbers)
    torch.testing.assert_close(loss, (-rl.GRPO_SCALE / abs(slope) * torch.expm1(expected)).float(), atol=2e-6, rtol=1e-2)


@pytest.mark.parametrize('kind', KINDS)
def test_grpo_makes_the_drawn_step_of_a_good_image_more_likely(kind):
    level, old, _, _ = flow_case(kind)
    noise = draw(K, *SHAPE, seed=21)
    advantage = [1.0, -1.0, 1.0, -1.0, 0.0, 2.0]
    numbers = rows(level, K, lambda l, k: rl.grpo_numbers(l, advantage[k], 1e-3))
    new = old.clone().requires_grad_()
    rl.grpo_loss(new, old, noise, numbers)[0].sum().backward()
    # Where a descent step takes the mean of the next state, along the noise that was drawn.
    moved = -new.grad * level.stochastic()[2]
    along = (moved * noise).flatten(1).sum(1).sign().tolist()
    assert along == [1, -1, 1, -1, 0, 1]


def test_grpo_clips_what_has_moved_enough():
    level, old, _, _ = flow_case('flow')
    noise = draw(K, *SHAPE, seed=21)
    slope = level.stochastic()[2]
    # Row 0 moved far toward its good step, row 1 far away from it.
    new = (old + torch.tensor([1, -1, 0, 0, 0, 0]).view(-1, 1, 1, 1) * 0.1 * noise * math.copysign(1, slope)).requires_grad_()
    numbers = rows(level, K, lambda l, k: rl.grpo_numbers(l, 1.0, 1e-6))
    loss, stats = rl.grpo_loss(new, old, noise, numbers)
    loss.sum().backward()
    assert not new.grad[0].any() and new.grad[1].any() and new.grad[2].any()
    assert stats['kept'].tolist() == [0, 0, 1, 1, 1, 1]
    assert rl.grpo_clip(65536) == pytest.approx(2e-6) and rl.grpo_clip(4 * 65536) == pytest.approx(1e-6)


def spin_case(level, moved=0.0, hold=0.9, beta=500.0):
    true, old = draw(4, *SHAPE), draw(4, *SHAPE, seed=1)
    new = (old + moved * draw(4, *SHAPE, seed=2)).requires_grad_()
    return new, old, true, rows(level, 4, lambda l, k: rl.spin_numbers(l, beta, hold, True))


def test_spin_starts_at_log_2():
    new, old, true, numbers = spin_case(level_of('flow', 0.6, 0.5))
    loss, stats = rl.spin_loss(new, old, true, numbers)
    torch.testing.assert_close(loss, torch.full((4,), math.log(2)))
    assert not stats['margin'].any()
    loss.mean().backward()
    # The real image's error goes down.
    winner = (-new.grad * (true - old)).flatten(1).sum(1)[0::2]
    assert (winner > 0).all()


@pytest.mark.parametrize('hold', [0.0, 0.9, 1.0])
def test_spin_loss_is_the_papers_and_the_guard_only_holds_the_loser_back(hold):
    level = level_of('flow', 0.6, 0.5)
    new, old, true, numbers = spin_case(level, moved=0.02, hold=hold, beta=40.0)

    def error(y):
        return (y.double() - true.double()).square().flatten(1).mean(1)

    advantage = error(new) - error(old)
    margin = advantage[0::2] - advantage[1::2]
    expected = -torch.nn.functional.logsigmoid(-20 * margin)
    loss, stats = rl.spin_loss(new, old, true, numbers)
    torch.testing.assert_close(loss[0::2], expected.float(), atol=1e-4, rtol=1e-4)
    (full,) = torch.autograd.grad(expected.sum() / 2, new)
    (guarded,) = torch.autograd.grad(loss.mean(), new)
    torch.testing.assert_close(guarded[0::2], full[0::2], atol=1e-6, rtol=1e-3)
    share = stats['kept'].view(2, 1, 1, 1)
    torch.testing.assert_close(guarded[1::2], share * full[1::2], atol=1e-6, rtol=1e-3)
    products = ((new - true)[0::2] * (new - true)[1::2]).flatten(1).sum(1)
    for i, product in enumerate(products):
        size = (new - true)[2 * i].square().sum()
        wanted = 1 if product <= 0 else min(max((1 - hold) * size / product, 0), 1)
        assert float(stats['kept'][i]) == pytest.approx(float(wanted), abs=1e-4)


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('method', ['art', 'rdm', 'nft'])
def test_what_a_method_teaches_raises_the_reward(method, kind):
    """A free prediction at every step (no network) trained on one group whose reward is the mean of the latents."""
    torch.manual_seed(0)
    schedule = [1.0, 0.8, 0.5, 0]
    levels = [level_of(kind, max(s, 1e-9) if kind != 'eps' else min(s, 0.95), n) for s, n in zip(schedule, schedule[1:])]
    start = levels[0].b * draw(16, *SHAPE)
    bias = [torch.zeros(1, *SHAPE, requires_grad=True) for _ in levels]

    def velocity(x, level, at):
        # The flow to zero from every state, plus what was learned.
        return (x / (level.a + level.b) / level.s + bias[at]) / level.gain

    def native(x, level, at):
        wanted = velocity(x, level, at) * level.gain
        # y of this velocity at this state: x and v determine x0 and n.
        x0 = x / (level.a + level.b) - level.s * wanted
        return level.c * x0 + level.d * (x0 + wanted)

    def rollout():
        x, states = start, []
        for at, level in enumerate(levels):
            y = native(x, level, at)
            states.append((x.detach(), y.detach()))
            x = rl.step(level, x, y)
        return x, states

    with torch.no_grad():
        before = float(rollout()[0].mean())
    optimizer = torch.optim.SGD(bias, lr=0.5)
    for _ in range(6):
        with torch.no_grad():
            final, states = rollout()
            final = final + 0.3 * torch.randn(16, 1, 1, 1)
        rewards = final.flatten(1).mean(1)
        scores = (rewards - rewards.mean()) / rewards.std(unbiased=False)
        if method == 'nft':
            share = rl.nft_share(scores)
        elif method == 'art':
            direction, _ = rl.art_direction(final, rewards)
        else:
            direction, _ = rl.rdm_direction(final, rewards, [rl.View(final, bandwidth=0.5)])
        optimizer.zero_grad()
        for at, (level, (x, old)) in enumerate(zip(levels, states)):
            if method == 'nft':
                noise = torch.randn_like(final)
                x = level.a * final + level.b * noise
                old = native(x, level, at).detach()
                numbers = rows(level, 16, lambda l, k: rl.nft_numbers(l, float(share[k]), True))
                loss, _ = rl.nft_loss(native(x, level, at), old, prediction(level, final, noise), numbers)
            else:
                numbers = rows(level, 16, lambda l, k: rl.direction_numbers(l, True))
                loss, _ = rl.direction_loss(native(x, level, at), old, direction, numbers)
            loss.mean().backward()
        optimizer.step()
    with torch.no_grad():
        assert float(rollout()[0].mean()) > before + 1e-3


def test_the_loss_function_tells_a_rollouts_label_from_an_ordinary_one():
    level = level_of('flow', 0.6, 0.5)
    seen = []
    loss_fn = rl.RLLoss('art', lambda output, label: seen.append(label) or torch.tensor(7.0))
    old, direction = draw(2, *SHAPE), draw(2, *SHAPE, seed=1)
    target, mask = draw(2, *SHAPE), torch.tensor([])
    assert loss_fn(old, (target, mask)) == 7 and len(seen) == 1
    assert loss_fn(old, target) == 7 and len(seen) == 2
    numbers = [rl.direction_numbers(level, True), rl.direction_numbers(level, True)]
    label = rl.label(old, direction, numbers)
    expected = 0.6 * direction.square().mean()
    # A layer chain may return more than the prediction, and in its own dtype.
    for output in (old, (old, torch.zeros(3)), old.half()):
        torch.testing.assert_close(loss_fn(output, label), expected, atol=1e-2, rtol=1e-2)
    assert len(seen) == 2
    table = loss_fn.take()
    assert table[loss_fn.STATS.index('kept')].tolist() == [6, 6]
    assert not loss_fn.take().any()


def test_the_penalty_holds_the_model_near_the_launch_weights():
    level = level_of('eps', 0.6, 0.5)
    loss_fn = rl.RLLoss('art', None)
    old, direction, reference = draw(2, *SHAPE), draw(2, *SHAPE, seed=1), draw(2, *SHAPE, seed=2)
    without = [rl.direction_numbers(level, True)] * 2
    plain = loss_fn(old, rl.label(old, direction, without))
    held = [rl.direction_numbers(level, True, penalty=0.01)] * 2
    loss = loss_fn(old, rl.label(old, direction, held, reference))
    # In terms of the velocity.
    torch.testing.assert_close(loss - plain, 0.01 * level.gain ** 2 * (old - reference).square().mean(), atol=1e-5, rtol=1e-3)
    # An image without a direction is still held.
    held = [rl.direction_numbers(level, False, penalty=0.01)] * 2
    assert loss_fn(old, rl.label(old, direction, held, reference)) > 0


def test_a_direction_is_the_whole_groups_and_short_where_scores_hardly_differ():
    from types import SimpleNamespace

    from utils.rl.run import RLRun
    run = object.__new__(RLRun)
    run.method, run.table = 'art', {'seed': 0}
    run.plan = SimpleNamespace(updates=2, images=2)
    prompt = SimpleNamespace(images=draw(2, *SHAPE), number=0)
    run._point([prompt], torch.tensor([[0.0, 1.0]]), torch.tensor([0.25]))
    # Each of the two updates trains on one of them.
    assert prompt.active.all()
    torch.testing.assert_close(prompt.direction, 0.25 * rl.art_direction(prompt.images, torch.tensor([0.0, 1.0]))[0])
    run.method, run.table = 'rdm', {'kernel': 'gaussian', 'bandwidth': 1.0, 'features_weight': 1.0}
    run.distances = {'latent': 1.0}
    prompt.views = {'latent': (prompt.images, None)}
    run._point([prompt], torch.tensor([[0.0, 1.0]]), torch.tensor([0.25]))
    assert float(prompt.direction.square().mean().sqrt()) == pytest.approx(0.25, abs=1e-5)


class TestObjectives:
    @pytest.mark.parametrize('s, s_next, limit', [(1.0, .964, .100), (.875, .818, .030), (.25, 0, .003)])
    @pytest.mark.parametrize('share, kept', [(0.8, 1), (1.25, 0)])
    def test_an_item_stops_at_the_papers_change_of_the_velocity(self, s, s_next, limit, share, kept):
        level = level_of('v', s, s_next)
        direction, old = draw(1, *SHAPE), draw(1, *SHAPE, seed=1)
        unit = direction / direction.square().mean().sqrt()
        loss, stats = rl.direction_loss(old - unit * share * limit / level.gain, old, unit,
                                        torch.tensor([rl.direction_numbers(level, True)]))
        assert stats['kept'].tolist() == [kept] and bool(loss.any()) == bool(kept)
        assert float(stats['drift']) == pytest.approx(share * limit, rel=1e-3)
        assert float(stats['kl']) == pytest.approx(1e-5 * share ** 2, rel=0.25)

    @pytest.mark.parametrize('kind', KINDS)
    def test_the_drift_is_that_of_the_velocity_for_every_method(self, kind):
        level, old, new, old_v = flow_case(kind, moved=0.1)
        moved = (new * level.gain - old_v).square().flatten(1).mean(1).sqrt()
        other = draw(K, *SHAPE, seed=8)
        for loss, numbers in ((rl.nft_loss, rl.nft_numbers(level, 0.5, True)), (rl.grpo_loss, rl.grpo_numbers(level, 1.0, 1e-3)),
                              (rl.spin_loss, rl.spin_numbers(level, 1.0, 0.9, True)),
                              (rl.direction_loss, rl.direction_numbers(level, True))):
            stats = loss(new, old, other, torch.tensor([numbers] * K))[1]
            torch.testing.assert_close(stats['drift'], moved, atol=1e-5, rtol=1e-3)

    def test_nft_divides_by_the_error_without_a_gradient_and_leaves_out_what_has_no_score(self):
        level, old, new, _ = flow_case('flow', moved=0.3)
        true, new = draw(K, *SHAPE, seed=21), new.requires_grad_()
        numbers = rows(level, K, lambda l, k: rl.nft_numbers(l, 0.8, k != 2))
        loss = rl.nft_loss(new, old, true, numbers)[0]
        assert loss[2] == 0 and (loss[[0, 1, 3, 4, 5]] > 0).all()
        (found,) = torch.autograd.grad(loss.sum(), new)
        slope = level.x0_slope()
        size = math.prod(SHAPE)
        for k in range(K):
            error, moved = slope * (old - true)[k], slope * (new - old)[k].detach()
            expected = sum(share * sign * 2 * side * slope / size / side.abs().mean() for share, sign, side in
                           ((0.8, 1, error + moved), (1 - 0.8, -1, error - moved)))
            torch.testing.assert_close(found[k], 5 * expected * (k != 2), atol=1e-5, rtol=1e-3)

    def test_the_ratio_in_the_log_is_the_whole_one(self):
        """tools/rl_smoke_test.py reads off it that the first training forward repeats the rollout's; a clipped one is
        always small."""
        level, old, _, _ = flow_case('flow')
        noise = draw(K, *SHAPE, seed=21)
        stats = rl.grpo_loss(old + 0.5 * noise, old, noise, rows(level, K, lambda l, k: rl.grpo_numbers(l, 1.0, 1e-6)))[1]
        assert (stats['ratio_change'] > 0.05).all()

    def test_what_spin_says_in_the_log(self):
        """Rows 0 and 2 are real images."""
        level = level_of('flow', 0.6, 0.5)
        _, old, true, numbers = spin_case(level)
        # Better at the first real image, worse at the second; better at the model's own of both.
        share = torch.tensor([0.5, 0.1, -0.1, 0.1]).view(4, 1, 1, 1)
        stats = rl.spin_loss(old + share * (true - old), old, true, numbers)[1]
        assert (stats['winner_gain'] < 0).tolist() == [True, False] and (stats['loser_gain'] < 0).all()
        assert stats['won'].tolist() == [1, 0]

    def test_every_number_is_logged_under_its_own_name(self):
        level = level_of('flow', 0.6, 0.5)
        old, direction, reference = draw(2, *SHAPE), draw(2, *SHAPE, seed=1), draw(2, *SHAPE, seed=2)
        loss_fn = rl.RLLoss('art', None)
        for _ in range(2):
            loss_fn(old + 1e-4, rl.label(old, direction, [rl.direction_numbers(level, True, penalty=0.01)] * 2, reference))
        found = {name: (total / count) for name, (total, count) in zip(loss_fn.STATS, loss_fn.take().tolist()) if count}
        away = (old + 1e-4 - reference).square().flatten(1).mean(1).sqrt().mean()
        assert found == {'drift': pytest.approx(1e-4, rel=1e-2), 'kept': 1, 'reference': pytest.approx(float(away), rel=1e-3),
                         'kl': pytest.approx(rl.direction_numbers(level, True)[2] * 1e-8, rel=2e-2)}

    def test_the_loss_scaler_and_the_trailing_dimension_of_a_model_are_minded(self):
        level = level_of('flow', 0.6, 0.5)
        old, direction = draw(2, *SHAPE), draw(2, *SHAPE, seed=1)
        label = rl.label(old, direction, [rl.direction_numbers(level, True)] * 2)
        plain = rl.RLLoss('art', None)(old, label)
        model = types.SimpleNamespace(loss_scaler=types.SimpleNamespace(scale_loss=lambda loss: 8 * loss))
        assert rl.RLLoss('art', None, model)(old, label) == 8 * plain
