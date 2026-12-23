"""The mathematics of the [rl] methods: which way each image should move, and the loss that moves the model there.

Every model is written the same way (utils/preview.py reads the numbers off its own prepare_inputs): the state is
x = a x0 + b n and the layers predict y = c x0 + d n, for the clean latents x0 and unit noise n. With D = a d - b c,

    x0 = (d x - b y) / D        n = (a y - c x) / D        s = b / (a + b)        v = n - x0

x / (a + b) = (1 - s) x0 + s n is a flow path with velocity v, so what a paper writes for a flow model holds for v and s.
At a fixed state a change of y changes v by gain = (a + b) / D times as much, x0 by -b / D and n by a / D. That is all the
losses need: they work on differences of y in the layout the model trains on, whatever that is.

A training item is one state of one image. Its label is a tuple of tensors (label() below): what the rollout's weights
predicted there, a second tensor (a direction, the noise of a step or the true target, by the method), a row of numbers,
and the prediction of the launch weights when a penalty holds the model near them.
"""

import dataclasses
import math

import torch
from torch.nn import functional as F

METHODS = ('rdm', 'art', 'nft', 'grpo', 'spin')
# The methods that move an image's prediction along a direction read off its whole group.
DIRECTION_METHODS = ('rdm', 'art')

# The reference step the trust region of art and rdm is measured with: the noise level of a Flow-SDE step.
TRUST_NOISE = 0.8
TRUST_LIMIT = 1e-5
# grpo: the share of the next step's noise that is drawn anew, and the clip range at 65536 numbers per image.
GRPO_NOISE = 0.8
GRPO_CLIP = 2e-6
GRPO_CLIP_ELEMENTS = 65536
# grpo: 1 + 0.7^2 / 2, the slope of the authors' steps, so that their learning rates carry over.
GRPO_SCALE = 1.245
NFT_CLIP = 5.0
NFT_FLOOR = 1e-5
RMS_FLOOR = 1e-12
# First in every label of a rollout: the loss function tells it from the label of an ordinary (evaluation) batch by it.
MARK = 0x524C
# A state with a larger share of noise than this counts as pure noise.
FIRST_STEP = 0.999


@dataclasses.dataclass(frozen=True)
class Level:
    """The numbers of one step of the sampler: x = a x0 + b n, y = c x0 + d n, and (a, b) of the state it leads to."""
    a: float
    b: float
    c: float
    d: float
    a_next: float = 1.0
    b_next: float = 0.0

    @property
    def determinant(self):
        return self.a * self.d - self.b * self.c

    @property
    def s(self):
        return self.b / (self.a + self.b)

    @property
    def s_next(self):
        return self.b_next / (self.a_next + self.b_next)

    @property
    def gain(self):
        """How much the velocity changes with the model's output."""
        return (self.a + self.b) / self.determinant

    def split(self, x, y):
        """(x0, n) of a state and the prediction there."""
        return (self.d * x - self.b * y) / self.determinant, (self.a * y - self.c * x) / self.determinant

    def x0_slope(self):
        return -self.b / self.determinant

    def trust(self):
        """(c, var): a change of the velocity with mean square E moves the reference step's mean by kl = c^2 E / (2 var) of
        that step's own noise."""
        dt = abs(self.s_next - self.s)
        # At s = 1 the noise of a step is this fraction itself. Samplers start a little below 1, some at 0.9999, where the
        # other formula is far too wide.
        if self.s > FIRST_STEP:
            return dt, TRUST_NOISE ** 2
        return dt * (1 + TRUST_NOISE ** 2 / 2), TRUST_NOISE ** 2 * self.s / (1 - self.s) * dt

    def stochastic(self, noise=GRPO_NOISE):
        """(B, std, k) of a step that draws part of its noise anew: x' = a' x0 + B n + std z, with as much noise in all as
        the plain step (B^2 + std^2 = b'^2), and k = d x' / d y. k keeps its sign."""
        std = self.b_next * math.sin(noise * math.pi / 2)
        kept = self.b_next * math.cos(noise * math.pi / 2)
        return kept, std, (kept * self.a - self.a_next * self.b) / self.determinant


def step(level, x, y, noise=None):
    """The next state. With `noise` (unit, drawn anew) the step is grpo's stochastic one."""
    x0, n = level.split(x, y)
    if noise is None:
        return level.a_next * x0 + level.b_next * n
    kept, std, _ = level.stochastic()
    return level.a_next * x0 + kept * n + std * noise


def usable(rewards):
    """[K] bool, whether each image of the group can say something: it has a score, another image has one too, and they are
    not all the same. Read off the rewards, as rounding would turn equal ones into a direction of full size."""
    known = torch.isfinite(rewards)
    values = rewards[known]
    if len(values) < 2 or values.max() == values.min():
        return torch.zeros_like(known)
    return known


def group_weights(rewards, active):
    """The weight of each image in its group's direction, float64 [K]: positive above the mean, summing to 0."""
    values = torch.where(active, rewards.double(), torch.zeros((), dtype=torch.float64))
    count = int(active.sum())
    deviation = torch.where(active, values - values.sum() / count, torch.zeros_like(values))
    return deviation / ((count - 1) * deviation.abs().sum() / count)


def _unit_rms(direction, active):
    """The whole group scaled to a root mean square of 1, so that an image whose own direction is weak keeps a weak one."""
    size = direction[active].square().mean().sqrt()
    return direction / size.clamp(min=RMS_FLOOR)


def art_direction(latents, rewards):
    """(directions [K, ...], active [K]) from the group's clean latents: the covariance of the reward and the image, the
    same for every image of the group."""
    active = usable(rewards)
    if not active.any():
        return torch.zeros_like(latents), active
    weights = group_weights(rewards, active)
    direction = torch.einsum('k,k...->...', weights, latents.double())
    direction = direction / direction.square().mean().sqrt().clamp(min=1e-5)
    return direction.float().expand_as(latents).clone(), active


def pair_distances(features):
    """The distances between the images of a group, per square root of the number of features, float64 [K (K - 1) / 2]."""
    flat = features.flatten(1).double()
    return torch.pdist(flat) / math.sqrt(flat.shape[1])


def kernel_direction(features, weights, bandwidth=None):
    """The way each image's features should go, float64: toward the images with a positive weight and away from the others,
    the near ones counting more. Without a bandwidth the kernel is linear and all images go the same way."""
    flat = features.flatten(1).double()
    if bandwidth is None:
        return (weights @ flat).expand_as(flat).reshape(features.shape)
    # Distances per sqrt(number of features), as the bandwidth is measured.
    scale = bandwidth * math.sqrt(flat.shape[1])
    similarity = torch.exp(-torch.cdist(flat, flat, compute_mode='donot_use_mm_for_euclid_dist').square() / (2 * scale ** 2))
    pull = similarity * weights / scale ** 2
    return (pull @ flat - pull.sum(1, keepdim=True) * flat).reshape(features.shape)


@dataclasses.dataclass
class View:
    """The images of a group as one set of features: [K, ...], the way back to a change of the latents, and the kernel's
    bandwidth (None: linear)."""
    features: torch.Tensor
    pull_back: object = None
    bandwidth: float | None = None
    weight: float = 1.0


def rdm_direction(latents, rewards, views):
    """(directions [K, ...], active [K]): each view's kernel direction taken back to the latents, brought to the same size
    and added."""
    active = usable(rewards)
    total = torch.zeros_like(latents, dtype=torch.float64)
    if not active.any():
        return total.float(), active
    weights = group_weights(rewards, active)
    for view in views:
        change = kernel_direction(view.features, weights, view.bandwidth)
        change = change if view.pull_back is None else view.pull_back(change)
        change = change.reshape(latents.shape).double() * active.view(-1, *[1] * (latents.dim() - 1))
        total += view.weight * _unit_rms(change, active)
    return _unit_rms(total, active).float(), active


def grpo_clip(elements):
    """The clip range of the ratio for an image of this many numbers: it is a mean over them, so it varies less the more
    there are."""
    return GRPO_CLIP * math.sqrt(GRPO_CLIP_ELEMENTS / elements)


def nft_share(scores):
    """r in 0..1 from the scores of a group's images: how far the image counts as a good one."""
    return 0.5 + scores.clamp(-NFT_CLIP, NFT_CLIP) / (2 * NFT_CLIP)


def label(old, second, numbers, reference=None):
    """The label tuple. old, second and reference [B, ...] are in the layout of the model's target; numbers is a list of B
    rows as the method's *_numbers below makes them."""
    mark = torch.tensor([MARK], dtype=torch.int32)
    reference = torch.zeros(0) if reference is None else reference.float()
    return mark, old.float(), second.float(), torch.tensor(numbers, dtype=torch.float32), reference


def is_label(value):
    return (isinstance(value, (tuple, list)) and len(value) == 5 and value[0].dtype == torch.int32
            and value[0].numel() == 1 and int(value[0]) == MARK)


def direction_numbers(level, active, eta=1.0, penalty=0.0):
    c, var = level.trust()
    return [level.s, level.gain, c * c / (2 * var), float(active) * eta, float(active), penalty]


def nft_numbers(level, share, active, beta=1.0, penalty=0.0):
    return [level.x0_slope(), level.gain, share, beta, float(active), penalty]


def grpo_numbers(level, advantage, clip, penalty=0.0):
    _, _, slope = level.stochastic()
    return [slope, level.gain, advantage, clip, 1.0, penalty]


def spin_numbers(level, beta, hold, active, penalty=0.0):
    return [beta, level.gain, hold, 0.0, float(active), penalty]


def _mean(x):
    return x.flatten(1).mean(1)


def direction_loss(y, old, direction, numbers):
    """art and rdm: toward the prediction of the rollout's weights moved a step along the direction. An item whose prediction
    has already left the trust region and still moves outward is left out until the next rollout."""
    s, gain, trust, eta, active = numbers.unbind(1)[:5]
    shape = [-1] + [1] * (y.dim() - 1)
    moved = y - old
    left = moved + direction * (eta / gain).view(shape)
    drift = gain ** 2 * _mean(moved.detach() ** 2)
    outward = -_mean(moved.detach() * left.detach()) > 0
    kl = trust * drift
    keep = active * ~((kl >= TRUST_LIMIT) & outward)
    return keep * s * gain ** 2 * _mean(left ** 2), {'drift': drift.sqrt(), 'kl': kl, 'kept': keep}


def nft_loss(y, old, true, numbers):
    """nft: a good image (share near 1) pulls the prediction toward itself, a bad one pushes it away, both seen from the
    slowly following copy of the weights that made the images."""
    slope, gain, share, beta, active = numbers.unbind(1)[:5]
    shape = [-1] + [1] * (y.dim() - 1)
    error = slope.view(shape) * (old - true)
    moved = (slope * beta).view(shape) * (y - old)
    loss = 0
    for part, side in ((share, error + moved), (1 - share, error - moved)):
        weight = side.detach().abs().flatten(1).double().mean(1).clamp(min=NFT_FLOOR).float()
        loss = loss + part * _mean(side ** 2) / weight
    drift = (gain ** 2 * _mean((y - old).detach() ** 2)).sqrt()
    return active * NFT_CLIP / beta * loss, {'drift': drift, 'kept': active}


def grpo_loss(y, old, noise, numbers):
    """grpo: makes the drawn step of a good image more likely. The log ratio is the linear part of the true one (GRPO-Guard),
    without the term that pulls every ratio below 1, and each step pulls with the same strength."""
    slope, gain, advantage, clip = numbers.unbind(1)[:4]
    ratio = torch.expm1(slope.double() * _mean((y - old).double() * noise.double()))
    clipped = torch.maximum(torch.minimum(ratio, clip.double()), -clip.double())
    weight = GRPO_SCALE / slope.double().abs()
    # Without the constant -advantage of ratio 1, which has no gradient and drowns the rest.
    loss = weight * torch.maximum(-advantage * ratio, -advantage * clipped)
    drift = (gain ** 2 * _mean((y - old).detach() ** 2)).sqrt()
    inside = (ratio.detach().abs() <= clip).float()
    return loss.float(), {'drift': drift, 'ratio_change': ratio.detach().abs().float(), 'kept': inside}


def spin_loss(y, old, true, numbers):
    """spin: rows 0, 2, .. are real images and rows 1, 3, .. the opponent's own for the same caption. The model has to get
    better at the real one, against the opponent, than at the opponent's. The push away from the opponent's image is held
    back per pair where it would make the real one worse (SDPO)."""
    beta, gain, hold, _, active = numbers.unbind(1)[:5]
    # The error now less the opponent's, without subtracting two nearly equal means.
    gained = _mean((y - old) * (y + old - 2 * true))
    winner, loser = gained[0::2], gained[1::2]
    with torch.no_grad():
        error = (y - true).flatten(1).double()
        dot = (error[0::2] * error[1::2]).sum(1)
        limit = (1 - hold[0::2]) * error[0::2].square().sum(1) / dot.clamp(min=1e-30)
        share = torch.where(dot > 0, limit.clamp(0, 1), torch.ones_like(limit)).float()
    margin = winner - (loser.detach() + share * (loser - loser.detach()))
    loss = F.softplus(beta[0::2] / 2 * margin) * active[0::2]
    drift = (gain ** 2 * _mean((y - old).detach() ** 2)).sqrt()
    stats = {'drift': drift, 'margin': margin.detach(), 'winner_gain': winner.detach(), 'loser_gain': loser.detach(),
             'kept': share, 'won': (margin.detach() < 0).float()}
    # One number per row, as the others have: the mean over the rows is the mean over the pairs.
    return loss.repeat_interleave(2), stats


LOSSES = {'rdm': direction_loss, 'art': direction_loss, 'nft': nft_loss, 'grpo': grpo_loss, 'spin': spin_loss}


class RLLoss:
    """The loss function of the pipeline in an [rl] run. Labels that are not a rollout's (evaluation) go to the model's own
    loss function. Runs on the last stage; what it saw is collected there for the log."""

    # In the order they are reduced over the GPUs.
    STATS = ('drift', 'kl', 'kept', 'ratio_change', 'margin', 'winner_gain', 'loser_gain', 'won', 'reference')

    def __init__(self, method, model_loss, model=None):
        self.method = method
        self.model_loss = model_loss
        self.model = model
        self.collected = {}

    def __call__(self, output, label):
        if not is_label(label):
            return self.model_loss(output, label)
        from utils.model_teacher import fit_trailing_dim
        _, old, second, numbers, reference = label
        output = output if torch.is_tensor(output) else output[0]
        with torch.autocast(output.device.type, enabled=False):
            y = fit_trailing_dim(output, old).float()
            loss, stats = LOSSES[self.method](y, old, second, numbers)
            if reference.numel():
                away = numbers[:, 1] ** 2 * _mean((y - reference) ** 2)
                loss = loss + numbers[:, -1] * away
                stats['reference'] = away.detach().sqrt()
            loss = loss.mean()
        for name, value in stats.items():
            total, count = self.collected.get(name, (0, 0))
            self.collected[name] = total + value.detach().double().sum(), count + len(value)
        scaler = getattr(self.model, 'loss_scaler', None)
        return loss if scaler is None else scaler.scale_loss(loss)

    def take(self):
        """[len(STATS), 2] float64 sums and counts since the last call."""
        table = torch.zeros(len(self.STATS), 2, dtype=torch.float64)
        for i, name in enumerate(self.STATS):
            if name in self.collected:
                total, count = self.collected[name]
                table[i, 0], table[i, 1] = float(total), count
        self.collected = {}
        return table
