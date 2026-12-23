"""The loss function of the pipeline in a [turbo] run, on the last stage.

Every model is written as in utils/rl/objectives.py: the state is x = a x0 + b n and the layers predict y = c x0 + d n, so at a
fixed state x0 changes by -b / (a d - b c) for each unit of y. A training item's label is a tuple of tensors whose first says
which kind it is:

    linear      the gradient of the loss with respect to y is known already ([turbo] method = 'dmd')
    mse         a target for y (the auxiliary network of dmd, piflow)
    perceptual  what the loss needs to make the picture y stands for and compare it (pfm)
    gmflow      states on the way of a mixture policy and the teacher's velocity at each (piflow with policy = 'gmflow')
"""

import torch

from utils import fp8_training

# First in every label of a [turbo] run: the loss function tells it from the label of an ordinary (evaluation) batch by it.
MARK = 0x5442
LINEAR, MSE, PERCEPTUAL, GMFLOW = range(4)


def _marked(kind, *tensors):
    return torch.tensor([MARK, kind], dtype=torch.int32), *tensors


def linear_label(gradient, values):
    """gradient [B, ...], of the mean over the batch's elements, in the target's layout. values [B]: what the log shows as the
    loss of each row."""
    return _marked(LINEAR, gradient.float(), torch.as_tensor(values, dtype=torch.float32))


def mse_label(target, weights):
    """weights [B]: what each row's mean square counts for."""
    return _marked(MSE, target.float(), torch.as_tensor(weights, dtype=torch.float32))


def is_label(value):
    return (isinstance(value, (tuple, list)) and len(value) > 1 and torch.is_tensor(value[0]) and value[0].dtype == torch.int32
            and value[0].numel() == 2 and int(value[0][0]) == MARK)


def with_gradient(value, y, gradient):
    """A loss with this value whose gradient with respect to y is `gradient`."""
    line = (y * gradient).sum()
    # In this order: what is added to the value is exactly 0, however large the line is.
    return value.to(line) + (line - line.detach())


class TurboLoss:
    """Labels that are not this run's (evaluation) go to the model's own loss function. What it saw is collected for the log,
    apart for the two networks of dmd."""

    # In the order they are reduced over the GPUs.
    STATS = ('fake_loss', 'lpips', 'lpips_crop', 'dino', 'latent_mse', 'dm_rms', 'ca_rms', 'normalizer', 'x0_std',
             'x0_mean', 'x0_spread', 'teacher_gap')

    def __init__(self, model_loss, model=None):
        self.model_loss = model_loss
        self.model = model
        # The second network of dmd is being trained.
        self.on_fake = False
        # utils.turbo.picture_loss.PictureLoss, for pfm.
        self.pictures = None
        # utils.turbo.mixture.MixtureLoss, for piflow with policy = 'gmflow'.
        self.gmflow = None
        self.stats = self.STATS
        self.collected = {}

    def note(self, name, total, count):
        before, seen = self.collected.get(name, (0, 0))
        self.collected[name] = before + torch.as_tensor(total).detach().double().cpu(), seen + count

    def __call__(self, output, label):
        if not is_label(label):
            return self.model_loss(output, label)
        from utils.model_teacher import fit_trailing_dim
        kind, rest = int(label[0][1]), label[1:]
        output = output if torch.is_tensor(output) else output[0]
        with torch.autocast(output.device.type, enabled=False), fp8_training.teacher_run():
            if kind == LINEAR:
                gradient, values = rest
                y = fit_trailing_dim(output, gradient).float()
                loss = with_gradient(values.mean(), y, gradient / y.numel())
            elif kind == MSE:
                target, weights = rest
                y = fit_trailing_dim(output, target).float()
                loss = (weights * ((y - target) ** 2).flatten(1).mean(1)).mean()
            elif kind == PERCEPTUAL:
                loss = self.pictures(output, rest, self.note)
            else:
                loss = self.gmflow(output, rest, self.note)
        if self.on_fake:
            self.note('fake_loss', loss.detach(), 1)
        scaler = getattr(self.model, 'loss_scaler', None)
        return loss if scaler is None else scaler.scale_loss(loss)

    def take(self):
        """[len(stats), 2] float64 sums and counts since the last call."""
        table = torch.zeros(len(self.stats), 2, dtype=torch.float64)
        for i, name in enumerate(self.stats):
            if name in self.collected:
                table[i, 0], table[i, 1] = self.collected[name]
        self.collected = {}
        return table
