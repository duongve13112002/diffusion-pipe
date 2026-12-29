"""A reward that learns during the run: how much an image looks like the dataset's own pictures.

A frozen vision network turns pictures into features. A small head on top of them learns to tell the dataset's pictures
from the ones the model makes, and its output for an image is the reward. While the model learns to please the head, the
head goes on learning from the model's new images, so a trick that fooled it once stops paying off.

Whatever differs between the two sides besides how the pictures look is a shortcut the head would take. So both go through
one function (_tokens), with the size, the uint8 rounding and the VAE they share; the head trains on pairs of an image and
the dataset's picture for the same prompt, which keeps subject matter and shape equal on both sides; and it is measured on
prompts it never trained on."""

import copy
import dataclasses
import hashlib
import math

import torch
import torch.nn.functional as F
from torch import nn

from utils.common import DTYPE_MAP, warn_ignored
from utils.rl.rewards.base import Reward, group_statistics

LOSSES = ('hinge', 'logistic', 'pairwise')
DTYPES = ('auto', 'float32', 'bfloat16', 'float16')
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
HALF = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
# The backbones it can read, by the model_type of their config: the class, the mean and standard deviation of the pixels
# they were trained on, and whether the first token is the one for the whole picture (SigLIP pools one instead).
BACKBONES = {
    'dinov2': ('Dinov2Model', IMAGENET, True),
    'dinov2_with_registers': ('Dinov2WithRegistersModel', IMAGENET, True),
    'dinov3_vit': ('DINOv3ViTModel', IMAGENET, True),
    'siglip': ('SiglipVisionModel', HALF, False),
    'siglip_vision_model': ('SiglipVisionModel', HALF, False),
}
# One prompt in this many is kept from the head and only used to measure it.
HELD_OUT = 8
# The warm-up is spread over this many rollouts: more pictures than one has, at the price of a second one.
WARMUP_ROLLOUTS = 2
# Warm-up rollouts in a row without a single picture of the dataset, after which the run stops instead of waiting forever.
PATIENCE = 8


def _digest(*parts):
    """A number in [0, 2^63) that depends on the parts only, unlike hash(), which differs from process to process."""
    text = '\0'.join(str(part) for part in parts)
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), 'big') >> 1


class Adversarial(Reward):
    """A small classifier (the head) on frozen image features, trained during the run to tell the dataset's pictures from
    the model's; its score, higher for what looks like the dataset, is the reward.

    While `ready` is false the head knew too little when it gave the last scores: the caller then calls score() and learn()
    on the rollouts as usual, but does not train the model on them.

    Every replica holds the features of all replicas' images, so all draw the same minibatches, each works out its share of
    the gradient, and the sum of these is the gradient of the whole. The result does not depend on the number of replicas,
    and neither does the saved state."""

    defaults = {
        'weight': 0.5,
        'backbone': 'facebook/dinov2-base',
        'size': 518,
        'dtype': 'auto',
        'feature_batch_size': 16,
        'frames': 4,
        'offload': False,
        'patches': 64,
        'cls_weight': 0.7,
        'hidden': 512,
        'loss': 'hinge',
        'head_lr': 1e-4,
        'head_steps': 4,
        'head_batch_size': 64,
        'warmup_steps': 100,
        'buffer_rollouts': 4,
        'r1': 0.0,
        'std_floor': 0.05,
    }
    needs_real_images = True

    def __init__(self, table, name):
        super().__init__(table, name)
        self.backbone_name = table['backbone']
        if not isinstance(self.backbone_name, str) or not self.backbone_name:
            raise ValueError(f'{name}: backbone must be a Hub id or a folder, got {self.backbone_name!r}')
        self.size = self._integer('size', 32)
        self.feature_batch_size = self._integer('feature_batch_size', 1)
        self.frames = self._integer('frames', 1)
        self.patches = self._integer('patches', 1)
        self.hidden = self._integer('hidden', 1)
        self.head_steps = self._integer('head_steps', 1)
        self.head_batch_size = self._integer('head_batch_size', 1)
        self.warmup_steps = self._integer('warmup_steps', 0)
        self.buffer_rollouts = self._integer('buffer_rollouts', 1)
        self.head_lr = self._number('head_lr', above=0)
        self.r1 = self._number('r1', least=0)
        self.std_floor = self._number('std_floor', above=0)
        self.cls_weight = self._number('cls_weight', least=0, most=1)
        self.loss = self._choice('loss', LOSSES)
        self.dtype = self._choice('dtype', DTYPES)
        self.offload = table['offload']
        if not isinstance(self.offload, bool):
            raise ValueError(f'{name}: offload must be true or false, got {self.offload!r}')
        if self.cls_weight == 1:
            if self.patches != self.defaults['patches']:
                warn_ignored(f'[rl.{name}] patches does nothing with cls_weight = 1 and is ignored: only the feature of '
                             'the whole picture counts')
            self.patches = 0
        self.steps = 0
        self.idle = 0
        self.buffer = []
        self.released = set()
        self._scored = None
        self._start()

    def _integer(self, key, least):
        value = self.table[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < least:
            raise ValueError(f'{self.name}: {key} must be a whole number of at least {least}, got {value!r}')
        return value

    def _number(self, key, least=None, above=None, most=None):
        value = self.table[key]
        allowed = ' and '.join(
            f'{text} {bound}' for text, bound in (('at least', least), ('above', above), ('at most', most))
            if bound is not None)
        if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                or least is not None and value < least or above is not None and value <= above
                or most is not None and value > most):
            raise ValueError(f'{self.name}: {key} must be a number {allowed}, got {value!r}')
        return float(value)

    def _choice(self, key, allowed):
        value = self.table[key]
        if value not in allowed:
            raise ValueError(f'{self.name}: {key} must be one of {", ".join(allowed)}, got {value!r}')
        return value

    @property
    def warm(self):
        return self.steps >= self.warmup_steps

    def _start(self):
        """Before the first score of a run or of a resumed one."""
        # Whether the scores last given out may train the model. learn() may end the warm-up, but not for scores that the
        # head gave before it, so this changes in score() only.
        self.ready = self.warm
        self._metrics = {'warmup': float(not self.ready)}

    def prepare(self, context):
        """Loads the backbone."""
        super().prepare(context)
        self.device = torch.device(context.device)
        if self.offload and self.device.type == 'cpu':
            warn_ignored(f'[rl.{self.name}] offload does nothing on a CPU and is ignored')
            self.offload = False
        self._load_backbone()

    def join(self, context):
        """Makes the head, the same on every replica."""
        # The replicas must agree on the seed: it chooses the prompts held out and the minibatches.
        seed = torch.tensor([context.seed % 2**31 if context.rank == 0 else 0], dtype=torch.int64)
        self.seed = int(context.all_reduce(seed)[0])
        self.generator = torch.Generator().manual_seed(_digest(self.seed, 'minibatches'))

        # float32, whatever the backbone runs in: in bfloat16 a step of 1e-4 rounds to nothing for the larger weights.
        initial = torch.Generator().manual_seed(_digest(self.seed, 'head'))
        layers = [nn.utils.skip_init(nn.Linear, *shape, dtype=torch.float32)
                  for shape in ((self.width, self.hidden), (self.hidden, 1))]
        with torch.no_grad():
            for layer in layers:
                bound = layer.in_features ** -0.5
                for parameter in layer.parameters():
                    parameter.uniform_(-bound, bound, generator=initial)
                    if context.rank != 0:
                        parameter.zero_()
                    context.all_reduce(parameter)
        self.head = nn.Sequential(layers[0], nn.GELU(), layers[1]).to(self.device)
        self.optimizer = torch.optim.Adam(self.head.parameters(), lr=self.head_lr, betas=(0.5, 0.999))
        # What each token counts for in the score and in the loss: the whole picture, then the patches.
        self.token_weights = torch.tensor(
            [self.cls_weight] + [(1 - self.cls_weight) / max(self.patches, 1)] * self.patches, device=self.device)

    def _load_backbone(self):
        import transformers

        try:
            model_type = transformers.AutoConfig.from_pretrained(self.backbone_name).model_type
            if model_type not in BACKBONES:
                raise ValueError(f'it is a {model_type!r} model, and only these work: {", ".join(BACKBONES)}')
            class_name, (mean, std), self.has_cls = BACKBONES[model_type]
            dtype = self.dtype
            if dtype == 'auto':
                dtype = 'float32' if self.device.type == 'cpu' else 'bfloat16'
            backbone = getattr(transformers, class_name).from_pretrained(self.backbone_name, dtype=DTYPE_MAP[dtype])
        except Exception as error:
            raise RuntimeError(
                f'[rl.{self.name}] could not load the backbone {self.backbone_name!r}: {error}') from error
        self.backbone = backbone.eval().requires_grad_(False)
        if not self.offload:
            self.backbone.to(self.device)
        config = backbone.config
        patch = config.patch_size
        self.patch = patch if isinstance(patch, int) else patch[0]
        self.registers = getattr(config, 'num_register_tokens', 0) or 0
        self.width = config.hidden_size
        self.mean = torch.tensor(mean, device=self.device).view(3, 1, 1)
        self.std = torch.tensor(std, device=self.device).view(3, 1, 1)
        # Tells one set of weights from another wherever it was loaded from: a head is worth nothing on other features.
        digest = hashlib.blake2b(digest_size=8)
        for parameter in backbone.parameters():
            if parameter.ndim == 1:
                digest.update(parameter.detach().cpu().to(torch.bfloat16).view(torch.int16).numpy().tobytes())
        self.layout = {'backbone': model_type, 'weights': digest.hexdigest(), 'size': self.size,
                       'patches': self.patches, 'width': self.width, 'hidden': self.hidden}

    def _sides(self, height, width):
        """The size a picture is looked at: the same shape, an area of about size x size, whole patches."""
        scale = self.size / math.sqrt(height * width) / self.patch
        return tuple(max(1, round(side * scale)) * self.patch for side in (height, width))

    def _choose(self, prompt, rollout, frames, positions):
        """Which frames of a picture and which of their patches the head gets to see. It depends on the prompt and the
        rollout only, so the images of a prompt and the dataset's picture for it are compared in the same places."""
        generator = torch.Generator().manual_seed(_digest(self.seed, rollout, prompt))
        chosen = torch.randperm(frames, generator=generator)[:self.frames].sort().values
        total = len(chosen) * positions
        if total >= self.patches:
            places = torch.randperm(total, generator=generator)[:self.patches]
        else:
            places = torch.randint(total, (self.patches,), generator=generator)
        return chosen.tolist(), places

    @torch.no_grad()
    def _tokens(self, images, prompts, rollout, may_leave=True):
        """What the head sees of each uint8 [F, H, W, 3] picture, for scoring and for training alike: float16
        [n, 1 + patches, width] on the CPU, the feature of the whole picture (the mean over the frames of a video) and
        those of a few patches (from all the frames), each token scaled to a mean square of 1. `may_leave`: end at SIGTERM,
        where all ranks look out for one that does."""
        tokens = torch.zeros(len(images), 1 + self.patches, self.width, device=self.device)
        # The frames to run, by size: [(image, number of its frame, the frame, how many it has, which patches)].
        sizes = {}
        for index, (image, prompt) in enumerate(zip(images, prompts)):
            height, width = self._sides(*image.shape[1:3])
            chosen, places = self._choose(prompt, rollout, len(image), height * width // self.patch**2)
            for number, frame in enumerate(chosen):
                sizes.setdefault(tuple(image.shape[1:3]), []).append(
                    (index, number, image[frame], len(chosen), places))
        if self.offload:
            self.backbone.to(self.device)
        for size, frames in sizes.items():
            sides = self._sides(*size)
            positions = sides[0] * sides[1] // self.patch**2
            for start in range(0, len(frames), self.feature_batch_size):
                if may_leave:
                    self.context.leave_on_sigterm()
                part = frames[start:start + self.feature_batch_size]
                whole, patches = self._backbone_features(torch.stack([frame for _, _, frame, _, _ in part]), sides)
                assert patches.shape[1] == positions
                for row, (index, number, _, count, places) in enumerate(part):
                    tokens[index, 0] += whole[row] / count
                    slots = (places // positions == number).nonzero().flatten()
                    tokens[index, 1 + slots.to(self.device)] = patches[row, (places[slots] % positions).to(self.device)]
        if self.offload:
            self.backbone.to('cpu')
        return (F.normalize(tokens, dim=-1) * math.sqrt(self.width)).to('cpu', torch.float16)

    def _backbone_features(self, pictures, sides):
        """uint8 [n, H, W, 3] -> the features of the whole pictures [n, width] and of their patches [n, patches, width]."""
        pixels = pictures.to(self.device).permute(0, 3, 1, 2).float() / 255
        pixels = F.interpolate(pixels, size=sides, mode='bicubic', antialias=True).clamp(0, 1)
        pixels = ((pixels - self.mean) / self.std).to(self.backbone.dtype)
        if self.has_cls:
            hidden = self.backbone(pixels).last_hidden_state.float()
            return hidden[:, 0], hidden[:, 1 + self.registers:]
        out = self.backbone(pixels, interpolate_pos_encoding=True)
        return out.pooler_output.float(), out.last_hidden_state.float()

    def _logits(self, tokens):
        """The head's output for each token, [n, 1 + patches]."""
        return self.head(tokens.to(self.device, torch.float32)).squeeze(-1)

    @torch.no_grad()
    def _scores(self, tokens):
        """The score of each picture, on the CPU; NaN where the features are not finite."""
        parts = [self._logits(part) @ self.token_weights for part in tokens.split(256)]
        return torch.cat(parts).cpu() if parts else torch.zeros(0)

    def _prompt_names(self, batch):
        """What tells the prompts apart: batch.extra['prompt_ids'] if the caller fills it in (a stable name of the dataset
        item), else the caption, in which the order of the tags does not count."""
        if (names := batch.extra.get('prompt_ids')) is not None:
            return [str(name) for name in names]
        names = [''] * len(batch.real)
        for caption, group in zip(batch.captions, batch.groups.tolist()):
            names[group] = ','.join(sorted(tag.strip().lower() for tag in caption.split(',')))
        return names

    def _own(self, batch):
        """The part of a batch applies_to names: the head sees and learns nothing else."""
        rows = self.chosen(batch).nonzero().flatten().tolist()
        images, captions, references = ([column[i] for i in rows] for column in (batch.images, batch.captions, batch.references))
        return dataclasses.replace(batch, images=images, captions=captions, references=references, groups=batch.groups[rows])

    def score(self, batch):
        self.ready = self.warm
        everything, chosen = torch.full((len(batch),), float('nan')), self.chosen(batch)
        batch = self._own(batch)
        names = self._prompt_names(batch)
        with torch.autocast(self.device.type, enabled=False):
            tokens = self._tokens(batch.images, [names[group] for group in batch.groups.tolist()], batch.rollout)
            # Kept for learn(), with the pictures they belong to.
            self._scored = (batch.rollout, batch.images, tokens)
            everything[chosen] = self._scores(tokens)
        return everything

    def _image_tokens(self, batch, names):
        """The tokens of the batch's images: the ones score() has worked out, or anew if it was given others."""
        rollout, images, tokens = self._scored or (None, [], None)
        self._scored = None
        rows = {id(image): row for row, image in enumerate(images)}
        if rollout == batch.rollout and all(id(image) in rows for image in batch.images):
            return tokens[[rows[id(image)] for image in batch.images]]
        return self._tokens(batch.images, [names[group] for group in batch.groups.tolist()], batch.rollout, may_leave=False)

    def _pairs(self, batch):
        """For learning, which ends with the step: SIGTERM waits until the ranks ask each other about it then.
        This replica's images that have a picture of the dataset to be compared with: the tokens of the images, those
        of the pictures, the number of each image's picture, and each picture's prompt."""
        batch = self._own(batch)
        names = self._prompt_names(batch)
        groups = batch.groups.tolist()
        for image, group in zip(batch.images, groups):
            real = batch.real[group]
            if real is not None and real.shape != image.shape:
                raise ValueError(
                    f'[rl.{self.name}] the picture of the dataset is {tuple(real.shape)} and the image made for the same '
                    f'prompt {tuple(image.shape)}: the head would tell them apart by their size')
        images = self._image_tokens(batch, names)
        having = [number for number in sorted(set(groups)) if batch.real[number] is not None]
        pictures = self._tokens([batch.real[number] for number in having], [names[number] for number in having],
                                batch.rollout, may_leave=False)
        # One picture that is not finite would spoil the head for good.
        good = pictures.isfinite().all(dim=(1, 2))
        having, pictures = [number for number, fine in zip(having, good.tolist()) if fine], pictures[good]
        place = {number: index for index, number in enumerate(having)}
        finite = images.isfinite().all(dim=(1, 2)).tolist()
        rows = [row for row, group in enumerate(groups) if finite[row] and group in place]
        return (images[rows], pictures, torch.tensor([place[groups[row]] for row in rows], dtype=torch.int64),
                torch.tensor([_digest(self.seed, names[number]) for number in having], dtype=torch.int64))

    def _share(self, images, pictures, pair, prompts):
        """The pairs of all replicas, in the same order on each: a collective."""
        rank, world_size = self.context.rank, self.context.world_size
        counts = torch.zeros(world_size, 2, dtype=torch.int64)
        counts[rank] = torch.tensor([len(images), len(pictures)])
        counts = self.context.all_reduce(counts)
        totals, before = counts.sum(0).tolist(), counts[:rank].sum(0).tolist()

        def share(tensor, side):
            everyone = torch.zeros(totals[side], *tensor.shape[1:], dtype=tensor.dtype)
            everyone[before[side]:before[side] + len(tensor)] = tensor
            return self.context.all_reduce(everyone) if totals[side] else everyone

        return {'images': share(images, 0), 'pictures': share(pictures, 1), 'pair': share(pair + before[1], 0),
                'prompts': share(prompts, 1)}

    def _held_out(self, entry):
        """Which pictures of a rollout belong to prompts the head must not train on: bool [pictures]."""
        return torch.tensor([prompt % HELD_OUT == 0 and prompt not in self.released
                             for prompt in entry['prompts'].tolist()], dtype=torch.bool)

    def _candidates(self):
        """The pairs in the buffer the head may train on, as [n, 2] (rollout in the buffer, image in the rollout)."""
        rows = []
        for number, entry in enumerate(self.buffer):
            images = (~self._held_out(entry)[entry['pair']]).nonzero().flatten()
            rows.append(torch.stack([torch.full_like(images, number), images], 1))
        return torch.cat(rows)

    def _draw(self, candidates):
        """A minibatch of them, half from the newest rollout if there are enough: every replica draws the same one."""
        newest = candidates[:, 0] == len(self.buffer) - 1
        new, old = candidates[newest], candidates[~newest]
        size = min(self.head_batch_size, len(candidates))
        from_new = min(len(new), max(math.ceil(size / 2), size - len(old)))
        return torch.cat([part[torch.randperm(len(part), generator=self.generator)[:count]]
                          for part, count in ((new, from_new), (old, size - from_new))])

    def _pair_losses(self, real, fake):
        """The loss of each pair, from the outputs [n, 1 + patches] for the dataset's pictures and for the images."""
        if self.loss == 'hinge':
            return (F.relu(1 - real) + F.relu(1 + fake)) / 2 @ self.token_weights
        if self.loss == 'logistic':
            return (F.softplus(-real) + F.softplus(fake)) / 2 @ self.token_weights
        behind = fake - real
        losses = self.cls_weight * F.softplus(behind[:, 0])
        if self.patches:
            losses = losses + (1 - self.cls_weight) * F.softplus(behind[:, 1:].mean(1))
        return losses

    def _correct(self, real, fake):
        """How far the head is right about each pair of scores: 0, 0.5 or 1."""
        if self.loss == 'pairwise':
            return (real > fake).float()
        return ((real > 0).float() + (fake < 0).float()) / 2

    def _step(self, chosen):
        """One step of the head on the chosen pairs; [loss, accuracy, share inside the margin, gradient norm] on them, or
        None if the gradient was not finite. Each replica does its part of the pairs, and only sums are added up."""
        sums = torch.zeros(3, device=self.device)
        self.optimizer.zero_grad()
        mine = chosen[self.context.rank::self.context.world_size].tolist()
        if mine:
            fake = torch.stack([self.buffer[number]['images'][image] for number, image in mine])
            real = torch.stack([self.buffer[number]['pictures'][self.buffer[number]['pair'][image]]
                                for number, image in mine]).to(self.device, torch.float32)
            fake_logits, real_logits = self._logits(fake), self._logits(real.requires_grad_(self.r1 > 0))
            loss = self._pair_losses(real_logits, fake_logits).sum()
            penalty = 0
            if self.r1:
                slope, = torch.autograd.grad(real_logits.sum(), real, create_graph=True)
                penalty = self.r1 / 2 * (slope.square().sum(-1) @ self.token_weights).sum()
            ((loss + penalty) / len(chosen)).backward()
            with torch.no_grad():
                inside = ((real_logits < 1).float() + (fake_logits > -1).float()) / 2 @ self.token_weights
                correct = self._correct(real_logits @ self.token_weights, fake_logits @ self.token_weights)
                sums = torch.stack([loss.detach(), correct.sum(), inside.sum()])
        parameters = list(self.head.parameters())
        gradients = [torch.zeros_like(p) if p.grad is None else p.grad for p in parameters]
        reduced = self.context.all_reduce(torch.cat([g.flatten() for g in gradients] + [sums]))
        gradient, sums = reduced[:-3], reduced[-3:] / len(chosen)
        norm = gradient.norm()
        if not torch.isfinite(norm):
            return None
        for parameter, part in zip(parameters, gradient.split([p.numel() for p in parameters])):
            parameter.grad = part.view_as(parameter)
        self.optimizer.step()
        return [*sums.tolist(), float(norm)]

    def learn(self, batch):
        """Adds the rollout to the buffer and trains the head on it: head_steps steps, or half of the warm-up in each of
        the first two rollouts. A collective: the replicas take the same decisions, since all hold the same buffer."""
        with torch.autocast(self.device.type, enabled=False), torch.enable_grad():
            self._learn(batch)

    def _learn(self, batch):
        pairs, error = None, None
        try:
            pairs = self._pairs(batch)
        except Exception as e:  # noqa: BLE001
            error = e
        # A replica that raised by itself would leave the others waiting for it in the exchange that follows.
        failed = float(self.context.all_reduce(torch.tensor([float(error is not None)]))[0])
        if error is not None:
            raise error
        if failed:
            raise RuntimeError(f"{self.name}: another replica could not read its pictures; its log says why")
        entry = self._share(*pairs)
        self._metrics = {}
        if len(entry['images']):
            self._metrics.update(self._rollout_metrics(entry))
            self.buffer = (self.buffer + [entry])[-self.buffer_rollouts:]
        if not self.buffer:
            self._wait()
            return
        self.idle = 0
        candidates = self._candidates()
        if not len(candidates):
            # So few prompts that all of them were held out: training comes first.
            self.released.update(prompt for entry in self.buffer for prompt in entry['prompts'].tolist()
                                 if prompt % HELD_OUT == 0)
            candidates = self._candidates()
        steps = self.head_steps
        if not self.warm:
            warmup = min(math.ceil(self.warmup_steps / WARMUP_ROLLOUTS), self.warmup_steps - self.steps)
            steps = max(steps, warmup)
        done = []
        for _ in range(steps):
            if (result := self._step(self._draw(candidates))) is not None:
                done.append(result)
                self.steps += 1
        if done:
            loss, accuracy, inside, norm = torch.tensor(done, dtype=torch.float64).mean(0).tolist()
            self._metrics.update(loss=loss, accuracy_train=accuracy, grad_norm=norm)
            if self.loss == 'hinge':
                self._metrics['inside_margin'] = inside
        self._metrics.update(self._held_out_metrics())
        self._metrics.update(warmup=float(not self.ready), head_steps=float(self.steps))

    def _wait(self):
        """A rollout before the first picture of the dataset has come."""
        self.idle += 1
        self._metrics.update(warmup=float(not self.ready), head_steps=float(self.steps))
        message = (f'[rl.{self.name}] none of the prompts of the rollouts so far came with a picture of the dataset, and '
                   'without them the head cannot learn')
        warn_ignored(message)
        if self.idle >= PATIENCE and not self.warm:
            raise RuntimeError(f'{message}: gave up after {self.idle} rollouts')

    def _rollout_metrics(self, entry):
        """The scores of a rollout by the head that gave them out, before it learns from them."""
        fake, real = self._scores(entry['images']), self._scores(entry['pictures'])
        _, spread, number = group_statistics(fake, entry['pair'], len(real))
        metrics = {'score_real': float(real.mean()), 'score_fake': float(fake.mean())}
        metrics['gap'] = metrics['score_real'] - metrics['score_fake']
        if (number > 1).any():
            metrics['prompt_std'] = float(spread[number > 1].mean())
        return metrics

    def _held_out_metrics(self):
        """How well the head does, after its steps, on the buffer's prompts it has never trained on."""
        reals, fakes, correct, prompts = [], [], [], set()
        for entry in self.buffer:
            held = self._held_out(entry)
            if held.any():
                images = held[entry['pair']]
                real, fake = self._scores(entry['pictures']), self._scores(entry['images'][images])
                reals.append(real[held])
                fakes.append(fake)
                correct.append(self._correct(real[entry['pair'][images]], fake))
                prompts.update(entry['prompts'][held].tolist())
        metrics = {'held_out_prompts': float(len(prompts))}
        if prompts:
            metrics['accuracy'] = float(torch.cat(correct).mean())
            # The pairwise loss does not care where zero is.
            if self.loss != 'pairwise':
                metrics['accuracy_real'] = float((torch.cat(reals) > 0).float().mean())
                metrics['accuracy_fake'] = float((torch.cat(fakes) < 0).float().mean())
        return metrics

    def metrics(self):
        return dict(self._metrics)

    def state_dict(self):
        """The same on every replica, and no collective: the buffer already holds the images of all of them."""
        return {
            'layout': dict(self.layout),
            'head': {key: value.detach().cpu().clone() for key, value in self.head.state_dict().items()},
            'optimizer': copy.deepcopy(self.optimizer.state_dict()),
            'steps': self.steps,
            'buffer': [dict(entry) for entry in self.buffer],
            'generator': self.generator.get_state(),
            # The prompts held out follow from the seed, but for the ones that had to be used after all.
            'seed': self.seed,
            'released': sorted(self.released),
        }

    def load_state_dict(self, state):
        """After prepare(). A head trained on other features is worth nothing: it then starts over, warm-up included."""
        if state['layout'] != self.layout:
            changed = ', '.join(f'{key} ({state["layout"].get(key)} -> {value})' for key, value in self.layout.items()
                                if state['layout'].get(key) != value)
            warn_ignored(f'[rl.{self.name}] the saved head does not fit the settings of this run and is ignored; a new one '
                         f'is warmed up. Changed: {changed}')
            return
        self.head.load_state_dict(state['head'])
        self.optimizer.load_state_dict(copy.deepcopy(state['optimizer']))
        for group in self.optimizer.param_groups:
            group['lr'] = self.head_lr
        self.steps = state['steps']
        # Copies: the state may be mapped from a checkpoint file that is deleted later.
        self.buffer = [{key: value.to('cpu', copy=True) for key, value in entry.items()} for entry in state['buffer']]
        self.generator.set_state(state['generator'].cpu())
        self.seed = state['seed']
        self.released = set(state['released'])
        self._start()
