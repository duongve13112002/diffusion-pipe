"""What the model itself sees in an image, for method = 'rdm' with features = 'model': the image tokens inside its launch
weights, a third of the way through, where images that look alike to people lie close together.

Works for a layer chain on one GPU per replica. Which tensor between the layers holds the image, and where in it, is found
by running the layers before the first block on two different images: only the image's own tokens change."""

import math

import torch
from torch.nn import functional as F

from utils import fp8_training
from utils.preview import Unsupported
from utils.rl.sampler import generator

PADDED = 32
# The tokens are averaged down to this many a side.
GRID = 16


def _tokens_of(tensor):
    """[tokens, channels] of the only row."""
    return tensor[0].flatten(0, -2)


def _image_tokens(first, second, after):
    """(which tensor, which of its tokens) holds the image: it differs between two images on their way into the first block,
    and the block, which gave `after` for the first, has changed it."""
    found = []
    for index, (a, b, c) in enumerate(zip(first, second, after)):
        if not a.is_floating_point() or a.dim() < 3 or not a.shape == b.shape == c.shape or torch.equal(a, c):
            continue
        positions = (_tokens_of(a) != _tokens_of(b)).any(-1)
        if positions.any():
            found.append((index, positions))
    if len(found) != 1:
        raise Unsupported(f'{len(found)} of the tensors its first block changes follow the image')
    return found[0]


class ModelFeatures:
    def __init__(self, model, pipeline_model, device, layer=None, share=0.5):
        self.model, self.device, self.share = model, device, share
        self.layers = list(pipeline_model.forward_funcs)
        names = [type(layer).__name__ for layer in self.layers]
        # The layers a model repeats; the ones around them (embeddings, the output) come once.
        blocks = [i for i, name in enumerate(names)
                  if i and names.count(name) > 1 and name in getattr(model, 'checkpointable_layers', [])]
        if layer is None:
            # Where another kind of block follows, the tokens are often arranged anew (the double and single blocks of FLUX).
            alike = next((n for n, i in enumerate(blocks) if names[i] != names[blocks[0]]), len(blocks))
            layer = min(max(len(blocks) // 3, 1), alike)
        if not blocks or layer > len(blocks):
            raise Unsupported(f'features_layer = {layer}, and the model has {len(blocks)} blocks')
        self.blocks = blocks
        self.last = blocks[layer - 1]
        self.block = layer
        self._places = {}

    def _through(self, features, stop):
        x = tuple(f.to(self.device, copy=True) for f in features)
        with self.model.rl_branch('cond', 0, True), fp8_training.step_scope(training=False):
            for function in self.layers[:stop]:
                x = function(x)
        return x if isinstance(x, (tuple, list)) else (x,)

    def _place(self, prompt, quantile):
        """Where the image's tokens are, by the prompt: its text may stand before them in the same tensor."""
        denoiser = prompt.denoiser(1)
        entry = self.blocks[0]
        with prompt.conditioning():
            inputs = [denoiser.features(torch.randn(denoiser.like.shape, generator=generator('place', n)), quantile, 'cond')
                      for n in range(2)]
        with torch.no_grad():
            first, second = (tuple(t.clone() for t in self._through(features, entry)) for features in inputs)
            index, positions = _image_tokens(first, second, self._through(inputs[0], entry + 1))
            if self._through(inputs[0], self.last + 1)[index].shape != first[index].shape:
                raise Unsupported(f'its tokens are arranged anew before block {self.block}: a smaller features_layer may do')
        shape = denoiser.spatial(denoiser.like).shape
        height, width = shape[-2:]
        frames = shape[2] if len(shape) == 5 else 1
        count = int(positions.sum())
        # Some models fill the image's tokens up to a multiple of PADDED, behind the image.
        for unit in (1, PADDED):
            for patch in (1, 2, 4, 8, 16):
                for depth in (1, 2, 4):
                    h, w, f = math.ceil(height / patch), math.ceil(width / patch), math.ceil(frames / depth)
                    if count == math.ceil(h * w * f / unit) * unit:
                        return index, positions & (positions.cumsum(0) <= h * w * f), (f, h, w)
        raise Unsupported(f'its {count} image tokens are no grid of the {height} x {width} latents')

    def _tokens(self, prompt, state, noise, quantile):
        """[1, F, channels, h, w] features of one clean state."""
        index, positions, (f, h, w) = self._places[prompt.number]
        a, b, _, _ = prompt.denoiser(1).level(quantile)
        with prompt.conditioning():
            features = prompt.denoiser(1).features(a * state + b * noise, quantile, 'cond')
        hidden = self._through(features, self.last + 1)[index]
        tokens = _tokens_of(hidden)[positions.to(hidden.device)].float()
        tokens = F.layer_norm(tokens, tokens.shape[-1:]).reshape(f, h, w, -1).permute(0, 3, 1, 2)
        if h > GRID or w > GRID:
            tokens = F.adaptive_avg_pool2d(tokens, (min(h, GRID), min(w, GRID)))
        return tokens[None]

    def of(self, prompt, seed):
        """(features [K, ...] on the CPU, the way back from a change of them to one of the images)."""
        quantile, _ = prompt.at_share(self.share)
        if prompt.number not in self._places:
            self._places = {prompt.number: self._place(prompt, quantile)}
        # One noise for every image and prompt: only the image makes the features differ.
        noise = torch.randn(prompt.denoiser(1).like.shape, generator=generator(seed, 'features'))
        with torch.no_grad():
            features = torch.cat([self._tokens(prompt, image[None], noise, quantile).cpu() for image in prompt.images])
        place = self._places[prompt.number]

        def pull_back(change):
            self._places = {prompt.number: place}
            parts = []
            for image, wanted in zip(prompt.images, change):
                state = image[None].clone().requires_grad_()
                with torch.enable_grad():
                    tokens = self._tokens(prompt, state, noise, quantile)
                    (back,) = torch.autograd.grad(tokens, state, wanted[None].to(tokens))
                parts.append(back.cpu())
            return torch.cat(parts)
        return features, pull_back
