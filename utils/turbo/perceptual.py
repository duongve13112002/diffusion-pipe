"""How different two pictures look: LPIPS on VGG16 and the cosine distance of DINOv2's patches, both with a gradient.

Pixels are float32 [B, 3, H, W] in -1..1."""

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

LPIPS_MEAN, LPIPS_STD = (-.030, -.088, -.188), (.458, .448, .450)
IMAGENET_MEAN, IMAGENET_STD = (.485, .456, .406), (.229, .224, .225)
# The layers of VGG16 after which LPIPS looks: the last relu of each block.
VGG_CHANNELS = ((64, 64), (128, 128), (256, 256, 256), (512, 512, 512), (512, 512, 512))
DINO_LAYERS = (4, 6, 8, 10)


def fitted(height, width, size, multiple=1):
    """The size a picture is looked at: its own shape with an area of about size x size, whole patches."""
    scale = size / math.sqrt(height * width) / multiple
    return tuple(max(1, round(side * scale)) * multiple for side in (height, width))


def resized(pixels, size, antialias=True):
    if tuple(pixels.shape[-2:]) == tuple(size):
        return pixels
    return F.interpolate(pixels, size, mode='bilinear', align_corners=False, antialias=antialias)


def crop_box(height, width, side, generator):
    """(top, left, height, width) of a random square crop, or the most of it the picture has."""
    h, w = min(side, height), min(side, width)
    top = int(torch.randint(height - h + 1, (1,), generator=generator))
    left = int(torch.randint(width - w + 1, (1,), generator=generator))
    return top, left, h, w


def cropped(pixels, box):
    top, left, height, width = box
    return pixels[..., top:top + height, left:left + width]


def _state_dict(name, what):
    """The weights of a local file or folder, or of a Hugging Face repo."""
    import safetensors.torch
    path = Path(name).expanduser()
    if path.is_dir():
        path = path / 'model.safetensors'
    if not path.is_file():
        from huggingface_hub import hf_hub_download
        try:
            path = hf_hub_download(name, 'model.safetensors')
        except Exception as error:
            raise RuntimeError(f'[turbo] {what} = {name!r}: no such file, and Hugging Face did not give it: {error}') from error
    return safetensors.torch.load_file(str(path))


class Lpips(nn.Module):
    """LPIPS v0.1 with the VGG16 network and its trained linear weights."""

    def __init__(self, state_dict):
        super().__init__()
        blocks, index, channels = [], 0, 3
        for number, widths in enumerate(VGG_CHANNELS):
            layers = []
            if number:
                layers.append(nn.MaxPool2d(2, 2))
                index += 1
            for width in widths:
                convolution = nn.Conv2d(channels, width, 3, padding=1)
                for key in ('weight', 'bias'):
                    getattr(convolution, key).data = state_dict[f'features.{index}.{key}'].float()
                layers += [convolution, nn.ReLU()]
                index, channels = index + 2, width
            blocks.append(nn.Sequential(*layers))
        self.blocks = nn.ModuleList(blocks)
        linear = _state_dict(Path(__file__).with_name('lpips_vgg.safetensors'), 'lpips')
        for number in range(len(blocks)):
            self.register_buffer(f'linear{number}', linear[f'lin{number}'].view(1, -1, 1, 1))
        self.register_buffer('mean', torch.tensor(LPIPS_MEAN).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(LPIPS_STD).view(1, 3, 1, 1))
        self.requires_grad_(False).eval()

    def features(self, pixels):
        found, x = [], (pixels - self.mean) / self.std
        for block in self.blocks:
            x = block(x)
            # No square root: its slope at a pixel where every channel is 0 is infinite.
            norm = x.square().sum(1, keepdim=True)
            size = torch.where(norm > 0, norm, torch.ones_like(norm)).sqrt() * (norm > 0)
            found.append(x / (size + 1e-10))
        return found

    def distance(self, one, other):
        """[B] from the features of two batches."""
        return sum((getattr(self, f'linear{i}') * (a - b) ** 2).sum(1).mean((1, 2)) for i, (a, b) in enumerate(zip(one, other)))


class Dino(nn.Module):
    """1 - cos of the patches in some of the layers of a DINO-like vision transformer, [B]."""

    def __init__(self, name):
        super().__init__()
        import transformers
        folder = Path(name).expanduser()
        try:
            network = transformers.AutoModel.from_pretrained(folder if folder.is_dir() else name, dtype=torch.float32)
        except Exception as error:
            raise RuntimeError(f'[turbo] dino_model = {name!r} could not be loaded: {error}') from error
        self.network = network
        config = network.config
        patch = config.patch_size
        self.patch = patch if isinstance(patch, int) else patch[0]
        # The features of the whole picture come first, then the registers.
        self.skipped = 1 + (getattr(config, 'num_register_tokens', 0) or 0)
        depth = config.num_hidden_layers
        self.layers = [min(max(round(layer * depth / 12), 1), depth) for layer in DINO_LAYERS]
        self.register_buffer('mean', torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self.requires_grad_(False).eval()

    def features(self, pixels):
        pixels = ((pixels + 1) / 2 - self.mean) / self.std
        states = self.network(pixel_values=pixels, output_hidden_states=True).hidden_states
        return [states[layer][:, self.skipped:].float() for layer in self.layers]

    @staticmethod
    def distance(one, other):
        return sum((1 - F.cosine_similarity(a, b, dim=-1)).mean(1) for a, b in zip(one, other)) / len(one)


class Perceptual:
    """The loss of the pictures y_hat against y. Loaded on the rank that computes it."""

    def __init__(self, table, device):
        self.table = table
        self.device = device
        self.lpips = self.dino = None
        if table['lpips_weight']:
            self.lpips = Lpips(_state_dict(table['lpips_model'], 'lpips_model')).to(device)
        if table['dino_weight']:
            self.dino = Dino(table['dino_model']).to(device)

    def views(self, height, width, generator):
        """[(name, network, weight, box or None, size)]: what is compared for a picture of this size."""
        table, views = self.table, []
        if self.lpips is not None:
            crop = table['lpips_crop']
            # A picture no larger than the crop is seen whole at its own size by the first view already.
            both = 0 < crop < max(height, width)
            views.append(('lpips', self.lpips, table['lpips_weight'] / (1 + both), None,
                          fitted(height, width, table['lpips_size'])))
            if both:
                box = crop_box(height, width, crop, generator)
                views.append(('lpips_crop', self.lpips, table['lpips_weight'] / 2, box, box[2:]))
        if self.dino is not None:
            views.append(('dino', self.dino, table['dino_weight'], None,
                          fitted(height, width, table['dino_size'], self.dino.patch)))
        return views

    def _seen(self, pixels, box, size):
        return resized(pixels if box is None else cropped(pixels, box), size, self.table['resize_antialias'])

    def look(self, pixels, views):
        """What the networks see in the target, without a gradient."""
        with torch.no_grad():
            return [network.features(self._seen(pixels, box, size)) for _, network, _, box, size in views]

    def compare(self, pixels, seen, views):
        """({name: distance}, the weighted sum) of a prediction with a gradient, meaned over its frames."""
        total, parts = 0, {}
        for (name, network, weight, box, size), target in zip(views, seen):
            distance = network.distance(network.features(self._seen(pixels, box, size)), target).mean()
            total = total + weight * distance
            parts[name] = distance.detach()
        return parts, total
