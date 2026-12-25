"""Ideogram 4.6 (ideogram-ai/Ideogram-4.6-dev): the Ideogram 4 backbone with reference images, for text to image and
image editing. ComfyUI loads the same file as Ideogram 4 and tells it apart by the reference path (ref_latent_proj).

What it adds to Ideogram 4 (models/ideogram4.py, whose layers it shares):
  * The packed sequence is [text, references, image]. A reference is a clean VAE latent (no noise), grouped into 4x4
    latent patches (2x2 cells of the packed latent, one token per 32x32 pixels) and projected by ref_latent_proj; every
    token also gets reference_latent_indicator (1 on the references).
  * Its latents are normalised with Ideogram's own statistics (comfy.latent_formats.Ideogram46), not the Flux.2 VAE's.
  * With references the prompt is encoded without the template's trailing "<|im_start|>assistant\\n" (3 tokens): the
    encoder is causal, so dropping them from the cached features is the same as encoding the prompt without them.
  * The released model is a 12-step distillation sampled without CFG on its own schedule (mu 1.25, std 2.25, alpha
    0.25 of ComfyUI's Ideogram4Scheduler).

Editing: a [[directory]] with control_path (the image to edit, cropped to the target's bucket so it stays aligned with
the target) and control_path_2, ..., control_path_9 for further reference images (scaled to the target's pixel area, their
own aspect ratio, sides a multiple of 32). A directory without control_path trains text to image; the same run can have
both. Samples with references of different sizes share a batch: their references are padded and the padding is masked.

Training timesteps follow the sampling schedule: sigma = sigmoid(mu + alpha * ln(pixels / 512^2) + std * N(0, 1)),
clipped as ComfyUI clips the schedule. timestep_sample_method = 'logit_normal' / 'uniform' (with shift, ...) as for
Ideogram 4 override it; schedule_mu, schedule_std and schedule_alpha change the three numbers.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from utils.table_source import open_media
from tqdm import tqdm

import comfy.latent_formats
import comfy.model_management

from models.base import PreprocessMediaFile, convert_to_rgb
from models.ideogram4 import Ideogram4Pipeline, ref_to_tokens
from utils.common import warn_ignored

# ComfyUI's ASSISTANT_PROMPT_TOKENS: "<|im_start|>assistant\n".
ASSISTANT_PROMPT_TOKENS = 3
# A reference token covers 32x32 pixels.
REFERENCE_PIXELS = 32
MAX_REFERENCES = 9
# Reference tokens per sample the official pipeline accepts (ai-toolkit refuses more); the released model saw no more.
MAX_REFERENCE_TOKENS = 20480
# The Ideogram 4.6 preset of ComfyUI's Ideogram4Scheduler (12 steps).
SAMPLE_STEPS = 12
SCHEDULE_MU = 1.25
SCHEDULE_STD = 2.25
SCHEDULE_ALPHA = 0.25
# ComfyUI's _LOGSNR_MIN / _LOGSNR_MAX: the schedule's end points.
LOGSNR_MIN = -15.0
LOGSNR_MAX = 18.0
SIGMA_MIN = 1.0 / (1.0 + math.exp(0.5 * -LOGSNR_MIN))
SIGMA_MAX = 1.0 / (1.0 + math.exp(-0.5 * LOGSNR_MAX))
TIMESTEP_METHODS = ('ideogram46', 'logit_normal', 'uniform')
SCHEDULE_KEYS = {'schedule_mu': SCHEDULE_MU, 'schedule_std': SCHEDULE_STD, 'schedule_alpha': SCHEDULE_ALPHA}


def control_key(n):
    """The cache key of reference n (0-based): control_latents, control_latents_2, ... (as for the other
    multi-reference models)."""
    return 'control_latents' if n == 0 else f'control_latents_{n + 1}'


CONTROL_KEYS = tuple(control_key(n) for n in range(MAX_REFERENCES))


def schedule_mean(mu, alpha, pixels):
    """The mean of the sigma distribution's logit: the resolution shifts it by alpha per e-fold of the area."""
    return mu + alpha * math.log(pixels / (512 * 512))


def ideogram46_sigmas(steps, width, height, mu=SCHEDULE_MU, std=SCHEDULE_STD, alpha=SCHEDULE_ALPHA):
    """Descending sigmas (steps + 1 of them, the last 0) of ComfyUI's ideogram4_sigmas."""
    mean = schedule_mean(mu, alpha, width * height)
    u = torch.linspace(0.0, 1.0, steps + 1, dtype=torch.float64)
    sigma = torch.special.expit(mean + std * torch.special.ndtri(u))
    sigma = sigma.clamp(SIGMA_MIN, SIGMA_MAX).flip(0)
    sigma[-1] = 0.0
    return sigma.to(torch.float32)


def scale_to_area(image, pixels):
    """[1, 3, H, W] pixels in 0..1 -> the image scaled (either way) to `pixels` of area with its own aspect ratio, each
    side a multiple of 32 (floored, 32 at least); untouched when already that size."""
    height, width = image.shape[-2:]
    scale = math.sqrt(pixels / float(height * width))
    size = tuple(max(REFERENCE_PIXELS, int(side * scale) // REFERENCE_PIXELS * REFERENCE_PIXELS) for side in (height, width))
    if size == (height, width):
        return image
    # PIL, not torch: the dataset's worker processes are forked after torch has started its threads, and a torch
    # operation in such a child can wait forever. A float channel keeps the precision; PIL's bicubic is antialiased.
    channels = [np.array(Image.fromarray(channel, mode='F').resize((size[1], size[0]), Image.BICUBIC))
                for channel in image[0].float().numpy()]
    return torch.from_numpy(np.stack(channels))[None].clamp(0.0, 1.0)


def center_crop(image, height, width):
    """[1, 3, H, W] -> its central height x width."""
    top, left = (image.shape[-2] - height) // 2, (image.shape[-1] - width) // 2
    return image[..., top:top + height, left:left + width]


def load_image(path):
    """[1, 3, H, W] in 0..1, decoded as the dataset decodes the same file (convert_to_rgb)."""
    with Image.open(open_media(path)) as img:
        img = convert_to_rgb(img)
        array = np.array(img).astype(np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1)[None]


class ImagePreprocess(PreprocessMediaFile):
    def preprocess_control(self, path, size_bucket, index=0, centering=(0.5, 0.5), as_uint8=False):
        """Reference `index` (0: control_path) of a sample whose target has the size bucket (width, height, frames). The
        first is cropped to the bucket, as the target is, so the edit stays aligned with it; the others are scaled to the
        target's pixel area with their own aspect ratio. [3, H, W] in 0..1, whatever as_uint8 says for these others: their
        resize keeps values between two of 8 bits."""
        if index == 0:
            return self((None, path), None, size_bucket, centering, as_uint8)[0][0]
        width, height = size_bucket[0], size_bucket[1]
        return scale_to_area(load_image(path), width * height)[0]


def drop_assistant_tokens(embeds, masks):
    """Each sample's text without the template's trailing generation prompt (3 tokens), as lists of the real tokens."""
    kept_embeds, kept_masks = [], []
    lengths = torch.stack([mask.sum() for mask in masks]).tolist()
    for embed, mask, n in zip(embeds, masks, map(int, lengths)):
        n = n - ASSISTANT_PROMPT_TOKENS if n > ASSISTANT_PROMPT_TOKENS else n
        kept_embeds.append(embed[:n])
        kept_masks.append(mask[:n])
    return kept_embeds, kept_masks


class Ideogram46Pipeline(Ideogram4Pipeline):
    name = 'ideogram46'
    takes_references = True
    keep_in_high_precision = Ideogram4Pipeline.keep_in_high_precision + ['ref_latent_proj', 'reference_latent_indicator']
    # A reference token is 32 pixels wide, and an edit's target is as large as the first reference.
    pixels_round_to_multiple = REFERENCE_PIXELS
    vae_latent_keys = ('latents',) + CONTROL_KEYS
    max_control_images = MAX_REFERENCES
    optional_control_images = True
    # where --test_sample samples; the tests of sampling put it on the CPU
    sample_device = 'cuda'
    # the latent cache of a directory with references records how they are sized
    control_sizing = 'own_size'

    def __init__(self, config):
        model_config = config['model']
        method = model_config.get('timestep_sample_method', 'ideogram46')
        if method not in TIMESTEP_METHODS:
            raise ValueError(f"[model] timestep_sample_method = {method!r}: ideogram46 takes one of {', '.join(TIMESTEP_METHODS)}")
        for key in SCHEDULE_KEYS:
            if key in model_config and not isinstance(model_config[key], (int, float)):
                raise ValueError(f'[model] {key} must be a number, got {model_config[key]!r}')
        if method == 'ideogram46':
            for key in ('shift', 'flux_shift', 'sigmoid_scale'):
                if key in model_config:
                    warn_ignored(f"[model] {key} is ignored: timestep_sample_method = 'ideogram46' (the default) draws timesteps "
                                 f"from the sampling schedule. Set timestep_sample_method = 'logit_normal' to use it.")
        else:
            for key in SCHEDULE_KEYS:
                if key in model_config:
                    warn_ignored(f"[model] {key} is ignored: it belongs to timestep_sample_method = 'ideogram46'.")
        references = model_config.get('sample_reference_images', [])
        if not isinstance(references, list) or not all(isinstance(path, str) for path in references) or len(references) > MAX_REFERENCES:
            raise ValueError(f'[model] sample_reference_images must be a list of at most {MAX_REFERENCES} image paths')
        super().__init__(config)
        self.latent_format = comfy.latent_formats.Ideogram46()

    def get_preprocess_media_file_fn(self):
        return ImagePreprocess(self.config, support_video=False, round_height=REFERENCE_PIXELS, round_width=REFERENCE_PIXELS)

    def get_call_vae_fn(self, vae):
        def fn(images, control_images=None):
            """control_images: one list per sample of its reference images, [3, H, W] each (sizes may differ), or
            [B, 3, H, W] for one reference per sample. The latents are one list per reference, an entry per sample."""
            result = {'latents': self.vae_encode(images.to('cuda', self.comfy_vae_pixel_dtype), vae)}
            if control_images is not None:
                if torch.is_tensor(control_images):
                    control_images = [[image] for image in control_images]
                for n in range(len(control_images[0])):
                    result[control_key(n)] = [
                        None if sample[n] is None else self.vae_encode(sample[n][None].to('cuda', self.comfy_vae_pixel_dtype), vae)[0]
                        for sample in control_images]
            return result
        return fn

    def get_conds(self, inputs):
        if any(key in inputs for key in CONTROL_KEYS):
            embeds, masks = drop_assistant_tokens(inputs['text_embeds_0'], inputs['attention_mask_0'])
            inputs = {**inputs, 'text_embeds_0': embeds, 'attention_mask_0': masks}
        return super().get_conds(inputs)

    @staticmethod
    def no_reference_tokens(device):
        return torch.zeros(0, 512, device=device)

    def reference_inputs(self, inputs, bs, device):
        """(reference tokens [B, R, 512], reference grids [B, N, 2]) of a batch: each sample's references one after the
        other, zero-padded to the longest; or () for a batch without references."""
        keys = [key for key in CONTROL_KEYS if key in inputs]
        if not keys:
            return ()
        rows, grids = [], []
        for i in range(bs):
            # An image without that reference (allow_missing_controls) has no tokens and a grid of 0 x 0.
            tokens, sample_grids = zip(*[(ref_to_tokens(inputs[key][i].float().to(device)) if inputs[key][i] is not None
                                          else (self.no_reference_tokens(device), (0, 0))) for key in keys])
            rows.append(torch.cat(tokens))
            grids.append(sample_grids)
        longest = max(r.shape[0] for r in rows)
        if longest > MAX_REFERENCE_TOKENS:
            warn_ignored(f'a sample has {longest} reference tokens ({longest * REFERENCE_PIXELS ** 2 // 1024} megapixels of references at 32 pixels '
                         f'per token); the official Ideogram 4.6 pipeline accepts {MAX_REFERENCE_TOKENS} at most, and the released model was '
                         'not trained on more. Training goes on; fewer references or a smaller bucket keeps it within that.')
        packed = rows[0].new_zeros(bs, longest, rows[0].shape[1])
        for i, r in enumerate(rows):
            packed[i, :r.shape[0]] = r
        return packed, torch.tensor(grids, dtype=torch.long, device=device)

    def trim_micro_batch(self, features):
        x, t, text, mask, *references = super().trim_micro_batch(features)
        if references:
            tokens, grids = references
            references = tokens[:, :int(grids.prod(-1).sum(-1).max())].contiguous(), grids
        return (x, t, text, mask, *references)

    def sample_timesteps(self, bs, h, w, device, timestep_quantile=None):
        if self.model_config.get('timestep_sample_method', 'ideogram46') != 'ideogram46':
            return super().sample_timesteps(bs, h, w, device, timestep_quantile)
        mean = schedule_mean(self.model_config.get('schedule_mu', SCHEDULE_MU), self.model_config.get('schedule_alpha', SCHEDULE_ALPHA),
                             (h * self.spatial_compression) * (w * self.spatial_compression))
        std = self.model_config.get('schedule_std', SCHEDULE_STD)
        if timestep_quantile is not None:
            z = torch.special.ndtri(torch.full((bs,), timestep_quantile, device=device, dtype=torch.float64))
        else:
            z = torch.randn(bs, device=device, dtype=torch.float64)
        return torch.special.expit(mean + std * z).clamp(SIGMA_MIN, SIGMA_MAX).float()

    def preview_settings(self, edits):
        return {**super().preview_settings(edits), 'steps': int(self.model_config.get('sample_steps', SAMPLE_STEPS)), 'cfg': 1.0}

    def _schedule(self):
        return [self.model_config.get(key, default) for key, default in SCHEDULE_KEYS.items()]

    def preview_sigmas(self, sample):
        return ideogram46_sigmas(sample['steps'], sample['width'], sample['height'], *self._schedule())[:-1].tolist()

    @property
    def turbo_comfyui_scheduler(self):
        return 'Ideogram4Scheduler (mu {:g}, std {:g}, alpha {:g})'.format(*self._schedule())

    def sample_references(self):
        return self.model_config.get('sample_reference_images', [])

    @torch.no_grad()
    def prepare_sample_test(self, prompt, negative_prompt='', cfg=1):
        super().prepare_sample_test(prompt, negative_prompt, cfg)
        if self.sample_references():
            # The conds come back with the generation prompt, which the model sees only without references.
            def trimmed(conds):
                text, mask = conds
                keep = text.shape[1] - ASSISTANT_PROMPT_TOKENS
                return text[:, :keep], mask[:, :keep]
            self.conds = trimmed(self.conds)
            if self.sample_cfg > 1:
                self.unconds = trimmed(self.unconds)

    @torch.no_grad()
    def sample_reference_inputs(self, w, h):
        """(reference inputs of the model, h, w) of a sample: without sample_reference_images () and the requested size
        floored to 32. With them the first image sets the output size (its sides floored to 32) and is cropped to it, as
        training crops control_path to the target's bucket; the others are scaled to that area."""
        paths = self.sample_references()
        if not paths:
            return (), h // REFERENCE_PIXELS * REFERENCE_PIXELS, w // REFERENCE_PIXELS * REFERENCE_PIXELS
        images = [load_image(path) for path in paths]
        h, w = (side // REFERENCE_PIXELS * REFERENCE_PIXELS for side in images[0].shape[-2:])
        if min(h, w) == 0:
            raise ValueError(f'sample_reference_images: {paths[0]} is smaller than {REFERENCE_PIXELS} pixels on a side')
        images[0] = center_crop(images[0], h, w)
        images[1:] = [scale_to_area(image, w * h) for image in images[1:]]
        latents = [self.vae_encode(image.to(self.sample_device, self.comfy_vae_pixel_dtype), None)[0] for image in images]
        tokens, grids = zip(*[ref_to_tokens(latent.float()) for latent in latents])
        return (torch.cat(tokens)[None].to(self.sample_device), torch.tensor([grids], dtype=torch.long, device=self.sample_device)), h, w

    @torch.no_grad()
    def sample(self, w=1024, h=1024, seed=0):
        """The model's 12 steps on its schedule, Euler, no CFG (cfg > 1 in prepare_sample_test turns it on, for a LoRA
        trained with caption dropout), as ComfyUI samples it. With sample_reference_images in [model] it edits: the first
        image sets the output size (its sides floored to 32), the others are scaled to that area."""
        self.vae.load_model_if_needed()
        refs, h, w = self.sample_reference_inputs(w, h)
        steps = int(self.model_config.get('sample_steps', SAMPLE_STEPS))
        sigmas = ideogram46_sigmas(steps, w, h, self.model_config.get('schedule_mu', SCHEDULE_MU),
                                   self.model_config.get('schedule_std', SCHEDULE_STD), self.model_config.get('schedule_alpha', SCHEDULE_ALPHA))
        generator = torch.Generator(device=self.sample_device).manual_seed(seed)
        x = torch.randn((1, self.channels, h // self.spatial_compression, w // self.spatial_compression), device=self.sample_device, generator=generator)
        x = x * sigmas[0]
        for sigma, sigma_next in tqdm(list(zip(sigmas[:-1], sigmas[1:])), desc='Sampling'):
            t = torch.tensor([float(sigma)], device=self.sample_device)
            v = self.pipeline_model((x, t, *self.conds, *refs)).float()
            if self.sample_cfg > 1:
                v_uncond = self.pipeline_model((x, t, *self.unconds, *refs)).float()
                v = v_uncond + self.sample_cfg * (v - v_uncond)
            x = x + (sigma_next - sigma) * v
        img = self.vae_decode(x)
        comfy.model_management.unload_all_models()
        if img.ndim == 5:
            img = img.squeeze(1)
        return img
