"""Beers' sampler: Euler steps over the x0 prediction on the two-end-dense sigma grid, with classifier-free guidance
(text, and for editing the double guidance of InstructPix2Pix) and optional SSG. It works on raster patch tokens [1, N, 768],
the layout the model predicts, and takes the model as functions so it runs the same through the training pipeline's layers and
through the inference script's."""

import math

import torch

from models.beers_modeling import SIGMA_MIN, cheers_sigmas, pixels_to_tokens, tokens_to_pixels

DEFAULT_STEPS = 75
DEFAULT_SHIFT = 3.0
DEFAULT_KAPPA = 0.35
DEFAULT_CFG = 4.0
# Beers' own settings for editing with reference images.
EDIT_DEFAULTS = {'shift': 6.0, 'cfg': 6.0, 'image_cfg': 1.25}


def initial_noise(h_patches, w_patches, generator, device):
    """Pure noise at the scale the model was trained to see at sigma = 1: sqrt(patches / 256), at most 4."""
    n = h_patches * w_patches
    scale = min(math.sqrt(n / 256.0), 4.0)
    return torch.randn(1, n, 768, generator=generator, device=device, dtype=torch.float32) * scale


def swap_pixels(tokens, h_patches, w_patches, generator, ratio=0.1):
    """SSG's perturbation: ratio of the pixel positions of the current image swapped in random pairs."""
    image = tokens_to_pixels(tokens, h_patches, w_patches)[0]
    flat = image.permute(1, 2, 0).reshape(-1, 3).clone()
    count = flat.shape[0]
    pairs = min(int(count * ratio), count // 2)
    if pairs <= 0:
        return tokens
    perm = torch.randperm(count, generator=generator, device='cpu').to(tokens.device)
    src, dst = perm[:pairs], perm[pairs:2 * pairs]
    tmp = flat[src].clone()
    flat[src] = flat[dst]
    flat[dst] = tmp
    swapped = flat.reshape(image.shape[1], image.shape[2], 3).permute(2, 0, 1)[None]
    return pixels_to_tokens(swapped)


def sample(cond_fn, h_patches, w_patches, generator, device, steps=DEFAULT_STEPS, shift=DEFAULT_SHIFT,
           kappa=DEFAULT_KAPPA, cfg_scale=DEFAULT_CFG, uncond_fn=None, image_only_fn=None, image_cfg_scale=1.0,
           ssg_scale=1.0, callback=None, sampler='euler'):
    """Denoise one image. cond_fn(x, t) -> x0 prediction [1, N, 768], where t is sigma * 1000 (float, shape [1]).
    uncond_fn is the prediction without the text (and without the references); image_only_fn, for editing, keeps the
    references and drops the text. sampler 'lcm' takes fresh noise at every step. Returns
    the final tokens [1, N, 768] in [-1, 1] (clamped)."""
    x = initial_noise(h_patches, w_patches, generator, device)
    sigmas = cheers_sigmas(steps, shift, kappa)
    # Guidance is on when either scale is not 1 (image guidance alone, with cfg_scale 1, still needs its two branches).
    use_cfg = (not math.isclose(cfg_scale, 1.0, abs_tol=1e-6)
               or (image_only_fn is not None and not math.isclose(image_cfg_scale, 1.0, abs_tol=1e-6)))
    use_ssg = not math.isclose(ssg_scale, 1.0, abs_tol=1e-6)
    if use_cfg and uncond_fn is None:
        raise ValueError('guidance needs the unconditional prediction (uncond_fn)')
    for index, sigma in enumerate(sigmas):
        t = torch.full((1,), sigma * 1000.0, device=device)
        cond = cond_fn(x, t)
        if use_cfg:
            if image_only_fn is not None:
                image = image_only_fn(x, t)
                if math.isclose(image_cfg_scale, 1.0, abs_tol=1e-6):
                    pred = image + cfg_scale * (cond - image)
                else:
                    uncond = uncond_fn(x, t)
                    pred = uncond + image_cfg_scale * (image - uncond) + cfg_scale * (cond - image)
            else:
                uncond = uncond_fn(x, t)
                pred = uncond + cfg_scale * (cond - uncond)
        else:
            pred = cond
        if use_ssg:
            perturbed = cond_fn(swap_pixels(x, h_patches, w_patches, generator), t)
            pred = pred + (ssg_scale - 1.0) * (cond - perturbed)
        next_sigma = sigmas[index + 1] if index + 1 < len(sigmas) else 0.0
        if sampler == 'lcm':
            x = (1 - next_sigma) * pred.float() + next_sigma * initial_noise(h_patches, w_patches, generator, device)
        else:
            velocity = (x - pred.float()) / sigma
            x = x + velocity * (next_sigma - sigma)
        if callback is not None:
            callback(index, x)
    return x.clamp(-1.0, 1.0)


def tokens_to_image(tokens, h_patches, w_patches):
    """[1, N, 768] in [-1, 1] -> [1, H, W, 3] in 0..1."""
    return ((tokens_to_pixels(tokens, h_patches, w_patches).clamp(-1, 1) + 1) / 2).permute(0, 2, 3, 1)
