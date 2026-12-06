"""int8 storage with a block Hadamard rotation, for cached text embeddings (text_embedding_dtype = 'int8_rot')
and cached latents (latent_cache_dtype = 'int8_rot').

A vector with a few large values (a text encoder's hidden state, a latent channel with outliers) spends
its int8 range on them and rounds the rest coarsely. Rotating it first with an orthonormal Hadamard matrix
spreads every value over the whole block, so the block's largest value is a few standard deviations
instead of many and a scale of amax / 127 resolves the whole block: the error is under 1% of a block's
norm, a few times bfloat16's and well under float8's. The
rotation is its own inverse, so reading is the same product again after the scale. A block's mean would
land in one coefficient as large as the whole block's norm and set the scale for the rest, so it is taken
out first and kept with the scale (float32 each, the last dimension of the scales).

Reading is one matrix product over all blocks of a tensor (no loop over tokens, channels or blocks), which
the DataLoader workers do for each row they load.

Text embeddings: each token's vector (the last dimension) is cut into blocks of the largest power of two
that divides it, up to 256, and each block has its own float32 scale and mean. A tensor whose last dimension has
no block of 16 or more (a pooled vector, a mask, anything narrow) is stored as it is.

Latents: each channel's values (its spatial plane, or frames and plane for a video) are laid out in one
line, padded with zeros to a multiple of 256 (a smaller plane is one block of its largest power of two),
and cut into blocks, each with its own float32 scale and mean. The original shape is kept beside the data.

The stored entries are the ones utils/embedding_dtype.py describes: the int8 values under the key, an
empty tensor of the original dtype under key + DTYPE, the scales under key + SCALE and, for latents, the
original shape under key + SHAPE, all with the batch first.
"""

import torch

INT8_ROT = 'int8_rot'
MAX_BLOCK = 256
MIN_BLOCK = 16
SHAPE = '.original_shape'
_matrices = {}


def hadamard(size, device):
    """The orthonormal Walsh-Hadamard matrix of `size` (a power of two); symmetric, so its own inverse."""
    key = (size, torch.device(device))
    if key not in _matrices:
        h = torch.ones(1, 1)
        while h.shape[0] < size:
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        _matrices[key] = (h / size ** 0.5).to(device)
    return _matrices[key]


def block_size(n):
    """The block the last dimension n is cut into: its largest power-of-two divisor, up to MAX_BLOCK."""
    return min(n & -n, MAX_BLOCK) if n > 0 else 0


def quantize(x, block):
    """x (..., n) with n a multiple of `block` -> (int8 of the same shape, float32 (scale, mean) of each block
    (..., n // block, 2))."""
    shape = x.shape
    blocks = x.float().reshape(*shape[:-1], shape[-1] // block, block)
    mean = blocks.mean(dim=-1, keepdim=True)
    rotated = (blocks - mean) @ hadamard(block, x.device)
    scale = rotated.abs().amax(dim=-1, keepdim=True) / 127
    # A block of zeros divides by 1; so does one whose scale underflows.
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = (rotated / scale).round().clamp(-127, 127).to(torch.int8)
    return q.reshape(shape), torch.cat([scale, mean], dim=-1)


def dequantize(q, scale):
    """The float32 values of `q` (..., n) with the (scale, mean) of its blocks (..., n // block, 2)."""
    block = q.shape[-1] // scale.shape[-2]
    blocks = q.float().reshape(*q.shape[:-1], scale.shape[-2], block)
    return ((blocks * scale[..., :1]) @ hadamard(block, q.device) + scale[..., 1:]).reshape(q.shape)


def _check_finite(x, what, advice):
    if not torch.isfinite(x).all():
        raise ValueError(f'{what} has values that are not finite: they cannot be stored as int8_rot. {advice}')


def text_block(x, batched):
    """The block for the embedding x, or None when it is stored as it is (too narrow, or no tokens)."""
    if not (torch.is_tensor(x) and x.is_floating_point()) or x.ndim < (3 if batched else 2):
        return None
    block = block_size(x.shape[-1])
    return block if block >= MIN_BLOCK else None


def quantize_text(x, block):
    _check_finite(x, 'A text embedding', "Use text_embedding_dtype = 'bfloat16' to cache them.")
    return quantize(x, block)


def dequantize_text(q, scale):
    return dequantize(q, scale)


def _plane_block(n):
    if n >= MAX_BLOCK:
        return MAX_BLOCK
    block = 1 << (n.bit_length() - 1) if n > 0 else 0
    return block if block >= MIN_BLOCK else None


def latent_block(x, batched):
    """The block for the latent x (channels first, after the batch when batched), or None to store it as it is."""
    if not (torch.is_tensor(x) and x.is_floating_point()) or x.ndim < (3 if batched else 2):
        return None
    n = x[0].numel() // x[0].shape[0] if batched else x.numel() // x.shape[0]
    return _plane_block(n)


def quantize_latent(x, block, batched):
    """-> (int8 (.., C, padded), scales (.., C, padded // block, 2), original shape (B, ndim - 1) or (ndim,))."""
    _check_finite(x, 'A latent', "Set vae_dtype ('bfloat16' or 'float32') so that an image whose latents overflow is encoded again "
                                 'in a wider dtype.')
    lead = 2 if batched else 1
    planes = x.float().reshape(*x.shape[:lead], -1)
    n = planes.shape[-1]
    padded = -(-n // block) * block
    if padded != n:
        planes = torch.nn.functional.pad(planes, (0, padded - n))
    q, scale = quantize(planes, block)
    if batched:
        shape = torch.tensor(x.shape[1:], dtype=torch.int64).repeat(len(x), 1)
    else:
        shape = torch.tensor(x.shape, dtype=torch.int64)
    return q, scale, shape


def dequantize_latent(q, scale, shape):
    """One stored row back to its original shape (float32)."""
    shape = tuple(int(s) for s in shape)
    planes = dequantize(q, scale)
    n = 1
    for s in shape[1:]:
        n *= s
    return planes[..., :n].reshape(shape)
