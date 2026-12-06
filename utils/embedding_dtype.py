"""text_embedding_dtype: the dtype text embeddings are cached in.

'int8_rot' stores int8 after a block Hadamard rotation (utils/int8_rotation.py), a quarter of float32 and
about half of bfloat16, with an error under 1% of a block's norm (a few times bfloat16's, well under float8's). 'bfloat16', 'float16' and 'float32' cast every
floating tensor. 'float8' stores float8_e4m3fn with a
scale per token: e4m3 tops out at 448, and text encoder hidden states have outliers in the hundreds
or thousands, so each token's vector (the last dimension) is divided by its own amax / 448, rounded
up to a power of two, before the cast.

An encoded entry `key` keeps the stored values under `key`, an empty tensor of the original dtype
under `key + DTYPE` and, for float8 and int8_rot, the float32 scales under `key + SCALE` (float8: the
last dimension reduced to 1; int8_rot: one per block), all with the batch as the first dimension so each
cache row takes its slice. The latents int8_rot stores (utils/vae_dtype.py) add the original shape under
`key + SHAPE`.
Reading a row (decode_row) puts back the original dtype and drops the companions, so the model
gets what it got before.
"""

import torch

from utils import int8_rotation
from utils.common import warn_ignored

FLOAT8 = torch.float8_e4m3fn
FLOAT8_MAX = torch.finfo(FLOAT8).max
FLOAT16_MAX = torch.finfo(torch.float16).max
SCALE = '.stored_scale'
DTYPE = '.original_dtype'
TEXT_EMBEDDING_DTYPES = {
    'float8': FLOAT8,
    'bfloat16': torch.bfloat16,
    'float16': torch.float16,
    'float32': torch.float32,
    int8_rotation.INT8_ROT: torch.int8,
}


def check_text_embedding_dtype(model_config, caches_text_embeddings):
    """The torch dtype text_embedding_dtype in [model] names, or None when it is unset."""
    value = model_config.get('text_embedding_dtype')
    if value is None:
        return None
    if value not in TEXT_EMBEDDING_DTYPES:
        raise ValueError(f"text_embedding_dtype must be one of {', '.join(TEXT_EMBEDDING_DTYPES)}, got {value!r}. "
                         'Remove it to cache text embeddings in the dtype the text encoder returns.')
    if not caches_text_embeddings:
        warn_ignored('text_embedding_dtype is ignored: it is the dtype of cached text embeddings, and this run '
                     'encodes captions on the fly (cache_text_embeddings = false).')
        return None
    return TEXT_EMBEDDING_DTYPES[value]


def _store(x, dtype):
    """(stored tensor, float8 scale or None)."""
    if dtype == FLOAT8:
        # A power of two, so dividing and multiplying back are exact: only the float8 cast rounds,
        # and values float8 holds exactly (0 and 1 of a mask) come back unchanged.
        amax = x.float().abs().amax(dim=-1, keepdim=True)
        scale = torch.exp2(torch.ceil(torch.log2(amax / FLOAT8_MAX)))
        # 1 for a token of zeros, and for one whose scale underflows (amax below ~6e-43) or is not
        # finite: dividing by those gives NaN.
        scale = torch.where((amax > 0) & (scale > 0) & torch.isfinite(scale), scale, torch.ones_like(scale))
        return (x.float() / scale).to(FLOAT8), scale
    stored = x.to(dtype)
    if torch.isfinite(x).all() and not torch.isfinite(stored).all():
        raise ValueError(f'A text embedding does not fit in {dtype} (largest value {x.abs().max().item():g}). '
                         "Use text_embedding_dtype = 'bfloat16' or 'float8', which scale or keep the range.")
    return stored, None


def _encodable(value):
    return torch.is_tensor(value) and value.is_floating_point() and value.ndim >= 1


def _encode_int8(key, value, encoded):
    """Stores `value` (a batch tensor, or a list of per-row tensors) as int8_rot into `encoded`; False, and
    nothing stored, when it is not a floating tensor with a block to rotate (a mask, ids, a pooled vector)."""
    if torch.is_tensor(value):
        block = int8_rotation.text_block(value, True)
        if block is None:
            return False
        encoded[key], encoded[key + SCALE] = int8_rotation.quantize_text(value, block)
        encoded[key + DTYPE] = torch.empty(len(value), 0, dtype=value.dtype)
        return True
    if not (isinstance(value, (list, tuple)) and value):
        return False
    blocks = [int8_rotation.text_block(v, False) for v in value]
    if None in blocks:
        return False
    pairs = [int8_rotation.quantize_text(v, block) for v, block in zip(value, blocks)]
    encoded[key] = [q for q, _ in pairs]
    encoded[key + SCALE] = [scale for _, scale in pairs]
    encoded[key + DTYPE] = [torch.empty(0, dtype=v.dtype) for v in value]
    return True


def encode_results(results, dtype):
    """A text encoder's batch results (batch first) with every floating tensor stored in `dtype`;
    lists of per-row tensors are stored row by row."""
    encoded = {}
    for key, value in results.items():
        if dtype == torch.int8:
            if not _encode_int8(key, value, encoded):
                encoded[key] = value
        elif _encodable(value) and value.ndim >= 2:
            stored, scale = _store(value, dtype)
            encoded[key] = stored
            encoded[key + DTYPE] = torch.empty(len(value), 0, dtype=value.dtype)
            if scale is not None:
                encoded[key + SCALE] = scale
        elif isinstance(value, (list, tuple)) and value and all(_encodable(v) for v in value):
            pairs = [_store(v, dtype) for v in value]
            encoded[key] = [stored for stored, _ in pairs]
            encoded[key + DTYPE] = [torch.empty(0, dtype=v.dtype) for v in value]
            if dtype == FLOAT8:
                encoded[key + SCALE] = [scale for _, scale in pairs]
        else:
            encoded[key] = value
    return encoded


def _restore(key, value, row):
    """`value` stored under `key` in the cache row `row`, in its original dtype."""
    scale = row.get(key + SCALE)
    if value is None:
        return None
    if scale is None:
        pass
    elif value.dtype == torch.int8:
        if key + int8_rotation.SHAPE in row:
            value = int8_rotation.dequantize_latent(value, scale, row[key + int8_rotation.SHAPE])
        else:
            value = int8_rotation.dequantize_text(value, scale)
    else:
        value = value.float() * scale
    dtype = row[key + DTYPE].dtype
    if dtype == torch.float16:
        # A value next to float16's largest can come back a little over it.
        value = value.clamp(-FLOAT16_MAX, FLOAT16_MAX)
    return value.to(dtype)


def decode_row(row):
    """A cached row with its stored entries back in their original dtype."""
    if not isinstance(row, dict) or not any(isinstance(k, str) and k.endswith(DTYPE) for k in row):
        return row
    decoded = {}
    for key, value in row.items():
        if key.endswith(SCALE) or key.endswith(DTYPE) or key.endswith(int8_rotation.SHAPE):
            continue
        decoded[key] = _restore(key, value, row) if key + DTYPE in row else value
    return decoded
