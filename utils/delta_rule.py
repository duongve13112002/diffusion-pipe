"""Qwen3.5's gated delta rule without its Python loop (the text encoder of MOSS-Image, the LLM of the Anima refiner).

Within each chunk of 64 tokens the rule inverts a unit lower triangular matrix. ComfyUI, and transformers before 5.17, do
it row by row: 63 steps of small GPU calls per layer and forward, however short the caption. One triangular solve gives the
same matrix."""

import importlib.util
import inspect

import torch
import torch.nn.functional as F


def gated_delta_rule(query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False):
    """[B, L, heads, dim] each, query and key normalized; g (log decay) and beta [B, L, heads]. The output and, if asked
    for, the state after the last token."""
    dtype, length = query.dtype, query.shape[1]
    query, key, value, beta, g = [x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)]
    query = query * query.shape[-1] ** -0.5
    padding = -length % chunk_size
    query, key, value = [F.pad(x, (0, 0, 0, padding)).unflatten(2, (-1, chunk_size)) for x in (query, key, value)]
    beta, g = [F.pad(x, (0, padding)).unflatten(2, (-1, chunk_size)) for x in (beta, g)]
    g = g.cumsum(-1)

    v_beta, k_beta = value * beta[..., None], key * beta[..., None]
    decay = (g[..., :, None] - g[..., None, :]).tril().exp().tril()
    eye = torch.eye(chunk_size, dtype=key.dtype, device=key.device)
    system = ((k_beta @ key.mT) * decay).tril(-1) + eye
    inverse = torch.linalg.solve_triangular(system, eye, upper=False, unitriangular=True)
    value = inverse @ v_beta
    k_decayed = inverse @ (k_beta * g.exp()[..., None])
    within = ((query @ key.mT) * decay).tril()

    state = (value.new_zeros((*value.shape[:2], key.shape[-1], value.shape[-1])) if initial_state is None
             else initial_state.to(value))
    out = torch.zeros_like(value)
    for i in range(value.shape[2]):
        new = value[:, :, i] - k_decayed[:, :, i] @ state
        out[:, :, i] = (query[:, :, i] * g[:, :, i, :, None].exp()) @ state + within[:, :, i] @ new
        last = g[:, :, i, -1, None]
        state = state * last[..., None].exp() + (key[:, :, i] * (last - g[:, :, i]).exp()[..., None]).mT @ new
    out = out.flatten(2, 3)[:, :, :length].transpose(1, 2).contiguous().to(dtype)
    return out, state if output_final_state else None


def comfyui_delta_rule(query, key, *args, **kwargs):
    return gated_delta_rule(F.normalize(query, dim=-1), F.normalize(key, dim=-1), *args, **kwargs)


def transformers_delta_rule(query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False,
                            use_qk_l2norm_in_kernel=False, **kwargs):
    if use_qk_l2norm_in_kernel:
        query, key = [x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6) for x in (query, key)]
    return gated_delta_rule(query, key, value, g, beta, chunk_size, initial_state, output_final_state)


def _loops(module):
    with open(inspect.getsourcefile(module)) as f:
        return 'solve_triangular' not in f.read()


def patch_comfyui():
    from comfy.text_encoders import qwen35
    forward = qwen35.GatedDeltaNet.forward
    rule = inspect.signature(forward).parameters.get('delta_rule')
    if rule is not None and rule.default is qwen35.torch_chunk_gated_delta_rule and _loops(qwen35):
        # The rule is bound as a default of forward: replacing the module's name would change nothing.
        forward.__defaults__ = tuple(comfyui_delta_rule if value is rule.default else value for value in forward.__defaults__)


def patch_transformers():
    """Before a Qwen3.5 is built: some versions pick their rule then."""
    try:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen3_5
    except ImportError:
        return
    # Flash Linear Attention, where it is installed, brings a kernel of its own.
    if _loops(qwen3_5) and importlib.util.find_spec('fla') is None:
        qwen3_5.torch_chunk_gated_delta_rule = transformers_delta_rule
