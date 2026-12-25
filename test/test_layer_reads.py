"""A layer that reads a number back from the GPU waits for all the work queued there. What the blocks need of a batch (sizes,
lengths, spans) is read once per batch, not once per block and again in every recomputation."""

import importlib
import inspect
import sys
import types
from functools import partial

import pytest
import torch
from torch.overrides import TorchFunctionMode
from torch.utils.checkpoint import checkpoint

from test.test_comfy_equivalence import training_path  # noqa: F401 (fixture)
from test.test_packed_attention import clean  # noqa: F401 (fixture)
from test.test_packed_models import CASES, LENGTHS, UNSLOTH_CPU, layer_norm_of_a_copy  # noqa: F401 (fixture)
from test.test_preview_models import importable  # noqa: F401 (fixture)
from utils import common, patches, unsloth_utils


class NoOffloader:
    def wait_for_block(self, index):
        pass

    def submit_move_blocks_forward(self, index):
        pass


def noise(*shape):
    return torch.randn(shape, generator=torch.Generator().manual_seed(sum(shape)))


def bare(cls, model, **attributes):
    pipe = cls.__new__(cls)
    pipe.transformer = model
    pipe.offloader = pipe.offloader_double = pipe.offloader_single = NoOffloader()
    for name, value in attributes.items():
        setattr(pipe, name, value)
    return pipe


def wan(monkeypatch):
    import models.wan.attention
    from models.wan.model import WanModel
    from models.wan.wan import WanPipeline
    monkeypatch.setattr(models.wan.attention, 'FLASH_ATTN_2_AVAILABLE', False)
    model = WanModel(model_type='t2v', patch_size=(1, 2, 2), text_len=16, in_dim=16, dim=48, ffn_dim=64, freq_dim=16,
                     text_dim=12, out_dim=16, num_heads=2, num_layers=4)
    torch.nn.init.normal_(model.head.head.weight, std=0.1)
    pipe = bare(WanPipeline, model, cache_text_embeddings=True, model_type='t2v')
    return pipe.to_layers(), (noise(2, 16, 2, 8, 12), torch.tensor([]), torch.rand(2), noise(2, 16, 12),
                              torch.tensor([5, 9]), torch.tensor([]))


def hunyuan_video(monkeypatch):
    import hyvideo.modules.attenion as attenion
    import models.hunyuan_video as module
    from hyvideo.modules.models import HYVideoDiffusionTransformer
    text = types.SimpleNamespace(text_states_dim=12, text_states_dim_2=10)
    model = HYVideoDiffusionTransformer(
        text, patch_size=[1, 2, 2], in_channels=16, out_channels=16, hidden_size=32, heads_num=2, mlp_width_ratio=2.0,
        mm_double_blocks_depth=2, mm_single_blocks_depth=3, rope_dim_list=[4, 6, 6], guidance_embed=True)
    for block in [*model.double_blocks, *model.single_blocks]:  # they start as the identity
        for name, p in block.named_parameters():
            if 'mod' in name:
                torch.nn.init.normal_(p, std=0.1)
    torch.nn.init.normal_(model.final_layer.linear.weight, std=0.1)
    monkeypatch.setattr(module, 'get_cu_seqlens', lambda mask, n: torch.arange(2 * len(mask) + 1) * (mask.shape[1] + n) // 2)
    monkeypatch.setattr(attenion, 'flash_attn_varlen_func', lambda q, k, v, cu_q, cu_k, max_q, max_k: q + v * max_k)
    angles = noise(2 * 4 * 6, 16)
    return bare(module.HunyuanVideoPipeline, model).to_layers(), (
        noise(2, 16, 2, 8, 12), torch.rand(2) * 1000, noise(2, 9, 12), torch.ones(2, 9).long(), noise(2, 10),
        angles.cos().expand(2, -1, -1).clone(), angles.sin().expand(2, -1, -1).clone(), torch.full((2,), 6000.0))


def hunyuan_image(monkeypatch):
    import models.hunyuan_image as module
    import models.hunyuan_image_modeling as modeling
    model = module.HYImageDiffusionTransformer(
        patch_size=[1, 1], in_channels=16, out_channels=16, hidden_size=32, heads_num=2, mlp_width_ratio=2.0,
        mm_double_blocks_depth=2, mm_single_blocks_depth=3, rope_dim_list=[8, 8], guidance_embed=False,
        text_states_dim=12, glyph_byT5_v2=True).to(torch.bfloat16)
    for name, p in model.named_parameters():
        if 'mod' in name or 'final_layer' in name:
            torch.nn.init.normal_(p, std=0.1)
    monkeypatch.setattr(modeling, 'flash_attn_varlen_qkvpacked_func',
                        lambda qkv, cu, longest, *args, **kwargs: qkv[:, 0] + qkv[:, 2] * longest)
    text_mask = torch.arange(9)[None] < torch.tensor([[9], [4]])
    return bare(module.HunyuanImagePipeline, model).to_layers(), (
        noise(2, 16, 4, 6).to(torch.bfloat16), torch.rand(2) * 1000, noise(2, 9, 12).to(torch.bfloat16), text_mask.long(),
        noise(2, 3, 1472).to(torch.bfloat16),
        torch.ones(2, 3).long())


def h3_image(name, monkeypatch):
    from test.test_rl_models import tags, text
    tests = importlib.import_module(f'test.test_{name}')
    model = tests.tiny_pair()[0]
    pipe = (tests.ph3_pipeline if name == 'p_h3_image' else tests.image_pipeline)(model)
    batch = {'latents': noise(1, 24, 1, 4, 6), **text(9, 40), 'mask': None, 'caption': ['a']}
    if name == 'p_h3_image':
        batch.update(tags(9))
    return pipe.to_layers(), pipe.prepare_inputs(batch)[0]


def minimax_h3_uncond(monkeypatch):
    """guidance-distilled training, which runs an unconditional branch through the blocks too."""
    layers, inputs, _ = CASES['minimax_h3']([9, 4])
    layers[-1].cfg = 2.0
    return layers, (*inputs, noise(2, 6, inputs[4].shape[-1]), torch.ones(2, 6, dtype=torch.bool))


BUILD = {name: lambda monkeypatch, case=case, name=name: case(LENGTHS.get(name, [9, 4]))[:2] for name, case in CASES.items()}
BUILD.update(wan=wan, hunyuan_video=hunyuan_video, hunyuan_image=hunyuan_image, minimax_h3_uncond=minimax_h3_uncond,
             minimax_h3_image=partial(h3_image, 'minimax_h3_image'), p_h3_image=partial(h3_image, 'p_h3_image'))
# The tensors the blocks of a model read, 0 for the others.
READ = {'wan': 1, 'hunyuan_video': 2, 'hunyuan_image': 4, 'minimax_h3': 1, 'minimax_h3_uncond': 2, 'minimax_h3_image': 1,
        'p_h3_image': 1, 'qwen_image21': 2}


class Reads(TorchFunctionMode):
    """Counts the values taken from tensors, by the line of ours that asks."""
    NAMES = {'item', 'tolist', '__bool__', '__int__', '__float__', '__index__', 'nonzero', 'equal', 'masked_select', 'numpy'}

    def __init__(self):
        super().__init__()
        self.seen = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        name = getattr(func, '__name__', '')
        indices = args[1] if name == '__getitem__' and isinstance(args[1], tuple) else args[1:2] if name == '__getitem__' else ()
        ends = [end for i in indices if isinstance(i, slice) for end in (i.start, i.stop) if torch.is_tensor(end)]
        masks = [i for i in indices if torch.is_tensor(i) and i.dtype == torch.bool]
        if name in self.NAMES or ends or masks:
            frame = sys._getframe(1)
            self.seen.append(f'{name} {frame.f_code.co_filename}:{frame.f_lineno}')
        return func(*args, **(kwargs or {}))


def checkpoints(kind):
    if kind != 'unsloth':
        return partial(checkpoint, use_reentrant=kind == 'reentrant')
    source = inspect.getsource(unsloth_utils)
    for ours, on_cpu in UNSLOTH_CPU:
        assert ours in source
        source = source.replace(ours, on_cpu)
    module = types.ModuleType('unsloth_on_cpu')
    exec(source, module.__dict__)
    return module.unsloth_checkpoint


def step(layers, inputs, run):
    """(outputs, gradients, reads of the blocks) of a step whose blocks run in checkpoints."""
    blocks = [i for i, layer in enumerate(layers) if any(name in type(layer).__name__ for name in ('Transformer', 'Block'))]
    assert len(blocks) >= 2
    parameters = [p for layer in layers if isinstance(layer, torch.nn.Module) for p in layer.parameters()]
    for p in parameters:
        p.requires_grad_(p.is_floating_point())
        p.grad = None
    reads = Reads()
    x = tuple(t.detach().clone() if torch.is_tensor(t) else t for t in inputs)

    def block(layer, *args):
        with reads:
            return layer(args)

    for i, layer in enumerate(layers):
        x = run(partial(block, layer), *x) if i in blocks else layer(x)
    x = [t for t in (x if isinstance(x, (tuple, list)) else (x,)) if t.numel()]
    sum((t.float() * noise(*t.shape)).sum() for t in x).backward()
    return x, [p.grad for p in parameters], reads.seen, len(blocks)


@pytest.mark.parametrize('kind', ['non-reentrant', 'reentrant', 'unsloth'])
@pytest.mark.parametrize('name', BUILD)
def test_the_blocks_read_a_batch_once(clean, importable, monkeypatch, name, kind):
    from comfy.ldm.flux import layers as flux_layers
    monkeypatch.setattr(flux_layers.DoubleStreamBlock, 'forward', patches.double_stream_forward)  # as in training
    monkeypatch.setattr(flux_layers.SingleStreamBlock, 'forward', patches.single_stream_forward)
    torch.manual_seed(0)
    layers, inputs = BUILD[name](monkeypatch)
    out, grads, seen, blocks = step(layers, inputs, checkpoints(kind))
    assert len(seen) == READ.get(name, 0), seen
    # The next batch has its own numbers.
    assert len(step(layers, inputs, checkpoints(kind))[2]) == len(seen)

    monkeypatch.setattr(common.TensorCache, 'get', lambda self, tensor, key, build: build())
    want, want_grads, every_time, _ = step(layers, inputs, checkpoints(kind))
    if name in READ:
        assert len(every_time) >= 2 * blocks, 'what the blocks would read without it'
    for a, b in zip([*out, *grads], [*want, *want_grads]):
        assert (a is None and b is None) or torch.equal(a, b)
    assert sum(g is not None and bool(g.any()) for g in grads) > len(grads) // 3


def test_numbers_follow_the_tensor():
    sizes = torch.tensor([3, 4])
    first = common.numbers(sizes)
    assert first == [3, 4] and common.numbers(sizes.detach()) is first
    sizes[0] = 7
    assert common.numbers(sizes) == [7, 4]
    assert common.numbers(torch.tensor(5)) == 5 and common.numbers(torch.tensor(True)) is True
    for i in range(50):  # new tensors where the last one was
        assert common.numbers(torch.tensor([i, i + 1])) == [i, i + 1]


def test_numbers_in_a_compiled_block():
    def block(x, sizes):
        n, scale = common.numbers(sizes)
        return x[:, :n] * scale

    compiled, x = torch.compile(block, backend='eager'), noise(2, 6)
    for sizes in ([4, 3], [2, 5], [4, 3]):
        torch.testing.assert_close(compiled(x, torch.tensor(sizes)), x[:, :sizes[0]] * sizes[1])
    assert torch._dynamo.explain(block)(x, torch.tensor([4, 3])).graph_break_count == 0
