"""A layer that reads a number back from the GPU waits for all the work queued there. What the blocks need of a batch (sizes,
lengths, spans) is read once per batch, not once per block and again in every recomputation."""

import contextlib
import importlib
import importlib.util
import re
import sys
import types
from functools import partial

import pytest
import torch
from torch.overrides import TorchFunctionMode
from torch.utils.checkpoint import checkpoint

from test.test_comfy_equivalence import training_path  # noqa: F401 (fixture)
from test.test_packed_attention import clean  # noqa: F401 (fixture)
from test.test_packed_models import CASES, LENGTHS, layer_norm_of_a_copy  # noqa: F401 (fixture)
from test.test_preview_models import importable  # noqa: F401 (fixture)
from tools.training_speed_models import MODELS, build_net, flash_attn_importable
from utils import common, patches
from utils.unsloth_utils import unsloth_checkpoint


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
# The tensors the blocks of a model read on a later pipeline stage, which got them from another GPU; 0 for the others.
READ = {'wan': 1, 'hunyuan_video': 2, 'hunyuan_image': 4, 'minimax_h3': 1, 'minimax_h3_uncond': 2, 'minimax_h3_image': 1,
        'p_h3_image': 1, 'qwen_image21': 2}
# On the first stage, whose first layer knows its sizes: the lengths of the captions only.
READ_ON_THE_FIRST_STAGE = {'wan': 1, 'hunyuan_image': 2}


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
            # sizes_tensor reads a tensor that is on the CPU on a GPU too.
            if 'fake_flash_attn' not in frame.f_code.co_filename and frame.f_code.co_name != 'sizes_tensor':
                self.seen.append(f'{name} {frame.f_code.co_filename}:{frame.f_lineno}')
        return func(*args, **(kwargs or {}))


def checkpoints(kind):
    return unsloth_checkpoint if kind == 'unsloth' else partial(checkpoint, use_reentrant=kind == 'reentrant')


def step(layers, inputs, run, everywhere=False, later_stage=False):
    """(outputs, gradients, reads of the blocks or of all layers) of a step whose blocks run in checkpoints. later_stage: the
    blocks get copies of what the first layers made."""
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
        if later_stage and i == blocks[0]:
            x = tuple(t.clone() for t in x)
        x = run(partial(block, layer), *x) if i in blocks else block(layer, *x) if everywhere else layer(x)
    x = [t for t in (x if isinstance(x, (tuple, list)) else (x,)) if t.numel()]
    sum((t.float() * noise(*t.shape)).sum() for t in x).backward()
    return x, [p.grad for p in parameters], reads.seen, len(blocks)


@pytest.mark.parametrize('kind', ['non-reentrant', 'reentrant', 'unsloth'])
@pytest.mark.parametrize('name', BUILD)
@pytest.mark.parametrize('later_stage', [False, True], ids=['first-stage', 'later-stage'])
def test_the_blocks_read_a_batch_once(clean, importable, monkeypatch, name, kind, later_stage):
    from comfy.ldm.flux import layers as flux_layers
    monkeypatch.setattr(flux_layers.DoubleStreamBlock, 'forward', patches.double_stream_forward)  # as in training
    monkeypatch.setattr(flux_layers.SingleStreamBlock, 'forward', patches.single_stream_forward)
    torch.manual_seed(0)
    layers, inputs = BUILD[name](monkeypatch)
    run = partial(step, layers, inputs, checkpoints(kind), later_stage=later_stage)
    out, grads, seen, blocks = run()
    assert len(seen) == (READ if later_stage else READ_ON_THE_FIRST_STAGE).get(name, 0), seen
    # The next batch has its own numbers.
    assert len(run()[2]) == len(seen)

    monkeypatch.setattr(common.TensorCache, 'get', lambda self, tensor, key, build: build())
    want, want_grads, every_time, _ = run()
    if name in READ:
        assert len(every_time) >= 2 * blocks, 'what the blocks would read without it'
    for a, b in zip([*out, *grads], [*want, *want_grads]):
        assert (a is None and b is None) or torch.equal(a, b)
    assert sum(g is not None and bool(g.any()) for g in grads) > len(grads) // 3


@pytest.mark.parametrize('name', [name for name in BUILD if name not in ('flux', 'qwen_image')])
def test_the_last_layer_waits_for_nothing(clean, importable, monkeypatch, name):
    """The sizes it reads are the first layer's own. A read there would hold the loss and the backward back until the GPU is
    through with all the blocks."""
    layers, x = BUILD[name](monkeypatch)
    reads = Reads()
    for layer in layers:
        with reads if layer is layers[-1] else contextlib.nullcontext():
            x = layer(x)
    assert not reads.seen


# What the blocks and the last layer read that no first layer knows: the lengths of the captions, how many tokens of a Beers batch
# have a text loss, and how many tokens each expert of HiDream gets, in each of the blocks.
LENGTHS_READ = {'moss_image': 2, 'omnigen2': 2, 'hunyuan_image': 2, 'beers': 1, 'hidream': 6, 'flux': 1, **{name: 1 for name in MODELS if name.startswith('wan')}}


def refine_no_references(monkeypatch):
    """OmniGen2's refiner of the reference images runs without any too, on no tokens, which the stand-in cannot."""
    from flash_attn import flash_attn_varlen_func
    monkeypatch.setattr(importlib.import_module('models.omnigen2'), '_flash_attn_2_varlen', lambda q, *args, **kwargs: (
        flash_attn_varlen_func(q, *args, **kwargs) if len(q) else q))


# HunyuanVideo is in BUILD.
@pytest.mark.parametrize('name', [name for name in MODELS if name != 'hunyuan_video'])
def test_no_block_nor_last_layer_of_any_model_reads_the_sizes_back(clean, importable, monkeypatch, name):
    """The networks of tools/check_training_speed.py, one of every model that train.py has."""
    with flash_attn_importable():
        net = build_net(name)
        if name == 'omnigen2':
            refine_no_references(monkeypatch)
        for module in net.modules():
            module.train()
        reads, x = Reads(), net.inputs
        first = next((i for i, layer in enumerate(net.layers) if net.kind_of(layer) is not None), 1)
        with torch.no_grad():
            for i, layer in enumerate(net.layers):
                with reads if i >= first else contextlib.nullcontext():
                    x = layer(x)
    assert len(reads.seen) == LENGTHS_READ.get(name, 0), reads.seen


def with_flash_attn(name, monkeypatch, lengths):
    """(layers, inputs, a function that gives the submodule's own code back) of Lumina 2, OmniGen2 and HiDream as they run
    where flash-attn is installed, which the stand-in is here."""
    from flash_attn import flash_attn_varlen_func
    from flash_attn.bert_padding import index_first_axis, pad_input, unpad_input
    from tools import training_speed_models as made
    module = importlib.import_module(f'models.{name}')
    if name == 'omnigen2':
        code, cls, method = module.omnigen2_attention_processor, 'OmniGen2AttnProcessorFlash2Varlen', '_upad_input'
        monkeypatch.setattr(code, 'flash_attn_varlen_func', flash_attn_varlen_func, raising=False)
        monkeypatch.setattr(code, 'pad_input', pad_input, raising=False)
        monkeypatch.setattr(getattr(code, cls), method, None)
        module.count_once()
        refine_no_references(monkeypatch)
    elif name == 'lumina_2':
        code, cls, method = module.lumina_2_model, 'JointAttention', '_upad_input'
    else:
        code, cls, method = importlib.import_module('hi_diffusers.models.moe'), 'MOEFeedForwardSwiGLU', 'forward'

    def as_written():
        spec = importlib.util.spec_from_file_location(code.__name__ + '_as_written', code.__file__)
        fresh = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fresh)
        vars(fresh).update(index_first_axis=index_first_axis, unpad_input=unpad_input)
        monkeypatch.setattr(getattr(code, cls), method, getattr(getattr(fresh, cls), method))
        if name != 'hidream':
            monkeypatch.setattr(code, 'pad_input', pad_input)

    monkeypatch.setattr(made.Build, 'lengths', lambda self, real=200, tiny=None: lengths)
    pipe, model, batch, _ = getattr(made, name)(made.Build(dtype=torch.bfloat16), [])
    if name == 'omnigen2':
        for part in model.modules():
            if hasattr(part, 'processor'):
                part.processor = getattr(code, cls)()
    model.train()
    return pipe.to_layers(), pipe.prepare_inputs(batch)[0], as_written


@pytest.mark.parametrize('kind', ['non-reentrant', 'reentrant'])
@pytest.mark.parametrize('lengths', [[9, 5], [16, 16]], ids=['padded', 'full'])
@pytest.mark.parametrize('name', ['lumina_2', 'omnigen2', 'hidream'])
def test_the_blocks_of_the_flash_attn_models_wait_less_and_give_the_same(clean, importable, monkeypatch, name, lengths, kind):
    layers, inputs, as_written = with_flash_attn(name, monkeypatch, lengths)

    def run():
        with torch.autocast('cpu', torch.bfloat16):   # the layers' own, for cuda, does nothing here
            out, grads, seen, blocks = step(layers, inputs, checkpoints(kind), everywhere=name != 'hidream')
        if name != 'hidream':   # those that pack the attention
            seen = [read for read in seen if re.search(r'/(attention|attention_processor|model)\.py:', read)]
        return out, grads, seen, blocks

    out, grads, seen, blocks = run()
    if name == 'hidream':
        # Its experts get other tokens in every block: one read in each, and one in its recomputation.
        assert len(seen) == 2 * blocks, seen
    else:
        # The masks of the caption, the picture and (OmniGen2) both or the reference images: the lengths, and what is padded.
        assert 2 <= len(seen) <= 6, seen
    as_written()
    want, want_grads, every_time, _ = run()
    assert len(every_time) >= (4 * blocks if name == 'hidream' else 4), every_time
    assert len(every_time) > len(seen), (every_time, seen)
    for a, b in zip([*out, *grads], [*want, *want_grads], strict=True):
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


def test_sizes_known_on_the_cpu_are_what_a_read_would_give():
    for values, dtype in (((3, 4), torch.int32), (torch.Size([2, 5]), None), (7, None), (True, None), ([[1, 2.5]], torch.int64)):
        tensor = common.sizes_tensor(values, 'cpu', dtype)
        assert common.numbers(tensor) == tensor.tolist() and type(common.numbers(tensor)) is type(tensor.tolist())
