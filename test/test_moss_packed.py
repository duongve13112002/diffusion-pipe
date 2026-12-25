"""MOSS-Image with [model] packed_attention: samples of several text lengths and reference sizes in one call of a block.

The reference is ComfyUI's forward, a sample at a time, as in test_moss_reference.py.
"""

import pytest
import torch

import comfy.ldm.modules.attention as comfy_attention
import comfy.ldm.moss_image.model as comfy_model
from models import moss_image as mi
from test.test_moss_image import loaded_pipeline, split_run, tiny_reference
from test.test_moss_reference import (BATCHES, CHECKPOINTS, SIZES, comfy_forward, latents_of, loss_weight, many_inputs,
                                      reference_gradients, run_checkpointed, trainable_pipeline, with_references)
from test.test_packed_attention import fake_varlen_attn
from utils import attention, common
from utils.stream_loss import StreamLayout, parse_stream_loss

ALL = {**BATCHES, 'one length, one without any': ([6, 6], [[(2, 4)], []]), 'text only': ([5, 9, 3], None), 'text only, one length': ([6, 6], None)}


@pytest.fixture(params=['pytorch', 'sub_quad'])
def packed(request, monkeypatch):
    """With PyTorch's SDPA, which ComfyUI runs on a GPU, and with the attention it runs on a CPU, which adds its mask."""
    monkeypatch.setattr(comfy_model, 'optimized_attention', getattr(comfy_attention, f'attention_{request.param}'))
    monkeypatch.setattr(attention, '_packed', 'split')
    monkeypatch.setattr(attention, '_backend', 'sdpa')
    attention.reset_counts()
    attention.install()
    yield request.param
    attention.uninstall()
    attention.reset_counts()


def batch_of(name):
    lengths, sizes = ALL[name]
    inputs = many_inputs(lengths)
    references = [[]] * len(lengths) if sizes is None else latents_of(sizes)
    return inputs, references, inputs if sizes is None else with_references(inputs, references)


def copies(batch):
    return tuple(t.clone() for t in batch)


def count_calls(pipe):
    calls = []
    for block in pipe.diffusion_model.layers:
        block.register_forward_hook(lambda m, args, kwargs, out: calls.append((args[0].shape[0], kwargs.get('kv_out') is not None,
                                                                              kwargs['mask'] is not None)), with_kwargs=True)
    return calls


@pytest.mark.parametrize('inference', [False, True], ids=['training path', 'inference kernels'])
@pytest.mark.parametrize('name', ALL)
def test_it_matches_comfyui(packed, name, inference):
    reference = tiny_reference()
    pipe = loaded_pipeline(reference)
    inputs, references, batch = batch_of(name)
    with torch.no_grad():
        expected = comfy_forward(reference, inputs, references, inference=inference) if ALL[name][1] else torch.cat([
            comfy_forward(reference, [t[i:i + 1] for t in inputs], [[]], inference=inference) for i in range(len(inputs[0]))])
        got = pipe.pipeline_model(copies(batch))
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)
    # Pictures of other shapes and equal areas differ in their positions only: nothing is padded.
    counts = [sum(h * w for h, w in sample) for sample in ALL[name][1] or [[]] * len(ALL[name][0])]
    mixed = len(set(zip(ALL[name][0], counts))) > 1
    assert bool(attention.packed_counts().get(attention.PACKED_SPLIT)) == (packed == 'pytorch' and mixed)


@pytest.mark.parametrize('kind', CHECKPOINTS)
@pytest.mark.parametrize('sizes', [SIZES, None], ids=['references', 'text only'])
def test_gradients_match_comfyui(packed, kind, sizes):
    reference = tiny_reference()
    pipe = trainable_pipeline(reference)
    inputs, weight = many_inputs([5, 8]), loss_weight()
    references = [[], []] if sizes is None else latents_of(sizes)
    expected = reference_gradients(reference, inputs, references, weight)
    calls = count_calls(pipe)
    out = run_checkpointed(pipe, copies(inputs) if sizes is None else with_references(inputs, references), kind)
    assert {(n, mask) for n, _, mask in calls} == {(2, True)}
    (out * weight).sum().backward()
    for name, p in pipe.diffusion_model.named_parameters():
        torch.testing.assert_close(p.grad, expected[name], rtol=1e-3, atol=1e-5 * float(expected[name].abs().max()) + 1e-9, msg=name)


@pytest.mark.parametrize('cut', [1, 2, 3, 4])
def test_a_stage_cut_at_every_layer(packed, cut):
    reference = tiny_reference()
    pipe = trainable_pipeline(reference)
    inputs, references, weight = many_inputs([5, 8]), latents_of(SIZES), loss_weight()
    expected = reference_gradients(reference, inputs, references, weight)
    split_run(pipe.to_layers(), with_references(inputs, references), cut, weight)
    for name, p in pipe.diffusion_model.named_parameters():
        torch.testing.assert_close(p.grad, expected[name], rtol=1e-3, atol=1e-5 * float(expected[name].abs().max()) + 1e-9, msg=name)


def test_one_length_runs_as_before_without_a_mask(packed):
    pipe = loaded_pipeline(tiny_reference())
    calls = count_calls(pipe)
    with torch.no_grad():
        pipe.pipeline_model(copies(batch_of('one group')[2]))
    assert set(calls) == {(2, True, False), (2, False, False)}
    assert not attention.packed_counts()


def test_equal_references_need_no_mask_of_their_own(packed):
    pipe = loaded_pipeline(tiny_reference())
    calls = count_calls(pipe)
    with torch.no_grad():
        pipe.pipeline_model(with_references(many_inputs([5, 6]), latents_of([[(2, 3)], [(2, 3)]])))
    assert set(calls) == {(2, True, False), (2, False, True)}


def test_padding_does_not_leak(packed):
    """What sits in the padding of the text, the references and between the layers changes nothing."""
    reference = tiny_reference()
    pipe = loaded_pipeline(reference)
    inputs, references = many_inputs([5, 8]), latents_of(SIZES)
    batch = with_references(inputs, references)
    layers = pipe.to_layers()
    with torch.no_grad():
        expected = pipe.pipeline_model(copies(batch))
        x, sigma, text, mask, tokens, sizes = copies(batch)
        text[~mask.bool()] = float('nan')
        for i, sample in enumerate(references):
            tokens[i, sum(latent[0].numel() for latent in sample):] = 1e3
        out = (x, sigma, text, mask, tokens, sizes)
        for layer in layers:
            out = layer(out)
    torch.testing.assert_close(out, expected, rtol=1e-6, atol=1e-6)


def test_the_rows_between_layers_are_zero_where_padded(packed):
    pipe = loaded_pipeline(tiny_reference())
    batch = with_references(many_inputs([5, 8]), latents_of(SIZES))
    with torch.no_grad():
        for layer in pipe.to_layers()[:-1]:
            batch = layer(batch)
            if len(batch) > 6:
                hidden, _, _, lengths, _, refs, _, sizes = batch
                for i in range(2):
                    assert not hidden[i, 15 + int(lengths[i]):].any() and hidden[i, 14 + int(lengths[i])].any()
                    n = int(sizes[i].prod(-1).sum())
                    assert not refs[i, n:].any() and refs[i, n - 1].any()


def test_a_sample_without_references_keeps_its_row(packed):
    pipe = loaded_pipeline(tiny_reference())
    batch = with_references(many_inputs([5, 5]), latents_of([[(2, 3)], []]))
    with torch.no_grad():
        for layer in pipe.to_layers()[:-1]:
            batch = layer(batch)
            if len(batch) > 6:
                assert batch[5].shape[:2] == (2, 6) and batch[5][0].any() and not batch[5][1].any()


@pytest.mark.parametrize('lengths, sizes, expected', [
    # the padding of references counts for the samples that have some
    ([5, 5, 5, 5], [[], [], [], [(10, 10)]], [[0, 1, 2, 3]]),
    # six short samples padded for one long, where two alike would be joined
    ([5, 5, 5, 5, 5, 5, 14], None, [[0, 1, 2, 3, 4, 5], [6]]),
    ([5, 14], None, [[0, 1]]),
    ([200, 5], None, [[0], [1]]),
    ([5, 8, 5], None, [[0, 1, 2]]),
    ([5, 8, 5], [[(3, 3)], [(3, 3)], [(4, 3)]], [[0, 1, 2]]),
    # nine times the reference tokens: padding the small ones to them would cost more than a second call
    ([5, 5, 5], [[(2, 2)], [(6, 6)], [(2, 3)]], [[0, 2], [1]]),
    ([5, 200], None, [[0], [1]]),
])
def test_how_a_batch_is_grouped(lengths, sizes, expected):
    groups = mi._groups(lengths, sizes, 15, packed=True)
    assert [g.indices for g in groups] == expected
    for g in groups:
        assert g.lengths == [lengths[i] for i in g.indices]
        assert g.shapes == [() if sizes is None else tuple(sizes[i]) for i in g.indices]
    # [zero] stage = 3 without packing: a call for each sample on every rank
    assert [g.indices for g in mi._groups(lengths, sizes, 15, separate=True)] == [[i] for i in range(len(lengths))]


def test_padding_stays_within_the_limit():
    generator = torch.Generator().manual_seed(0)
    for _ in range(50):
        lengths = torch.randint(1, 300, (8,), generator=generator).tolist()
        sizes = torch.randint(1, 30, (8, 2, 2), generator=generator)
        groups = mi._groups(lengths, sizes, 256, packed=True)
        assert sorted(i for g in groups for i in g.indices) == list(range(8))
        for g in groups:
            real = sum(256 + n + mi._tokens(s) for n, s in zip(g.lengths, g.shapes))
            assert len(g.indices) * (256 + g.length + g.reference_length) <= real * (1 + mi.MAX_PADDING) + 1e-6


def padding_of(groups, image_tokens):
    rows = [len(g.indices) * (image_tokens + g.length) + sum(map(bool, g.shapes)) * g.reference_length for g in groups]
    return sum(rows) - sum(image_tokens + n + mi._tokens(s) for g in groups for n, s in zip(g.lengths, g.shapes))


def test_an_agreed_number_of_groups():
    """[zero] stage = 3: every rank makes the same number of block calls, each with references where the batch has some."""
    generator = torch.Generator().manual_seed(0)
    for trial in range(60):
        lengths = torch.randint(1, 300, (6,), generator=generator).tolist()
        sizes = None if trial % 3 == 0 else torch.randint(1, 30, (6, 2, 2), generator=generator)
        if trial % 3 == 2:
            sizes[torch.randperm(6, generator=generator)[:trial % 5 + 1]] = 0
        sizes = None if sizes is None else sizes.tolist()
        possible = 6 if sizes is None else sum(any(h * w for h, w in s) for s in sizes)
        padding = []
        for calls in range(1, possible + 1):
            groups = mi._groups(lengths, sizes, 256, separate=True, packed=True, calls=calls)
            assert len(groups) == calls and sorted(i for g in groups for i in g.indices) == list(range(6))
            assert all(g.lengths == [lengths[i] for i in g.indices] for g in groups)
            assert sizes is None or all(any(g.shapes) for g in groups)
            padding.append(padding_of(groups, 256))
        assert padding == sorted(padding, reverse=True)
        if possible == 6:
            assert padding[-1] == 0


def test_the_padding_of_references_counts_when_calls_are_joined():
    # by the text alone the first two samples would share a call; the pictures of the last two are alike
    sizes = [[(1, 2)], [(5, 8)], [(6, 8)]]
    assert [g.indices for g in mi._groups([5, 5, 14], sizes, 16, packed=True, calls=2)] == [[0], [1, 2]]
    assert [g.indices for g in mi._groups([5, 5, 14], None, 16, packed=True, calls=2)] == [[0, 1], [2]]


def test_no_more_calls_than_samples_with_references(monkeypatch):
    """Every group runs its references through the block: one without any would make a call less."""
    monkeypatch.setattr(attention, 'packed_active', lambda: True)
    state = mi.LayerState(None, torch.float32, same_calls=True)
    assert state.agreed_calls([10, 10, 1000], [[(0, 0)], [(2, 2)], [(0, 0)]], 16, 'cpu') == 1
    assert state.agreed_calls([10, 10, 1000], [[(2, 2)], [(2, 2)], [(0, 0)]], 16, 'cpu') == 2


def test_neighbours_that_add_the_least_padding_share_a_call():
    groups = mi._groups([100, 10, 104, 200, 12], None, 256, packed=True, calls=3)
    assert [g.indices for g in groups] == [[0, 2], [1, 4], [3]]


@pytest.mark.parametrize('theirs, calls', [((1, 3), 2), ((3, 3), 3), ((3, 2), 2), ((1, 1), 2)])
def test_the_ranks_agree_on_the_most_calls_any_needs(monkeypatch, theirs, calls):
    """theirs: the calls another rank needs and the most it can make. This one needs 2 of 3."""
    state = mi.LayerState(None, torch.float32, same_calls=True)
    batch = [10, 10, 1000], None, 16, 'cpu'
    monkeypatch.setattr(attention, 'packed_active', lambda: True)
    assert state.agreed_calls(*batch) == 2

    def all_reduce(both, op):
        assert op == torch.distributed.ReduceOp.MAX and both.tolist() == [2, -3]
        both.copy_(torch.maximum(both, torch.tensor([theirs[0], -theirs[1]])))
    monkeypatch.setattr(torch.distributed, 'is_initialized', lambda: True)
    monkeypatch.setattr(torch.distributed, 'all_reduce', all_reduce)
    assert state.agreed_calls(*batch) == min(calls, theirs[1])
    monkeypatch.setattr(attention, 'packed_active', lambda: False)
    assert state.agreed_calls(*batch) is None, 'a call per sample needs no agreement'
    assert mi.LayerState(None, torch.float32).agreed_calls(*batch) is None


@pytest.mark.parametrize('kind', CHECKPOINTS)
@pytest.mark.parametrize('calls', [1, 2])
def test_the_blocks_and_their_recomputation_make_the_agreed_calls(packed, monkeypatch, kind, calls):
    reference = tiny_reference()
    pipe = trainable_pipeline(reference)
    pipe.layer_state.same_calls = True
    agreed = []
    monkeypatch.setattr(pipe.layer_state, 'agreed_calls', lambda *a: agreed.append(1) or calls)
    inputs, weight, references = many_inputs([5, 8]), loss_weight(), latents_of(SIZES)
    expected = reference_gradients(reference, inputs, references, weight)
    seen = count_calls(pipe)
    out = run_checkpointed(pipe, with_references(inputs, references), kind)
    # Two calls for each group: its references, then the picture and the text.
    forward = 2 * calls * len(pipe.diffusion_model.layers)
    assert len(seen) == forward
    (out * weight).sum().backward()
    assert (len(seen) > forward) == (kind != 'none') and {n for n, *_ in seen} == {2 // calls}
    for name, p in pipe.diffusion_model.named_parameters():
        if name in expected:
            torch.testing.assert_close(p.grad, expected[name], rtol=1e-3, atol=1e-5, msg=lambda m, n=name: f'{n}: {m}')


def test_lengths_and_sizes_are_read_once_per_batch(packed, monkeypatch):
    pipe = loaded_pipeline(tiny_reference())
    read, get = [], common._numbers.get
    monkeypatch.setattr(common._numbers, 'get',
                        lambda tensor, key, build: get(tensor, key, lambda: read.append(tensor.shape) or build()))
    with torch.no_grad():
        pipe.pipeline_model(with_references(many_inputs([5, 8]), latents_of(SIZES)))
    assert len(read) == 3, 'the text lengths, the sizes of the pictures and of the references, not once per block'


@pytest.mark.parametrize('prompts, others', [([5, 8, 5], [4, 4, 4]), ([4, 4, 4], [5, 8, 5]), ([5, 60, 5], [8, 5, 5]),
                                             ([8, 5, 5], [5, 60, 5]), ([5, 5, 5], [60, 5, 5]),
                                             ([60, 5, 5], [5, 5, 5])])
@pytest.mark.parametrize('sizes', [[[(3, 5)]] * 3, [[(3, 5)], [], [(2, 2)]]], ids=['all', 'one without'])
def test_the_kept_references_serve_prompts_of_other_lengths(packed, prompts, others, sizes):
    reference = tiny_reference()
    pipe = loaded_pipeline(reference)
    references = latents_of(sizes)
    for fresh, lengths, seed in ((True, prompts, 2), (False, others, 3), (False, prompts, 2)):
        inputs = many_inputs(lengths, seed)
        with torch.no_grad(), pipe.rl_branch('cond' if fresh else 'uncond', 0, fresh):
            got = pipe.pipeline_model(with_references(inputs, references))
        torch.testing.assert_close(got, comfy_forward(reference, inputs, references, inference=True), rtol=1e-5, atol=1e-5)


def test_the_fold_and_skipped_blocks(packed):
    reference = tiny_reference()
    inputs, references = many_inputs([5, 8]), latents_of(SIZES)
    pipe = loaded_pipeline(reference)
    mi.fold_stream(pipe.diffusion_model, 1 / 16)
    pipe.layer_state.fold = 1 / 16
    pipe.layer_state.skip_layers = frozenset([1])
    options = {'patches_replace': {'dit': {('single_block', 1): lambda args, extra: {'img': args['img']}}}}
    with torch.no_grad():
        got = pipe.pipeline_model(with_references(inputs, references))
        torch.testing.assert_close(got, comfy_forward(reference, inputs, references, options), rtol=1e-4, atol=1e-4)


def test_tables_are_computed_once_per_batch(packed):
    pipe = loaded_pipeline(tiny_reference())
    calls = []
    rope = pipe.layer_state.rope_fn
    pipe.layer_state.rope_fn = lambda *a: calls.append(a) or rope(*a)
    with torch.no_grad():
        pipe.pipeline_model(with_references(many_inputs([5, 8]), latents_of(SIZES)))
    assert len(calls) == 4  # per sample: the image and text, the references


@pytest.mark.parametrize('lengths', [[5, 6, 200, 210], [5, 6, 60, 62, 600, 620]])
def test_every_padded_group_keeps_its_table(packed, lengths):
    pipe = loaded_pipeline(tiny_reference())
    built, build = [], pipe.layer_state._padded_table
    pipe.layer_state._padded_table = lambda group, *a: built.append(group.indices) or build(group, *a)
    with torch.no_grad():
        pipe.pipeline_model(many_inputs(lengths))
    assert built == [[i, i + 1] for i in range(0, len(lengths), 2)], 'once per batch, not in every block'


def test_a_table_is_for_one_dtype(packed):
    state = loaded_pipeline(tiny_reference()).layer_state
    (group,) = state.groups([5, 8], None, 15)
    for dtype in (torch.float32, torch.bfloat16):
        assert state.tables(group, 3, 5, torch.device('cpu'), dtype).mask.dtype == dtype


def test_without_the_key_nothing_is_padded():
    state = loaded_pipeline(tiny_reference()).layer_state
    assert not attention.packed_active()
    assert [g.indices for g in state.groups([5, 8, 5], None, 15)] == [[0, 2], [1]]


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_the_packed_kernel_gets_every_padded_call(monkeypatch, dtype):
    """'varlen' through a stand-in: the call ComfyUI's attention makes is one the flash kernel can take."""
    calls = []
    monkeypatch.setattr(comfy_model, 'optimized_attention', comfy_attention.attention_pytorch)
    monkeypatch.setattr(attention, '_packed', 'varlen')
    monkeypatch.setattr(attention, '_varlen_attn', fake_varlen_attn(calls))
    monkeypatch.setattr(attention, 'device_ok', lambda t: True)
    attention.install()
    attention.reset_counts()
    try:
        pipe = loaded_pipeline(tiny_reference())
        pipe.diffusion_model.to(dtype)
        pipe.layer_state.compute_dtype = dtype
        inputs, references = many_inputs([5, 8]), latents_of(SIZES)
        with torch.no_grad():
            pipe.pipeline_model(with_references(inputs, references))
        n = len(pipe.diffusion_model.layers)
        assert attention.packed_counts() == {attention.PACKED_VARLEN: 2 * n + 2}
        assert calls[-1]['cu_k'] == [0, 15 + 5 + sum(h * w for h, w in SIZES[0]),
                                     15 * 2 + 5 + 8 + sum(h * w for sample in SIZES for h, w in sample)]
    finally:
        attention.uninstall()
        attention.reset_counts()


def test_the_stream_penalties_do_not_see_the_padding(packed, monkeypatch):
    """stream_loss's numbers, and their gradients, are those of the batch run a length at a time."""
    reference = tiny_reference()

    def numbers():
        pipe = trainable_pipeline(reference)
        blocks = pipe.diffusion_model.layers
        layout = StreamLayout(parse_stream_loss({'stream_loss': {
            'write': {'weight': 1, 'target': 0.1, 'k': 4}, 'concentration': {'weight': 1, 'k': 4}, 'rms': {'weight': 1}}}), len(blocks))
        pipe.layer_state.stream = layout
        batch = with_references(many_inputs([5, 14]), latents_of([[(2, 4)], [(2, 2)]]))
        for layer in pipe.to_layers()[:-1]:
            if isinstance(layer, mi.TransformerLayer):
                layer.train()
                assert layer.batch_shared_inputs == (4, 5)
                grouped = len(pipe.layer_state.groups([5, 14], [[(2, 4)], [(2, 2)]], 15))
            batch = layer(batch)
        stream = batch[5]
        assert stream.shape == (layout.new(batch[0]).shape[0],) and stream.any()
        stream.square().sum().backward()
        return grouped, stream.detach(), {name: p.grad for name, p in blocks.named_parameters() if p.grad is not None}
    together, got, grads = numbers()
    monkeypatch.setattr(attention, '_packed', None)
    alone, want, expected = numbers()
    assert (together, alone) == (1, 2)
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-6)
    assert grads.keys() == expected.keys()
    for name, grad in expected.items():
        torch.testing.assert_close(grads[name], grad, rtol=1e-3, atol=1e-5, msg=lambda m, n=name: f'{n}: {m}')


@pytest.mark.parametrize('stream', [False, True], ids=['plain', 'stream_loss'])
@pytest.mark.parametrize('refs', [False, True], ids=['text only', 'references'])
def test_nan_check_replays_every_layer_per_sample(packed, stream, refs):
    """The gradients the replay takes back are those the run gave: of a layer's shared outputs (the picture's size, the
    references' modulation, stream_loss's vector) whole, of the others the sample's."""
    from utils.nan_check import NanCheck
    pipe = trainable_pipeline(tiny_reference())
    if stream:
        pipe.layer_state.stream = StreamLayout(parse_stream_loss({'stream_loss': {'rms': {'weight': 0.1}}}),
                                               len(pipe.diffusion_model.layers))
    layers = pipe.to_layers()
    x = many_inputs([5, 8])
    x = with_references(x, latents_of(SIZES)) if refs else x
    inputs, outputs = {}, {}
    for i, layer in enumerate(layers):
        inputs[i] = tuple(t.detach() for t in x)
        x = layer(x)
        outputs[i] = x if isinstance(x, tuple) else (x,)
        for t in outputs[i]:
            if t.requires_grad:
                t.retain_grad()
    sum(t.square().sum() for t in outputs[i]).backward()
    check = NanCheck.__new__(NanCheck)
    check.layers, check.replaying, check.layer_inputs = layers, False, inputs
    check.output_grads = {i: {j: t.grad for j, t in enumerate(out) if t.grad is not None} for i, out in outputs.items()}
    for i in range(len(layers)):
        for sample in (None, 0, 1):
            assert check._replay(i, sample=sample) == [], (i, sample)
