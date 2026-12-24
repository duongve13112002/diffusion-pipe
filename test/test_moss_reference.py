"""MOSS-Image with reference images (control_path, control_path_2, ...) against ComfyUI's own forward with
ref_latents (index_timestep_zero_isolated, the node's `ai-toolkit` format), on CPU and tiny random models."""

import pytest
import torch
from torch.utils.checkpoint import checkpoint

import comfy.model_management

from models import moss_image as mi
from test.test_moss_image import (assert_grad_close, forward_inputs, loaded_pipeline, split_run, text_batch, tiny_reference,
                                  trained_lora_pipeline)
from test.test_moss_image import single_process  # noqa: F401  (autouse here too)

# Two samples of different text lengths with 1 and 3 references of different sizes.
SIZES = [[(3, 5)], [(2, 4), (5, 2), (4, 4)]]


def latents_of(sizes, seed=5):
    generator = torch.Generator().manual_seed(seed)
    return [[torch.randn(128, *size, generator=generator) for size in sample] for sample in sizes]


def comfy_forward(model, inputs, references, transformer_options=None, inference=False):
    """ComfyUI's forward, a sample at a time at its own text length and with its own references."""
    x, sigma, text, mask = inputs
    saved = comfy.model_management.in_training
    comfy.model_management.in_training = not inference
    try:
        return torch.cat([
            model(x[i:i + 1], sigma[i:i + 1], text[i:i + 1, mask[i].bool()],
                  transformer_options=dict(transformer_options or {}),
                  ref_latents=[latent[None] for latent in references[i]],
                  ref_latents_method='index_timestep_zero_isolated')
            for i in range(x.shape[0])])
    finally:
        comfy.model_management.in_training = saved


def with_references(inputs, references):
    return (*(t.clone() for t in inputs), *(t.clone() for t in mi.pack_references(references)))


def many_inputs(lengths, seed=2):
    _, (text, mask) = text_batch(list(lengths), seed=seed)
    torch.manual_seed(seed)
    return torch.randn(len(lengths), 128, 3, 5), torch.linspace(0.1, 0.9, len(lengths)), text, mask


BATCHES = {
    'one reference': ([6], [[(3, 5)]]),
    'three references': ([6], [[(2, 4), (5, 2), (4, 4)]]),
    'same length, other sizes': ([6, 6], SIZES),
    'other lengths, other sizes': ([5, 8], SIZES),
    'one group': ([6, 6], [[(2, 4), (3, 3)], [(2, 4), (3, 3)]]),
    'same area, other shape': ([6, 6], [[(2, 6)], [(3, 4)]]),
    'one sample without any': ([5, 8, 5], [[(3, 5)], [], [(3, 5), (2, 2)]]),
    'more groups than kept tables': (list(range(3, 15)), [[(1 + i % 5, 2 + i // 5)] for i in range(12)]),
}


@pytest.mark.parametrize('inference', [False, True], ids=['training path', 'inference kernels'])
@pytest.mark.parametrize('batch', BATCHES)
def test_layers_match_comfyui_with_references(batch, inference):
    lengths, sizes = BATCHES[batch]
    reference = tiny_reference()
    pipe = loaded_pipeline(reference)
    inputs, references = many_inputs(lengths), latents_of(sizes)
    with torch.no_grad():
        expected = comfy_forward(reference, inputs, references, inference=inference)
        got = pipe.pipeline_model(with_references(inputs, references))
        plain = pipe.pipeline_model(tuple(t.clone() for t in inputs))
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)
    # the references do something, so the comparison says something
    assert not torch.allclose(plain, expected, atol=1e-4)


def test_the_order_of_the_references_matters():
    pipe = loaded_pipeline(tiny_reference())
    inputs, references = many_inputs([6]), latents_of([[(3, 4), (3, 4)]])
    with torch.no_grad():
        out = pipe.pipeline_model(with_references(inputs, references))
        swapped = pipe.pipeline_model(with_references(inputs, [references[0][::-1]]))
    assert not torch.allclose(out, swapped, atol=1e-5)


def test_rope_tables_are_kept_from_layer_to_layer():
    pipe = loaded_pipeline(tiny_reference())
    calls = []
    rope = pipe.layer_state.rope_fn
    pipe.layer_state.rope_fn = lambda *a: calls.append(a) or rope(*a)
    lengths, sizes = BATCHES['more groups than kept tables']
    with torch.no_grad():
        pipe.pipeline_model(with_references(many_inputs(lengths), latents_of(sizes)))
    # one table per group for the image and text, one for its references, and none computed again
    assert len(calls) == 24


def test_pack_references_leaves_no_gap_for_an_absent_picture():
    a, b, c = latents_of([[(2, 3), (1, 2), (2, 2)]])[0]
    tokens, sizes = mi.pack_references([[a, None, b], [c, None, None]])
    assert sizes.dtype == torch.int64 and sizes.tolist() == [[[2, 3], [1, 2]], [[2, 2], [0, 0]]]
    assert tokens.shape == (2, 8, 128)
    torch.testing.assert_close(tokens[0], torch.cat([a.flatten(1).T, b.flatten(1).T]))
    torch.testing.assert_close(tokens[1, :4], c.flatten(1).T)
    assert not tokens[1, 4:].any()
    assert mi.pack_references([[None], []]) is None


def reference_gradients(reference, inputs, references, weight):
    reference.zero_grad()
    out = comfy_forward(reference, inputs, references)
    (out * weight).sum().backward()
    return {n: p.grad.clone() for n, p in reference.named_parameters()}


# The tensors one by one, as DeepSpeed calls the checkpoint function: a reentrant one looks at its own arguments only.
CHECKPOINTS = {
    'none': lambda layer, x: layer(x),
    'non-reentrant': lambda layer, x: checkpoint(lambda *t: layer(t), *x, use_reentrant=False),
    'reentrant': lambda layer, x: checkpoint(lambda *t: layer(t), *x, use_reentrant=True),
}


def run_checkpointed(pipe, inputs, kind):
    x = inputs
    for layer in pipe.to_layers():
        run = CHECKPOINTS[kind] if type(layer).__name__ in pipe.checkpointable_layers else CHECKPOINTS['none']
        x = run(layer, x)
    return x


def trainable_pipeline(reference):
    pipe = loaded_pipeline(reference)
    for p in pipe.diffusion_model.parameters():
        p.requires_grad_(True)
    return pipe


def loss_weight(batch=2):
    return torch.randn(batch, 128, 3, 5, generator=torch.Generator().manual_seed(3))


@pytest.mark.parametrize('kind', CHECKPOINTS)
def test_full_fine_tune_gradients_match_comfyui(kind):
    reference = tiny_reference()
    pipe = trainable_pipeline(reference)
    inputs, references, weight = many_inputs([5, 8]), latents_of(SIZES), loss_weight()
    expected = reference_gradients(reference, inputs, references, weight)
    out = run_checkpointed(pipe, with_references(inputs, references), kind)
    (out * weight).sum().backward()
    for name, p in pipe.diffusion_model.named_parameters():
        assert_grad_close(p.grad, expected[name], name)


@pytest.mark.parametrize('kind', CHECKPOINTS)
def test_lora_gradients_are_the_same_with_checkpointing(kind):
    """The adapter's parameters and no others; the references move them."""
    inputs, references = many_inputs([5, 8]), latents_of(SIZES)
    grads = {}
    for how, batch in ((kind, with_references(inputs, references)), ('none', with_references(inputs, references)),
                       ('t2i', inputs)):
        pipe = trained_lora_pipeline(tiny_reference())
        out = run_checkpointed(pipe, tuple(t.clone() for t in batch), 'none' if how == 't2i' else how)
        (out * loss_weight()).sum().backward()
        assert all((p.grad is not None) == ('lora_' in n) for n, p in pipe.diffusion_model.named_parameters())
        grads[how] = {n: p.grad for n, p in pipe.diffusion_model.named_parameters() if p.grad is not None}
    for name, grad in grads[kind].items():
        assert_grad_close(grad, grads['none'][name], name)
    assert any(not torch.allclose(g, grads['t2i'][n], rtol=1e-3) for n, g in grads[kind].items())


@pytest.mark.parametrize('cut', [1, 2, 3, 4])
def test_a_stage_cut_at_every_layer_gives_the_same_gradients(cut):
    reference = tiny_reference()
    pipe = trainable_pipeline(reference)
    inputs, references, weight = many_inputs([5, 8]), latents_of(SIZES), loss_weight()
    expected = reference_gradients(reference, inputs, references, weight)
    split_run(pipe.to_layers(), with_references(inputs, references), cut, weight)
    for name, p in pipe.diffusion_model.named_parameters():
        assert_grad_close(p.grad, expected[name], name)


@pytest.mark.parametrize('skip', [(0,), (1,), (0, 2)])
def test_a_skipped_block_still_runs_the_references(skip):
    """As ComfyUI: preprocess_refs goes through every block, skip-layer guidance replaces the main stream's only."""
    reference = tiny_reference()
    pipe = loaded_pipeline(reference)
    inputs, references = many_inputs([5, 8]), latents_of(SIZES)
    options = {'patches_replace': {'dit': {('single_block', i): (lambda args, extra: {'img': args['img']}) for i in skip}}}
    pipe.layer_state.skip_layers = frozenset(skip)
    with torch.no_grad():
        expected = comfy_forward(reference, inputs, references, options)
        got = pipe.pipeline_model(with_references(inputs, references))
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)


def test_the_fp16_fold_leaves_the_output_as_it_was():
    reference = tiny_reference()
    inputs, references = many_inputs([5, 8]), latents_of(SIZES)
    pipe = loaded_pipeline(reference)
    mi.fold_stream(pipe.diffusion_model, 1 / 16)
    pipe.layer_state.fold = 1 / 16
    streams = []
    pipe.pipeline_model.layers[2].register_forward_hook(lambda m, a, out: streams.append(out[-3]))
    with torch.no_grad():
        got = pipe.pipeline_model(with_references(inputs, references))
        torch.testing.assert_close(got, comfy_forward(reference, inputs, references), rtol=1e-4, atol=1e-4)
    plain = loaded_pipeline(reference)
    plain.pipeline_model.layers[2].register_forward_hook(lambda m, a, out: streams.append(out[-3]))
    with torch.no_grad():
        plain.pipeline_model(with_references(inputs, references))
    torch.testing.assert_close(streams[0] * 16, streams[1], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize('prompts, others', [([5, 8, 5], [4, 4, 4]), ([4, 4, 4], [5, 8, 5]), ([5, 8, 5], [8, 5, 5])],
                         ids=['one group after two', 'two groups after one', 'two other groups'])
@pytest.mark.parametrize('sizes', [[[(3, 5)]] * 3, [[(3, 5)], [], [(3, 5)]]], ids=['all', 'one without'])
def test_the_kept_references_serve_prompts_of_other_lengths(prompts, others, sizes):
    """Guidance on a batch of several prompts ([turbo]): the empty prompts, all of one length, are not grouped as the prompts are."""
    reference = tiny_reference()
    pipe = loaded_pipeline(reference)
    references, runs = latents_of(sizes), []
    block = pipe.diffusion_model.layers[0]
    block.register_forward_hook(lambda module, args, kwargs, out: runs.append(kwargs.get('kv_out') is not None), with_kwargs=True)
    for fresh, lengths, seed in ((True, prompts, 2), (False, others, 3), (False, prompts, 2), (True, others, 4)):
        inputs = many_inputs(lengths, seed)
        # A new call has other references.
        references = latents_of(sizes, seed) if fresh else references
        runs.clear()
        with torch.no_grad(), pipe.rl_branch('cond' if fresh else 'uncond', 0, fresh):
            got = pipe.pipeline_model(with_references(inputs, references))
        torch.testing.assert_close(got, comfy_forward(reference, inputs, references, inference=True), rtol=1e-5, atol=1e-5)
        assert any(runs) == fresh
