"""The other features of the repository with [model] packed_attention on.

Tests written for those features run here a second time, with samples of several lengths in one call of a block: block swap,
activation checkpointing, pipeline stages, ZeRO-3, adapters, stream_loss, teachers, [rl], [turbo] and float8 weights. Each
compares with ComfyUI, with one stage or with no checkpointing, so packing has to give the same numbers there.
"""

import importlib

import pytest
import torch

import comfy.ldm.modules.attention as comfy_attention
import comfy.ldm.moss_image.model as comfy_model
from models.moss_image import KEEP_IN_HIGH_PRECISION
from test import test_packed_models as packed_models, test_rl_models, test_turbo_models
from test.packed_workers import ASK
from test.test_comfy_equivalence import pytorch_attention, run_layers, training_path  # noqa: F401
from test.test_fp8_training import FakeTE
from test.test_moss_image import (Runner, single_process, tiny_reference,  # noqa: F401
                                  test_activation_checkpointing_recomputes_the_same_gradients,
                                  test_fp8_diffusion_model_dtype_matches_fp8_rounded_weights,
                                  test_full_fine_tune_gradients_match_the_reference,
                                  test_lora_gradients_reach_only_the_adapter,
                                  test_pipeline_stages_pass_gradients_across_the_cut)
from test.test_moss_reference import (CHECKPOINTS, many_inputs, run_checkpointed,  # noqa: F401
                                      test_a_skipped_block_still_runs_the_references,
                                      test_lora_gradients_are_the_same_with_checkpointing,
                                      test_the_fp16_fold_leaves_the_output_as_it_was, trainable_pipeline)
from test.test_moss_reference_run import (encoders, make_data, mixed_config, on_cpu, run_batches, run_pipeline,  # noqa: F401
                                          test_a_teacher_with_references_sees_them_as_comfyui_does,
                                          test_checkpointing_changes_no_gradient_of_a_reference_batch_with_its_teacher,
                                          test_two_stages_train_mixed_batches_with_a_teacher_as_one_stage_does,
                                          test_zero_3_takes_ranks_whose_batches_group_differently)
from test.test_moss_teacher_pipeline import (  # noqa: F401
    test_two_stage_loss_is_the_one_stage_loss_with_the_teacher_in_its_own_pipeline)
from test.test_offloading import test_one_swap_per_layer_and_backward_pass  # noqa: F401
from test.test_rl_models import copied_norms  # noqa: F401
from test.test_stream_loss import (test_checkpointing_gives_the_same_penalty_gradients,  # noqa: F401
                                   test_stages_pass_the_vector_across_the_cut,
                                   test_the_carried_vector_matches_comfyuis_forward)
from test.test_vae_on_the_fly import local_workers  # noqa: F401
from test.turbo_fixtures import without_networks
from utils import attention, fp8_training


# Batches of one length, and the test that only encodes. (packed_if_asked looks at the other processes' calls.)
NOTHING_TO_PACK = ('lengths0', 'lengths1', 'one length', 'caches', 'compile',
                   'rl_makes_and_trains_pictures[moss_image]')


@pytest.fixture(autouse=True)
def packed(request, monkeypatch):
    monkeypatch.setenv(ASK, '1')
    monkeypatch.setattr(comfy_model, 'optimized_attention', comfy_attention.attention_pytorch)
    monkeypatch.setattr(attention, '_backend', 'sdpa')
    monkeypatch.setattr(attention, '_packed', 'split')
    attention.reset_counts()
    attention.install()
    yield
    calls = sum(attention.packed_counts().values())
    attention.uninstall()
    attention.reset_counts()
    assert (calls == 0) == any(name in request.node.name for name in NOTHING_TO_PACK), calls


@pytest.mark.parametrize('kind', CHECKPOINTS)
def test_the_calls_of_a_step(kind):
    """One call of a block for the whole batch, and as many again when a checkpoint runs it a second time."""
    pipe = trainable_pipeline(tiny_reference())
    calls = []
    for block in pipe.diffusion_model.layers:
        block.register_forward_hook(lambda module, args, output: calls.append(args[0].shape[0]))
    run_checkpointed(pipe, many_inputs([5, 9, 7]), kind).square().mean().backward()
    assert calls == [3] * len(pipe.diffusion_model.layers) * (1 if kind == 'none' else 2)


def test_turning_it_off_and_on_encodes_nothing_again_from_the_caches(encoders, tmp_path, monkeypatch, on_cpu):  # noqa: F811
    make_data(tmp_path)
    config = mixed_config(tmp_path)
    encoded, results = [], []
    for value in (False, True, 'split', None):
        pipe = run_pipeline(encoders[0], config, monkeypatch, **({} if value is None else {'packed_attention': value}))
        encode, encode_text = pipe.vae_encode, pipe.encode_prompt
        monkeypatch.setattr(pipe, 'vae_encode', lambda *a, **k: encoded.append('image') or encode(*a, **k))
        monkeypatch.setattr(pipe, 'encode_prompt', lambda *a, **k: encoded.append('text') or encode_text(*a, **k))
        _, result = run_batches(pipe, config)
        results.append(result)
        if value is False:
            assert {'image', 'text'} == set(encoded), 'the first run fills the caches'
            del encoded[:]
        assert encoded == [], f'packed_attention = {value} encoded again'
    for result in results[1:]:
        for batch, first in zip(result, results[0], strict=True):
            assert batch.keys() == first.keys()
            for key in ('latents', 'prompt_embeds', 'control_latents'):
                for a, b in zip(batch.get(key, []), first.get(key, []), strict=True):
                    assert torch.equal(a, b)


def test_a_checkpoint_of_one_setting_resumes_with_the_other(monkeypatch):
    """DeepSpeed saves each layer under its index."""
    kept = {}
    for value in ('split', None):
        monkeypatch.setattr(attention, '_packed', value)
        pipe = trainable_pipeline(tiny_reference())
        layers = pipe.to_layers()
        kept[value] = [(type(layer).__name__, sorted(layer.state_dict())) for layer in layers]
        if value == 'split':
            Runner(layers)(many_inputs([5, 9]))
            assert [sorted(layer.state_dict()) for layer in layers] == [names for _, names in kept[value]], 'no buffer is left'
    assert kept['split'] == kept[None]


@pytest.fixture
def te():
    backend = FakeTE()
    fp8_training.reset(backend)
    yield backend
    fp8_training.reset()


@pytest.mark.parametrize('recipe', ['delayed', 'mxfp8'])
def test_fp8_training_takes_a_mixed_batch_in_one_call_of_each_layer(te, monkeypatch, recipe):
    pipe = trainable_pipeline(tiny_reference())
    head = pipe.diffusion_model.layers[0].q_norm.weight.shape[0]
    monkeypatch.setattr(fp8_training, 'MXFP8_ATTENTION_HEAD', head)
    for key, p in pipe.diffusion_model.named_parameters():
        if not any(keep in key for keep in KEEP_IN_HIGH_PRECISION):
            p.data = p.data.to(torch.bfloat16)
    pipe.compute_dtype = pipe.layer_state.compute_dtype = torch.bfloat16
    config = {'model': {'type': 'moss_image'}, 'fp8_training': {'attention': True, 'attention_recipe': recipe}}
    fp8_training.apply_fp8_training_config_defaults(config)
    fp8_training.configure_settings(config)
    pipe.model_config['dtype'] = torch.bfloat16
    fp8_training.prepare_model(pipe)
    layers = pipe.to_layers()
    inputs = many_inputs([5, 9, 7])
    seen = []
    for _ in range(3):
        te.attention_calls.clear()
        fp8_training.reset_counts()
        with fp8_training.step_scope(training=True), torch.autocast('cpu', torch.bfloat16):
            Runner(layers)(tuple(t.clone() for t in inputs)).float().square().mean().backward()
        seen.append((len(te.attention_calls), {call['mask_type'] for call in te.attention_calls}, dict(fp8_training.counts()[1])))
    blocks = len(pipe.diffusion_model.layers)
    # The blocks of the text refiner are outside: they never run fp8 attention, and are packed.
    assert seen[-1] == (blocks, {'padding'}, {'fp8': blocks, 'calls outside the transformer blocks': 2})


@pytest.mark.parametrize('name', ['ideogram46', 'z_image', 'krea2', 'moss_image'])
def test_turbo_steps_a_micro_batch_of_two_prompts(tmp_path, monkeypatch, copied_norms, name):  # noqa: F811
    without_networks(monkeypatch)
    for module in ('models.base', 'models.moss_image'):
        monkeypatch.setattr(importlib.import_module(module), 'is_main_process', lambda: True)
    test = {'ideogram46': lambda: test_turbo_models.test_ideogram46_with_references(tmp_path, 'dmd'),
            'z_image': lambda: test_turbo_models.test_z_image(tmp_path, 'dmd'),
            'krea2': lambda: test_turbo_models.test_krea2(tmp_path, 'dmd'),
            'moss_image': lambda: test_turbo_models.test_moss_image(tmp_path, 2, 'dmd')}
    test[name]()


@pytest.mark.parametrize('name', ['ideogram46', 'moss_image'])
def test_rl_makes_and_trains_pictures(name):
    {'ideogram46': test_rl_models.test_ideogram46_with_references, 'moss_image': lambda: test_rl_models.test_moss_image(2)}[name]()


@pytest.mark.parametrize('name', packed_models.CASES)
def test_compile_keeps_the_masks_and_the_result(name, monkeypatch):
    """compile = true ignores packed_attention; the masks the models now make have to trace all the same."""
    attention.uninstall()
    monkeypatch.setattr(attention, '_packed', None)
    layers, inputs, _ = packed_models.CASES[name](packed_models.LENGTHS.get(name, [9, 4, 6]))
    copies = lambda: tuple(t.clone() for t in inputs)
    with torch.no_grad():
        expected = run_layers(layers, copies())
        compiled = [torch.compile(layer, backend='eager', dynamic=True) for layer in layers]
        for _ in range(2):
            torch.testing.assert_close(run_layers(compiled, copies()), expected, rtol=1e-4, atol=1e-5)
