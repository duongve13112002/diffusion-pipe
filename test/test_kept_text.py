"""The captions a frozen text encoder in the first pipeline layer has just encoded are kept for the next forwards
(utils/kept_text.py): how often the encoder runs, that the rows are the ones it gives, and that nothing stays behind."""

import datetime
import os
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
import torch.multiprocessing as mp
import transformers
from torch import nn

from utils import fp8_training, kept_text

TOKENS = 16


class Encoder(nn.Module):
    """A row depends on the caption's tokens before it. `ran` has the number of captions of every forward."""

    def __init__(self, width=6):
        super().__init__()
        generator = torch.Generator().manual_seed(0)
        self.embed = nn.Parameter(torch.randn(50, width, generator=generator), requires_grad=False)
        self.ran = []

    def forward(self, ids, mask):
        self.ran.append(len(ids))
        rows = (self.embed[ids] * mask[..., None]).cumsum(1).sin()
        return rows * mask[..., None]


class First(nn.Module):
    """A first layer as the models write it."""

    def __init__(self, encoder, width=6):
        super().__init__()
        self.text_encoder = encoder
        self.out = nn.Linear(width, width, bias=False)
        nn.init.eye_(self.out.weight)

    def forward(self, inputs):
        ids, mask = inputs
        text = kept_text.encode(self.text_encoder, ids, mask, self.text_encoder)
        text.requires_grad_(True)
        return self.out(text)


def captions(*rows):
    ids, mask = torch.zeros(len(rows), TOKENS, dtype=torch.long), torch.zeros(len(rows), TOKENS, dtype=torch.long)
    for i, row in enumerate(rows):
        ids[i, :len(row)] = torch.tensor([ord(c) % 50 for c in row], dtype=torch.long)
        mask[i, :len(row)] = 1
    return ids, mask


def expected(batch):
    return Encoder()(*batch)


@pytest.fixture
def layer():
    return First(Encoder())


def kept_by(layer):
    return layer.text_encoder.__dict__['_kept_text']


def sample(layer, *rows):
    with torch.no_grad():
        out = layer(captions(*rows))
    assert torch.allclose(out, expected(captions(*rows)), atol=1e-6)


def train(layer, *rows):
    out = layer(captions(*rows))
    assert torch.allclose(out.detach(), expected(captions(*rows)), atol=1e-6)
    out.sum().backward()


def teach(layer, *rows):
    with kept_text.for_student():
        sample(layer, *rows)


def test_the_steps_and_branches_of_a_rollout_and_its_training_encode_once(layer):
    for _ in range(4):
        sample(layer, 'a cat', 'a dog')
        sample(layer, '', '')
    train(layer, 'a cat', 'a dog')
    # '' once, though the batch has it twice.
    assert layer.text_encoder.ran == [2, 1]
    # A batch that is only partly known: the new captions alone, each at its place.
    sample(layer, 'a dog', 'a bird', 'a cat', 'a bird')
    assert layer.text_encoder.ran == [2, 1, 1]


def test_a_new_rollout_drops_what_the_last_one_did_not_use(layer):
    for step in range(4):
        sample(layer, f'caption {step}')
        sample(layer, '')
        train(layer, f'caption {step}')
        assert len(kept_by(layer).free) <= 3
    assert layer.text_encoder.ran == [1, 1] + [1] * 3, 'the empty caption is used by every rollout and encoded once'
    sample(layer, 'caption 0')
    assert layer.text_encoder.ran[-1] == 1 and len(layer.text_encoder.ran) == 6


def test_ordinary_training_keeps_nothing_and_drops_what_a_preview_left(layer):
    for _ in range(3):
        train(layer, 'a cat', 'a cat')
    assert layer.text_encoder.ran == [2, 2, 2], 'nothing kept, nothing looked up: the batch as it is'
    sample(layer, 'a preview')
    sample(layer, 'a preview')
    assert kept_by(layer).nbytes() > 0
    train(layer, 'a dog')
    assert kept_by(layer).nbytes() == 0 and not kept_by(layer).any_free
    train(layer, 'a preview')
    assert layer.text_encoder.ran == [2, 2, 2, 1, 1, 1]


def test_a_batch_belongs_to_its_forward_and_a_kept_row_has_no_graph(layer):
    with torch.inference_mode():
        layer(captions('a cat', 'a dog'))
    for _ in range(2):
        train(layer, 'a cat', 'a dog')
        text = kept_text.encode(layer.text_encoder, *captions('a cat', 'a dog'), layer.text_encoder)
        text.zero_()
    assert layer.text_encoder.ran == [2]
    for row in kept_by(layer).free.values():
        assert not row.tensor.requires_grad and row.tensor.grad is None and row.tensor.grad_fn is None
        assert not row.tensor.is_inference() and row.tensor.device.type == 'cpu'
        # Its own memory, up to the caption's last token.
        assert row.tensor.shape[0] == 5 and row.tensor.untyped_storage().nbytes() == row.tensor.nbytes


@pytest.mark.parametrize('accumulation', [1, 4, 8])
def test_the_student_takes_what_the_teacher_encoded(layer, accumulation):
    """The loader runs the teacher on the whole step, and on the next step before this one has ended."""
    steps = [[(f'{step} {i}', 'the same') for i in range(accumulation)] for step in range(4)]
    for batch in steps[0]:
        teach(layer, *batch)
    for step in range(3):
        for i, batch in enumerate(steps[step]):
            if i == accumulation - 1:
                for ahead in steps[step + 1]:
                    teach(layer, *ahead)
            train(layer, *batch)
        assert sum(row.uses for row in kept_by(layer).counted.values()) == 2 * accumulation
    # The captions of the teacher's four steps and no forward of the student's.
    assert len(layer.text_encoder.ran) == 4 * accumulation
    for batch in steps[3]:
        train(layer, *batch)
    assert len(layer.text_encoder.ran) == 4 * accumulation and kept_by(layer).nbytes() == 0
    # Back to nothing to look up.
    train(layer, 'x', 'x')
    assert layer.text_encoder.ran[-1] == 2


def test_a_captions_last_use_drops_it(layer):
    teach(layer, 'twice', 'twice')
    teach(layer, 'twice', 'a cat')
    teach(layer, 'a dog')
    held = lambda: sorted(row.uses for row in kept_by(layer).counted.values())
    assert held() == [1, 1, 3]
    train(layer, 'twice', 'twice')
    assert held() == [1, 1, 1]
    train(layer, 'twice', 'a cat')
    assert held() == [1]
    # The student should train on what the teacher saw. If it does not, nothing stays either.
    train(layer, 'another')
    assert held() == [] and layer.text_encoder.ran == [1, 1, 1, 1]


def test_an_eval_between_the_teacher_and_the_student_changes_nothing(layer):
    teach(layer, 'a cat')
    sample(layer, 'a cat')
    sample(layer, 'an eval caption')
    assert layer.text_encoder.ran == [1, 1, 1]
    train(layer, 'a cat')
    assert layer.text_encoder.ran == [1, 1, 1] and kept_by(layer).nbytes() == 0


def test_the_rows_of_another_precision_are_not_taken(layer, monkeypatch):
    layer.text_encoder.__dict__['_fp8_text_encoder'] = True
    ran = layer.text_encoder.ran
    with fp8_training.disabled():
        # A bf16 teacher in front of a student whose encoder runs in fp8.
        teach(layer, 'a cat')
        teach(layer, 'a dog')
    assert kept_by(layer).nbytes() == 0
    train(layer, 'a cat')
    train(layer, 'a dog')
    assert ran == [1] * 4 and kept_by(layer).nbytes() == 0
    with fp8_training.disabled():
        sample(layer, 'a cat')
    sample(layer, 'a cat')
    sample(layer, 'a cat')
    assert ran == [1] * 6
    # [fp8_training] teacher = true: both in fp8.
    monkeypatch.setattr(fp8_training, '_teacher_fp8', True)
    with fp8_training.teacher_run():
        teach(layer, 'a bird')
    train(layer, 'a bird')
    assert ran == [1] * 7


def test_the_memory_is_bounded_and_a_row_that_did_not_fit_is_encoded_again(layer, monkeypatch):
    row = expected(captions('caption 0'))[0, :9].nbytes
    monkeypatch.setattr(kept_text, 'KEPT_BYTES', 2 * row)
    for _ in range(3):
        for i in range(4):
            sample(layer, f'caption {i}')
            assert kept_by(layer).nbytes() <= 2 * row
    assert layer.text_encoder.ran == [1] * (4 + 2 + 2)
    train(layer, 'another')
    for i in range(4):
        teach(layer, f'caption {i}')
    for i in range(4):
        train(layer, f'caption {i}')
    assert layer.text_encoder.ran == [1] * (8 + 1 + 4 + 2) and kept_by(layer).nbytes() == 0


def test_the_mask_is_part_of_the_caption(layer):
    ids, mask = captions('a cat')
    shorter = mask.clone()
    shorter[0, 3:] = 0
    with torch.no_grad():
        first, second = layer((ids, mask)), layer((ids, shorter))
    assert layer.text_encoder.ran == [1, 1] and not torch.allclose(first, second)


def test_teachers_forwards_are_marked(layer):
    """utils/model_teacher.py: the loader's teacher and the one with its own pipeline."""
    from utils.model_teacher import ModelTeacher, TeacherPipeline
    batch = captions('a cat', 'a dog')
    teacher = ModelTeacher.__new__(ModelTeacher)
    teacher.layers, teacher.device, teacher.select = [First(layer.text_encoder)], None, lambda x: [x]
    teacher.run(batch)
    train(layer, 'a cat', 'a dog')
    assert layer.text_encoder.ran == [2] and kept_by(layer).nbytes() == 0

    class Engine:
        total_loss = total_additional_losses = None
        is_last_stage = staticmethod(lambda: False)
        reset_activation_shape = staticmethod(lambda: None)

        def eval_batch(self, items, **unused):
            with torch.no_grad():
                for features, _ in items:
                    teacher.layers[0](features)

    pipe = TeacherPipeline.__new__(TeacherPipeline)
    pipe.engine, pipe.hooks = Engine(), types.SimpleNamespace(inputs=lambda features, label: features)
    pipe.teacher, pipe.fits = types.SimpleNamespace(finished=lambda: False), True
    pipe.attach([(captions('a bird', 'a fish'), None)])
    train(layer, 'a bird', 'a fish')
    assert layer.text_encoder.ran == [2, 2] and kept_by(layer).nbytes() == 0
    assert not kept_text._for_student


SMALL = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, vocab_size=100,
             num_key_value_heads=2, head_dim=8)


def count(encoder):
    encoder.ran = []
    encoder.register_forward_pre_hook(
        lambda module, args, kwargs: module.ran.append(len(args[0] if args else kwargs['input_ids'])), with_kwargs=True)
    return encoder


def wan_layer():
    from models.wan.model import WanModel
    from models.wan.t5 import T5Encoder
    from models.wan.wan import InitialLayer
    encoder = count(T5Encoder(100, 32, 32, 64, 4, 2, 32, shared_pos=False, dropout=0.5))
    model = WanModel(model_type='t2v', text_len=TOKENS, in_dim=4, dim=24, ffn_dim=32, freq_dim=16, text_dim=32, out_dim=4,
                     num_heads=2, num_layers=1)
    layer = InitialLayer(model, encoder)
    return layer, encoder, lambda ids, mask: layer((torch.zeros(len(ids), 4, 1, 4, 4), torch.zeros(0), torch.ones(len(ids)),
                                                    ids, mask, torch.zeros(0)))[-1]


def hidream_layer():
    from models.hidream import LlamaLayer
    encoder = count(transformers.LlamaModel(transformers.LlamaConfig(**SMALL)))
    layer = LlamaLayer(encoder)
    return layer, encoder, lambda ids, mask: layer((torch.zeros(1), torch.zeros(1), torch.zeros(1), torch.zeros(1),
                                                    torch.zeros(1), ids, mask))[-1]


def predict2_layer():
    from models.cosmos_predict2 import InitialLayer
    encoder = count(transformers.T5EncoderModel(transformers.T5Config(
        d_model=32, d_kv=8, d_ff=64, num_layers=2, num_heads=4, vocab_size=100, dropout_rate=0.5)))
    layer = InitialLayer.__new__(InitialLayer)
    nn.Module.__init__(layer)
    layer.text_encoder, layer.use_context_refiner, layer.llm_hidden_layer = encoder, False, None
    layer.model = [types.SimpleNamespace(prepare_embedded_sequence=lambda x, fps, padding_mask: (x, torch.zeros(1), None))]
    layer.t_embedder, layer.t_embedding_norm = (lambda t: (t, t)), nn.Identity()
    return layer, encoder, lambda ids, mask: layer((torch.zeros(len(ids), 1, 1, 2, 2), torch.zeros(len(ids)), ids, mask,
                                                    ids, mask))[2]


def iris_layer():
    from models import iris
    from transformers.models.qwen3_vl import configuration_qwen3_vl, modeling_qwen3_vl
    decoder = count(modeling_qwen3_vl.Qwen3VLTextModel(configuration_qwen3_vl.Qwen3VLTextConfig(
        **SMALL, rope_parameters=dict(rope_type='default', rope_theta=1e6, mrope_section=[2, 1, 1]))))
    tokenizer = types.SimpleNamespace(pad_token_id=0, eos_token_id=0, encode=lambda text, add_special_tokens=False: [3, 5])
    encoder = iris.IrisTextEncoder(decoder, tokenizer, (1, 2), TOKENS - 2)
    layer = iris.TextEncoderLayer(encoder)
    return layer, decoder, lambda ids, mask: layer((torch.zeros(1), torch.zeros(1), ids, mask))[2]


@pytest.mark.parametrize('build', [wan_layer, hidream_layer, predict2_layer, iris_layer])
def test_the_models_layers_keep_their_captions(build, monkeypatch):
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    if 'pynvml' not in sys.modules:
        monkeypatch.setitem(sys.modules, 'pynvml', MagicMock())
    import models.wan.wan  # noqa: F401 (looks for flash-attn once, and runs without)
    monkeypatch.syspath_prepend(str(Path(__file__).parent / 'fake_flash_attn'))
    loaded = set(sys.modules)
    torch.manual_seed(0)
    layer, encoder, forward = build()
    # The stand-in, and the model that took it, are not for the tests after this one.
    for name in set(sys.modules) - loaded:
        if name.startswith('flash_attn') or name == 'models.hidream':
            del sys.modules[name]
    batch = captions('a cat in rain', 'a dog')
    batches = [batch, captions('', ''), tuple(t.flip(0) for t in batch)]
    ids, mask = batches[1]
    ids[:, 0] = mask[:, 0] = 1
    batch[0][:, 0] = batches[2][0][:, 0] = 7

    # DeepSpeed puts the whole module in train mode: no dropout in a frozen encoder.
    layer.train()
    with monkeypatch.context() as patch:
        def plain(encoder, ids, mask, run, zero_padded=True):
            with torch.no_grad():
                return run(ids, mask)
        patch.setattr(kept_text, 'encode', plain)
        reference = [forward(*b).detach().clone() for b in batches]
    assert not torch.allclose(reference[0], reference[2], atol=1e-3)
    encoder.ran.clear()
    for _ in range(3):
        with torch.no_grad():
            for b, r in zip(batches, reference):
                assert torch.allclose(forward(*b), r, atol=1e-5)
    trained = forward(*batches[0])
    assert torch.allclose(trained.detach(), reference[0], atol=1e-5) and trained.requires_grad
    assert encoder.ran == [2, 1]


def test_a_compiled_layer_stops_compiling(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    layer, encoder, forward = wan_layer()
    # The counter is a list that grows, which torch.compile takes for another program at every call.
    encoder._forward_pre_hooks.clear()
    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph

    def steps(numbers):
        """Rollouts of two steps with two branches, each followed by a training forward."""
        out = []
        for i in numbers:
            batch, null = captions(f'a caption {i}', 'a dog'), captions('x', 'x')
            with torch.no_grad():
                out += [forward(*batch), forward(*null), forward(*batch), forward(*null)]
            out.append(forward(*batch).detach())
        return out

    reference = steps(range(6))
    encoder.__dict__.pop('_kept_text')
    layer.compile(backend=backend, dynamic=True)
    first = steps(range(3))
    before = len(graphs)
    assert before
    assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(first + steps(range(3, 6)), reference, strict=True))
    assert len(graphs) == before


def zero3_worker(rank, init_file, together, out):
    import deepspeed
    os.environ['LOCAL_RANK'] = str(rank)
    deepspeed.init_distributed('gloo', auto_mpi_discovery=False, init_method=f'file://{init_file}', rank=rank,
                               world_size=2, verbose=False, timeout=datetime.timedelta(seconds=15))
    from utils.patches import apply_patches
    from utils.pipeline import ManualPipelineModule
    from utils.zero_engine import DEFAULTS, create_engine
    apply_patches()
    torch.set_num_threads(1)
    if not together:
        kept_text.is_partitioned = lambda p: False
    first = First(Encoder())
    pipe = ManualPipelineModule(layers=[first, nn.Linear(6, 6)], num_stages=1, partition_method='uniform',
                                loss_fn=lambda out, target: ((out - target) ** 2).mean(), dynamic_shape=True)
    for name, p in pipe.named_parameters():
        p.original_name = name
    config = {'train_micro_batch_size_per_gpu': 1, 'gradient_accumulation_steps': 1, 'gradient_clipping': 0.0,
              'steps_per_print': 10**9, 'zero_allow_untested_optimizer': True, 'zero_optimization': {'stage': 3}}
    engine = create_engine(None, pipe, config, lambda p: torch.optim.SGD(p, lr=0.0),
                           [p for p in pipe.parameters() if p.requires_grad],
                           {**DEFAULTS, 'stage': 3, 'param_persistence_threshold': 0})
    assert hasattr(first.text_encoder.embed, 'ds_id') and not first.text_encoder.embed.numel()
    for step in range(3):
        # Rank 0 repeats a caption where rank 1 has a new one.
        rollout = ['the same' if rank == 0 else f'new {step} {i}' for i in range(2)]
        for caption in rollout:
            sample(first, caption)
        # The last step trains on a caption that is not of the rollout, on rank 1 only.
        trained = rollout[1] if step < 2 or rank == 0 else 'another'
        engine.train_batch(iter([(captions(trained), torch.zeros(1, TOKENS, 6))]))
    out.put((rank, first.text_encoder.ran))


@pytest.mark.parametrize('together', [True, False])
def test_zero3_ranks_run_the_encoder_together(tmp_path, together):
    """Every rank takes part in gathering a partitioned encoder: each on its own, the ranks wait for one another."""
    context = mp.get_context('spawn')
    out = context.Queue()
    workers = [context.Process(target=zero3_worker, args=(rank, str(tmp_path / 'init'), together, out)) for rank in range(2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(100)
    codes = [worker.exitcode for worker in workers]
    for worker in workers:
        worker.kill()
    if together:
        assert codes == [0, 0]
        # Two new captions of rank 1 in each rollout, and its last training batch.
        assert dict(out.get(timeout=5) for _ in workers) == {0: [1] * 7, 1: [1] * 7}
    else:
        assert codes != [0, 0], 'the ranks gather the weights at different times: a time-out, or gloo stops the process'


def two_stage_worker(rank, init_file, kept, out):
    import deepspeed
    os.environ['LOCAL_RANK'] = str(rank)
    deepspeed.init_distributed('gloo', auto_mpi_discovery=False, init_method=f'file://{init_file}',
                               rank=rank, world_size=2, verbose=False)
    from utils.patches import apply_patches
    apply_patches()
    from utils import model_teacher
    from utils.pipeline import ManualPipelineModule
    if not kept:
        kept_text.encode = lambda encoder, ids, mask, run: run(ids, mask)

    encoder = Encoder()

    def engine_of(seed, trained, loss_fn=None):
        torch.manual_seed(seed)
        layers = [First(encoder), nn.Linear(6, 6)]
        params = [p for layer in layers for p in layer.parameters() if p.requires_grad]
        for p in params:
            p.requires_grad_(trained)
        module = ManualPipelineModule(layers=layers, num_stages=2, partition_method='uniform', loss_fn=loss_fn,
                                      dynamic_shape=True)
        params = [p for p in module.parameters() if p.requires_grad]
        config = {'train_micro_batch_size_per_gpu': 2, 'gradient_accumulation_steps': 2, 'steps_per_print': 10**9}
        engine, *_ = deepspeed.initialize(
            model=module, config=config,
            **(dict(model_parameters=params, optimizer=torch.optim.SGD(params, lr=0.1)) if trained else {}))
        engine._support_torch_style_backward = True
        return engine

    teacher = model_teacher.ModelTeacher(model_teacher.ModelTeacherConfig(0.5, 'none', 10, None),
                                         select=lambda output: (output,), device=torch.device('cpu'))
    teacher.set_step(1)
    student = engine_of(0, True, model_teacher.wrap_loss_fn(
        lambda output, label: nn.functional.mse_loss(output, label[0]), teacher))
    pipeline = model_teacher.TeacherPipeline(teacher, engine_of(1, False))
    losses = []
    for step in range(3):
        items = [(captions(f'caption {step}', name), (torch.ones(2, TOKENS, 6), torch.ones(1)))
                 for name in ('a cat', 'a dog')]
        losses.append(student.train_batch(iter(pipeline.attach(items))).item())
    store = encoder.__dict__.get('_kept_text')
    torch.save((losses, encoder.ran, store.nbytes() if store else 0), f'{out}/{rank}.pt')


def test_a_two_stage_teacher_and_student_encode_once(tmp_path):
    results = {}
    for kept in (True, False):
        out = tmp_path / str(kept)
        out.mkdir()
        mp.spawn(two_stage_worker, args=(str(out / 'init'), kept, str(out)), nprocs=2)
        results[kept] = [torch.load(out / f'{rank}.pt') for rank in range(2)]
    # Of a step's two micro batches the second shares a caption with the first. The last stage has no encoder to run.
    assert [ran for _, ran, _ in results[True]] == [[2, 1] * 3, []]
    assert [ran for _, ran, _ in results[False]] == [[2] * 12, []]
    assert [held for _, _, held in results[True]] == [0, 0]
    assert results[True][0][0] == pytest.approx(results[False][0][0], abs=1e-6)
    assert len(set(results[True][0][0])) == 3, 'the student trains'


def test_rows_go_to_memory_that_is_used_again_where_it_can_be_pinned(monkeypatch):
    class OnGPU(torch.Tensor):
        device = types.SimpleNamespace(type='cuda')
    row, empty, asked, full = torch.randn(3, 2).as_subclass(OnGPU), torch.empty, [], [False]

    def memory(*args, pin_memory=False, **kwargs):
        asked.append(pin_memory)
        if pin_memory and full[0]:
            raise RuntimeError('cannot pin')
        return empty(*args, **kwargs)
    monkeypatch.setattr(torch, 'empty', memory)
    assert torch.equal(kept_text._to_host(row), row) and asked == [True]
    full[0] = True
    assert torch.equal(kept_text._to_host(row), row) and asked == [True, True, False]
    plain = torch.randn(3)
    kept = kept_text._to_host(plain)
    assert torch.equal(kept, plain) and kept.data_ptr() != plain.data_ptr() and len(asked) == 3
