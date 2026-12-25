"""PipelineDataLoader prepares a batch in the step that trains on it, on the GPU (fake_gpu.py) or the CPU: the batches, their
order and the epochs are those of a loader that prepares one step ahead; and what lies on the GPU when, and for how long."""
import gc
import sys
import types
import weakref
from pathlib import Path

import pytest
import torch

from test.fake_gpu import DEVICE, FakeGPU, OnGPU, held
from utils import batch_device
from utils import dataset as dataset_util
from utils.dataset import PipelineDataLoader

ONE_GPU = types.SimpleNamespace(is_pipe_parallel=False)


class Batches(torch.utils.data.Dataset):
    """Five batches of four, the third of another size; the last one follows the epoch (batch_fill_strategy = 'fill')."""

    def __init__(self, kinds=False, count=5):
        self.kinds, self.count, self.epoch = kinds, count, 1

    def __len__(self):
        return self.count

    def __getitem__(self, i):
        if i >= self.count:
            raise IndexError
        number = i if i < self.count - 1 else 100 * self.epoch
        return {'latents': torch.arange(4.0 * (3 + i % 3)).view(4, -1) + 10 * number, 'number': number, 'mask': None}

    def set_epoch(self, epoch):
        self.epoch = epoch

    def is_batch_fill_static(self):
        return False

    def has_both_kinds(self):
        return self.kinds

    def batch_kind(self, i):
        return 'edit' if i % 2 else 't2i'


class Model:
    """Its noise follows from the batch and the epoch, so that it does not depend on when a batch is prepared."""
    epoch = None

    def __init__(self):
        self.prepared = []

    def set_training_epoch(self, epoch):
        self.epoch = epoch

    def prepare_inputs(self, batch, timestep_quantile=None):
        latents = batch['latents']
        self.prepared.append((batch['number'], latents.device.type))
        noise = torch.randn(latents.shape, generator=torch.Generator().manual_seed(batch['number'])).to(latents.device)
        level = self.epoch if timestep_quantile is None else timestep_quantile
        return (latents + level * noise, latents[:, :1] + 0), (noise - latents, None)


class OneStepAhead(PipelineDataLoader):
    """How it was: __next__ keeps the next micro batch ready, so the last one of a batch prepares the whole next batch."""
    next_micro_batch = None

    def __next__(self):
        if self.next_micro_batch is None:
            self.next_micro_batch = next(self.data)
        ret, self.kind = self.next_micro_batch, self._pulled_kind
        try:
            self.next_micro_batch = next(self.data)
        except StopIteration:
            self.epoch += 1
            self._set_dataset_epoch()
            if self.recreate_dataloader:
                self._create_dataloader()
                self.recreate_dataloader = False
            self.data = self._pull_batches_from_dataloader()
            self.num_batches_pulled = 0
            self.next_micro_batch = None
        return ret

    def _pull_batches_from_dataloader(self):
        for batch in self.dataloader:
            self._pulled_kind = self.dataset.batch_kind(self.num_batches_pulled) if self.dataset.has_both_kinds() else None
            micro_batches = self._prepare(batch)
            self.num_batches_pulled += 1
            yield from micro_batches


def seen(loader, count):
    out = []
    for _ in range(count):
        (x, first), (target, _) = next(loader)
        out.append((loader.epoch, loader.kind, loader.num_batches_pulled, x, first, target))
    return out


def assert_same(got, expected):
    assert len(got) == len(expected)
    for a, b in zip(got, expected):
        assert a[:3] == b[:3] and all(torch.equal(held(x), held(y)) for x, y in zip(a[3:], b[3:]))


@pytest.mark.parametrize('accumulation, workers, kinds', [(1, 0, False), (2, 0, True), (4, 0, False), (2, 1, True)])
def test_the_batches_and_epochs_are_those_of_a_loader_that_prepares_ahead(accumulation, workers, kinds):
    new, old = (cls(Batches(kinds), ONE_GPU, accumulation, Model(), num_dataloader_workers=workers)
                for cls in (PipelineDataLoader, OneStepAhead))
    expected = seen(old, 12 * accumulation)
    assert_same(seen(new, 12 * accumulation), expected)
    assert expected[-1][0] == 3 and len({row[1] for row in expected}) == (2 if kinds else 1)
    # The rows in which the epoch or the size changes are there to be told apart.
    with pytest.raises(AssertionError):
        assert_same(expected[1:], expected[:-1])


@pytest.mark.parametrize('steps', [1, 3, 5, 7])
def test_a_resumed_run_goes_on_with_the_same_batches(steps):
    whole = seen(PipelineDataLoader(Batches(), ONE_GPU, 2, Model(), num_dataloader_workers=0), 2 * 12)
    stopped = PipelineDataLoader(Batches(), ONE_GPU, 2, Model(), num_dataloader_workers=0)
    seen(stopped, 2 * steps)
    resumed = PipelineDataLoader(Batches(), ONE_GPU, 2, Model(), num_dataloader_workers=0)
    seen(resumed, 1)  # what it has ready and read ahead is from before the checkpoint
    resumed.load_state_dict(stopped.state_dict())
    assert_same(seen(resumed, 2 * (12 - steps)), whole[2 * steps:])


def test_an_eval_pass_starts_over_at_each_quantile():
    loader = PipelineDataLoader(Batches(), ONE_GPU, 1, Model(), num_dataloader_workers=0)
    passes = {}
    for quantile in (0.1, 0.9, 0.1):
        loader.reset()
        loader.set_eval_quantile(quantile)
        rows = [next(loader) for _ in range(3)]
        passes.setdefault(quantile, []).append([features[0] for features, _ in rows])
    assert all(torch.equal(a, b) for a, b in zip(*passes[0.1]))
    assert not torch.equal(passes[0.1][0][0], passes[0.9][0][0])


@pytest.mark.parametrize('accumulation', [1, 2])
def test_a_batch_is_prepared_when_its_own_step_asks_for_it(accumulation):
    model = Model()
    loader = PipelineDataLoader(Batches(), ONE_GPU, accumulation, model, num_dataloader_workers=0)
    for step in range(1, 5):
        for _ in range(accumulation):
            next(loader)
            assert len(model.prepared) == step
    ahead = Model()
    loader = OneStepAhead(Batches(), ONE_GPU, accumulation, ahead, num_dataloader_workers=0)
    seen(loader, accumulation)
    assert len(ahead.prepared) == 2


def test_the_batch_a_nan_check_calls_the_latest_is_the_one_that_trains():
    from utils.nan_check import NanCheck
    model, layers = Model(), torch.nn.Module()
    layers.forward_funcs = []
    check = NanCheck(layers, model, 0)
    loader = PipelineDataLoader(Batches(), ONE_GPU, 1, model, num_dataloader_workers=0)
    for size in (3, 4, 5):
        next(loader)
        assert check.batches[-1] == [f'latents (4, {size}) torch.float32']


def on_gpu(monkeypatch, spare, accumulation, model=None, **kwargs):
    monkeypatch.setattr(batch_device, 'spare_memory', lambda device: spare)
    return PipelineDataLoader(Batches(count=9), ONE_GPU, accumulation, model or Model(), num_dataloader_workers=0,
                              device=DEVICE, **kwargs)


def test_without_accumulation_every_batch_is_prepared_on_the_gpu(monkeypatch):
    loader = on_gpu(monkeypatch, 0, 1)
    with FakeGPU() as gpu:
        got = seen(loader, 12)
    assert all(isinstance(t, OnGPU) for row in got for t in row[3:]) and gpu.copies_back == 0
    assert_same(got, seen(PipelineDataLoader(Batches(count=9), ONE_GPU, 1, Model(), num_dataloader_workers=0), 12))


@pytest.mark.parametrize('pin', [False, True])
def test_the_dataloader_pins_when_told_to(pin):
    loader = PipelineDataLoader(Batches(), ONE_GPU, 1, Model(), num_dataloader_workers=0, pin_memory=pin)
    assert loader.dataloader.pin_memory is pin


# Of the three sizes the inputs of a batch (features and target) are 4 * 4 * (3 + 1 + 3), (4 + 1 + 4) and (5 + 1 + 5) bytes.
@pytest.mark.parametrize('spare, fits', [(10 ** 9, {0, 1, 2}), (144, {0, 1}), (143, {0}), (111, set())])
def test_with_accumulation_a_size_goes_to_the_gpu_once_its_bytes_are_known_to_fit(monkeypatch, spare, fits):
    model = Model()
    with FakeGPU():
        got = seen(on_gpu(monkeypatch, spare, 2, model), 16)
    places = [device for _, device in model.prepared]
    assert places[:3] == ['cpu'] * 3
    assert places[3:] == ['meta' if i % 3 in fits else 'cpu' for i in range(3, len(places))]
    assert_same(got, seen(PipelineDataLoader(Batches(count=9), ONE_GPU, 2, Model(), num_dataloader_workers=0), 16))


class Card:
    """A GPU of 1000 bytes on which training a batch takes `step` bytes beside the inputs that wait."""

    def __init__(self, monkeypatch, rows, step, conversations=False):
        self.peak, self.step, self.places = 0, step, []
        monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda device: (0, 1000))
        monkeypatch.setattr(torch.cuda, 'memory_reserved', lambda device: 1000)
        monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda device: self.peak)

        class Data(torch.utils.data.Dataset):
            def __len__(self):
                return len(rows)

            def __getitem__(self, i):
                size, references, caption = rows[i]
                kind = {'conversation': ['hello']} if conversations else {}
                return {'latents': torch.ones(4, size), 'control_latents': [torch.ones(references)] * 4 if references else None,
                        'prompt_embeds': torch.ones(4, caption), 'mask': None, **kind}

        class Inputs:
            def prepare_inputs(self, batch, timestep_quantile=None):
                references = batch['control_latents'] or []
                return (batch['latents'], batch['prompt_embeds'], *([torch.stack(references)] if references else [])), \
                    (batch['latents'][:, :0], None)
        self.loader = PipelineDataLoader(Data(), ONE_GPU, 4, Inputs(), num_dataloader_workers=0, device=DEVICE)

    def train(self, steps):
        with FakeGPU():
            for _ in range(steps):
                batch = [next(self.loader) for _ in range(4)]
                on_gpu = isinstance(batch[0][0][0], OnGPU)
                self.places.append('G' if on_gpu else 'c')
                self.peak = max(self.peak, self.step + (batch_device.tensor_bytes(batch) * 3 // 4 if on_gpu else 0))
        assert self.peak <= 1000
        return ''.join(self.places)


@pytest.mark.parametrize('step, places', [(1000 - 64, 'cGGGGGGG'), (1000 - 63, 'cccccccc'), (500, 'cGGGGGGG')])
def test_inputs_that_fit_stay_on_the_gpu_though_they_raise_the_peak(monkeypatch, step, places):
    # 4 rows of 3 + 1 numbers: 64 bytes, of which 48 wait and leave less than 64 unused at the fullest moment.
    assert Card(monkeypatch, [(3, 0, 1)] * 9, step).train(8) == places


def test_other_sizes_go_to_the_gpu_too_once_the_first_waits_there(monkeypatch):
    assert Card(monkeypatch, [(3, 0, 1), (4, 0, 1)] * 5, 1000 - 80).train(8) == 'ccGGGGGG'


def test_a_batch_with_references_is_another_size(monkeypatch):
    # Beside its references a batch is 64 bytes, with them 384: room for 100, then for 400.
    rows = [(3, 0, 1), (3, 20, 1)] * 5
    assert Card(monkeypatch, rows, 900).train(8) == 'ccGcGcGc'
    assert Card(monkeypatch, rows, 600).train(8) == 'ccGGGGGG'


def test_a_long_caption_sends_its_own_batch_to_the_cpu_and_no_other(monkeypatch):
    rows = [(3, 0, 1), (3, 0, 1), (3, 0, 40), (3, 0, 1), (3, 0, 1), (3, 0, 1)]
    # After the long one the next is prepared on the CPU, as nothing says it is short.
    assert Card(monkeypatch, rows, 900).train(6) == 'cGccGG'


def test_conversations_wait_on_the_gpu_up_to_the_largest_that_trained(monkeypatch):
    rows = [(3, 0, 5), (3, 0, 5), (3, 0, 4), (3, 0, 6), (3, 0, 6), (3, 0, 5)]
    assert Card(monkeypatch, rows, 500, conversations=True).train(6) == 'cGGcGG'


def test_the_encoders_are_told_where_the_batch_goes(monkeypatch):
    calls = []

    def text(batch, evaluating=False, device=None):
        calls.append(('text', evaluating, device))
        return batch

    def vae(batch, device=None):
        calls.append(('vae', device))
        return batch
    loader = on_gpu(monkeypatch, 10 ** 9, 2, text_encoding=text, vae_encoding=vae)
    with FakeGPU():
        seen(loader, 8)
    # The first size comes back with the fourth batch.
    assert calls == [('text', False, None), ('vae', None)] * 3 + [('text', False, DEVICE), ('vae', DEVICE)]


def test_an_evaluation_draws_the_cpus_numbers_on_the_gpu():
    class Noisy(Model):
        def prepare_inputs(self, batch, timestep_quantile=None):
            noise = torch.randn_like(batch['latents'])
            return (noise, noise), (noise, None)

    def run(quantile, device):
        loader = PipelineDataLoader(Batches(), ONE_GPU, 1, Noisy(), num_dataloader_workers=0, device=device)
        loader.set_eval_quantile(quantile)
        loader.reset()
        torch.manual_seed(4)
        with FakeGPU():
            return seen(loader, 4)
    assert_same(run(0.5, DEVICE), run(0.5, None))
    with pytest.raises(AssertionError):
        assert_same(run(None, DEVICE), run(None, None))


def test_a_target_with_gaps_is_sent_whole(monkeypatch):
    sent = []
    monkeypatch.setattr(dataset_util.dist, 'send', lambda t, rank: sent.append(t))
    grid = types.SimpleNamespace(stage_to_global=lambda stage: stage, pp_group=[0, 1])
    engine = types.SimpleNamespace(is_pipe_parallel=True, grid=grid, num_stages=2, is_first_stage=lambda: True,
                                   is_last_stage=lambda: False)
    loader = PipelineDataLoader(Batches(), engine, 1, Model(), num_dataloader_workers=0)
    target = torch.arange(24.0).view(4, 6)[:, :3]
    assert not target.is_contiguous()
    loader._broadcast_target(target)
    assert sent[0].is_contiguous() and torch.equal(sent[0], target)


@pytest.mark.parametrize('masked', [False, True])
def test_a_drawn_mask_is_sent_where_there_is_one(monkeypatch, masked):
    class Drawing(Model):
        draws_the_mask = True

        def prepare_inputs(self, batch, timestep_quantile=None):
            features, (target, _) = super().prepare_inputs(batch, timestep_quantile)
            return features, (target, torch.ones(4) if masked else None)
    loader = PipelineDataLoader(Batches(), ONE_GPU, 1, Drawing(), num_dataloader_workers=0)
    sent = []
    monkeypatch.setattr(loader, '_broadcast_target', lambda target: sent.append(target.shape) or target)
    _, (_, mask) = next(loader)
    assert sent == [(4, 3), (4,)][:1 + masked] and mask.numel() == 4 * masked


def alive(refs):
    gc.collect()
    return sum(ref() is not None for ref in refs)


def steps_of_four():
    micro_batches = [((torch.randn(4),), (torch.randn(4), None)) for _ in range(4)]
    return micro_batches, [weakref.ref(features[0]) for features, _ in micro_batches]


def left_after_each(iterator, refs):
    out = []
    for _ in range(4):
        micro_batch = next(iterator)
        del micro_batch
        out.append(alive(refs))
    return out


@pytest.fixture
def train(monkeypatch):
    # It reads the command line when it is imported.
    monkeypatch.setattr(sys, 'argv', ['train.py'])
    import train
    return train


def test_what_a_micro_batch_has_for_itself_is_gone_once_the_engine_took_it(train):
    items, refs = steps_of_four()
    engine = types.SimpleNamespace(micro_batches=4, is_first_stage=lambda: True, is_last_stage=lambda: True)
    loader = batch_device.drain(items)
    iterator = train.get_data_iterator_for_step(loader, engine)
    assert left_after_each(iterator, refs) == [3, 2, 1, 0]
    # train.py has a name for the list a [teacher] was attached to.
    items, refs = steps_of_four()
    assert left_after_each(train.hand_over(items), refs) == [3, 2, 1, 0]
    items, refs = steps_of_four()
    assert left_after_each(iter(items), refs) == [4, 4, 4, 4]
    assert train.hand_over(None) is None


def test_the_teachers_pipeline_lets_go_of_them_too(train):
    from utils.model_teacher import TeacherPipeline
    refs = []

    def fetched():
        items, more = steps_of_four()
        refs.extend(more)
        return items
    teacher = types.SimpleNamespace(finished=lambda: True)
    pipeline = TeacherPipeline(teacher, types.SimpleNamespace(is_last_stage=lambda: True))
    pipeline.released = True
    iterator = train.hand_over(pipeline.attach(fetched()))
    assert left_after_each(iterator, refs) == [3, 2, 1, 0]


class Relayed:
    """The captions' rows go from the first stage to the last, as TextEncodingOnTheFly sends them."""

    def __init__(self, rank):
        self.rank = rank

    def __call__(self, batch, evaluating=False):
        rows = [torch.randn(4, 1) if self.rank == 0 else None]
        (torch.distributed.send_object_list if self.rank == 0 else torch.distributed.recv_object_list)(rows, 1 - self.rank)
        return {**batch, 'rows': rows[0]}


class Drawn:
    """Each stage draws noise of its own, and half of the mask."""
    draws_the_mask = True

    def __init__(self, broadcasts=True):
        self.draws_the_mask = broadcasts

    def prepare_inputs(self, batch, timestep_quantile=None):
        noise = torch.randn_like(batch['latents'])
        mask = torch.ones(4, 1) * (torch.rand(4, 1) < 0.5)
        return (batch['latents'] + noise,), (noise - batch['latents'], batch['rows'] * noise[:, :1], mask)


def _stage(rank, broadcasts, folder):
    import os
    os.environ.setdefault('DS_ACCELERATOR', 'cpu')
    os.environ['LOCAL_RANK'] = str(rank)
    import deepspeed
    deepspeed.init_distributed('gloo', auto_mpi_discovery=False, init_method=f'file://{folder}/init', rank=rank, world_size=2,
                               verbose=False)
    dataset_util._broadcast_device = lambda: 'cpu'
    torch.manual_seed(100 + rank)
    grid = types.SimpleNamespace(pp_group=[0, 1], stage_to_global=lambda stage: stage)
    engine = types.SimpleNamespace(is_pipe_parallel=True, num_stages=2, grid=grid, is_first_stage=lambda: rank == 0,
                                   is_last_stage=lambda: rank == 1, module=None)
    teacher = types.SimpleNamespace(finished=lambda: False, run=lambda features: [features[0] * 2, features[0][:, :1] * 3])
    # Three steps of two micro batches in an epoch, five steps in all.
    loader = PipelineDataLoader(Batches(count=3), engine, 2, Drawn(broadcasts), num_dataloader_workers=0,
                                text_encoding=Relayed(rank), teacher=teacher)
    steps = []
    for _ in range(5):
        steps.append([next(loader) for _ in range(2)])
        torch.distributed.barrier()
    torch.save((loader.epoch, steps), f'{folder}/{rank}')
    torch.distributed.destroy_process_group()


@pytest.mark.parametrize('broadcasts', [True, False])
def test_two_pipeline_stages_train_on_one_batch(broadcasts, tmp_path, monkeypatch):
    # The processes import this file by its name: not the test.py of a submodule another test put in front.
    monkeypatch.syspath_prepend(str(Path(__file__).parent.parent))
    torch.multiprocessing.spawn(_stage, args=(broadcasts, str(tmp_path)), nprocs=2)
    (epoch, first), (last_epoch, last) = (torch.load(tmp_path / str(rank)) for rank in range(2))
    assert epoch == last_epoch == 2
    masks_agree = []
    for (features, label), (unread, last_label) in zip(sum(first, []), sum(last, [])):
        target, second, mask, *teacher = label
        assert all(torch.equal(a, b) for a, b in zip((target, second, *teacher), (last_label[0], last_label[1], *last_label[3:])))
        assert torch.equal(teacher[0], features[0] * 2)
        # The last stage reads no features: it is not given any.
        assert len(features[0]) == 2 and [t.numel() for t in unread] == [1]
        masks_agree.append(torch.equal(mask, last_label[2]))
    # A stage's own draw would hide other rows from the loss than those of the sample.
    assert all(masks_agree) is broadcasts


def test_a_training_step_tells_the_teacher_its_step_before_it_asks_for_the_batch():
    """The body of train.py is run by no test: the batch is prepared when it is asked for, and the teacher runs then."""
    loop = (Path(__file__).parent.parent / 'train.py').read_text().split('    while not already_complete:\n', 1)[1]
    told = loop.index('teacher.set_step(step)')
    assert loop.count('teacher.set_step(step)') == 1
    asked = [loop.index(f'{name}(train_dataloader, model_engine)')
             for name in ('get_micro_batches_for_step', 'get_data_iterator_for_step')]
    assert told < min(asked) < loop.index('model_engine.train_batch(')
