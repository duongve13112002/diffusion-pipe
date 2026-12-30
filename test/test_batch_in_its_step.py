"""PipelineDataLoader prepares a batch in the step that trains on it, on the GPU (fake_gpu.py) or the CPU: the batches, their
order and the epochs are those of a loader that prepares one step ahead; and what lies on the GPU when, and for how long."""
import gc
import multiprocessing
import sys
import time
import types
import weakref
from pathlib import Path

import pytest
import torch

from test.fake_gpu import DEVICE, FakeGPU, OnGPU, held
from utils import batch_device
from utils import dataset as dataset_util
from utils import row_loader
from utils.dataset import PipelineDataLoader
from utils.text_encoding import CONTROL_FILE_KEY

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
        for batch, _, _ in self.dataloader:
            self._pulled_kind = self.dataset.batch_kind(self.num_batches_pulled) if self.dataset.has_both_kinds() else None
            micro_batches = self._prepare(batch)
            self.num_batches_pulled += 1
            yield from micro_batches

    def state_dict(self):
        return {**super().state_dict(), 'num_batches_pulled': self.num_batches_pulled}


def seen(loader, count):
    out = []
    for i in range(count):
        (x, first), (target, _) = next(loader)
        # A checkpoint is saved between two batches.
        saved = loader.state_dict() if (i + 1) % loader.gradient_accumulation_steps == 0 else None
        out.append((loader.epoch, loader.kind, saved, x, first, target))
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


class Counted(Batches):
    """Its reads, counted where they happen."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reads = []

    def __getitem__(self, i):
        self.reads.append(i)
        return super().__getitem__(i)


def test_no_step_waits_for_the_batch_of_the_next_one():
    data = Counted(count=3)
    loader = PipelineDataLoader(data, ONE_GPU, 2, Model(), num_dataloader_workers=0)
    for step in range(1, 8):
        next(loader), next(loader)
        assert len(data.reads) == step
    assert data.reads == [0, 1, 2, 0, 1, 2, 0] and loader.epoch == 3


class Shared(Batches):
    """Its workers write down which batch of which epoch they read."""

    def __init__(self, folder, static):
        super().__init__(count=2)
        self.folder, self.static = folder, static

    def is_batch_fill_static(self):
        return self.static

    def __getitem__(self, i):
        (self.folder / f'{self.epoch}-{i}').touch()
        return super().__getitem__(i)


@pytest.mark.parametrize('static', [True, False])
def test_the_workers_begin_with_an_epoch_during_the_step_before(tmp_path, static):
    loader = PipelineDataLoader(Shared(tmp_path, static), ONE_GPU, 1, Model(), num_dataloader_workers=1)
    next(loader)
    for path in tmp_path.iterdir():
        path.unlink()
    next(loader)
    assert loader.epoch == 2
    # Nobody has asked for a batch of the second epoch. (Workers that stay know the epoch they were started in.)
    began = time.monotonic()
    while not (tmp_path / f'{1 if static else 2}-0').exists():
        assert time.monotonic() - began < 60
        time.sleep(0.05)
    # And what they began with is what the epoch gives.
    whole = PipelineDataLoader(Batches(count=2), ONE_GPU, 1, Model(), num_dataloader_workers=1)
    whole.dataset.is_batch_fill_static = lambda: static
    whole.recreate_dataloader = loader.recreate_dataloader
    seen(whole, 2)
    assert_same(seen(loader, 4), seen(whole, 4))


@pytest.mark.parametrize('workers', [0, 1])
def test_what_is_encoded_on_the_fly_goes_when_the_batch_is_prepared(workers):
    encoded = []

    def encode(batch, evaluating=False):
        batch['rows'] = torch.zeros(4, 100)
        encoded.append(weakref.ref(batch['rows']))
        return batch
    loader = PipelineDataLoader(Batches(count=3), ONE_GPU, 1, Model(), num_dataloader_workers=workers, text_encoding=encode)
    for step in range(1, 6):
        micro_batch = next(loader)
        # The step trains on this one now.
        assert len(encoded) == step and encoded[-1]() is None
    del micro_batch


class Rows(Batches):
    """The dataset of a rollout: one row a batch."""

    def set_for_rl(self, table):
        pass

    def batch_size_bucket(self, i):
        return 1.0, 64, 64, 1

    def batch_kind(self, i):
        return 'no_reference'

    def __getitem__(self, i):
        return {'caption': ['a'], CONTROL_FILE_KEY: [None], row_loader.FILES_KEY: [[]], row_loader.NAME_KEY: [f'{i}.png']}


@pytest.mark.parametrize('table', ['rl', 'turbo'])
def test_a_nan_check_on_the_last_stage_of_a_rollout_knows_its_rows(table):
    from utils.nan_check import NanCheck
    from utils.rl.source import PromptLoader
    layers = torch.nn.Module()
    layers.forward_funcs = []
    for stage in (0, 1):
        model = types.SimpleNamespace(rl_row=lambda row: row, prepare_inputs=None)
        check = NanCheck(layers, model, stage)
        kind = PromptLoader if table == 'rl' else row_loader.RowLoader
        loader = kind(Rows(count=3), LaterStages.engine(stage), model, num_dataloader_workers=0, text_encoding=lambda batch, evaluating=False: batch)
        next(loader), next(loader)
        # The first one is told in prepare_inputs.
        assert check.batches == ([] if stage == 0 else [['caption lengths (chars) [1]', f"images ['{i}.png']"] for i in range(2)])
        assert check.names == (None if stage == 0 else ['1.png'])


@pytest.mark.parametrize('workers', [0, 1])
def test_the_rows_of_a_rollout_go_when_the_rollout_lets_go_of_them(workers):
    encoded = []

    def encode(batch, evaluating=False):
        batch['rows'] = torch.zeros(1, 100)
        if batch['caption'] != ['']:
            encoded.append(weakref.ref(batch['rows']))
        return batch
    model = types.SimpleNamespace(rl_row=lambda row: row)
    loader = row_loader.RowLoader(Rows(count=3), ONE_GPU, model, num_dataloader_workers=workers, text_encoding=encode)
    for step in range(1, 6):
        item = next(loader)
        assert len(encoded) == step and encoded[-1]() is not None
        del item
        assert encoded[-1]() is None


@pytest.mark.parametrize('how', ['epoch', 'resume_epoch_only'])
def test_the_workers_of_an_epoch_are_gone_when_those_of_the_next_start(how, monkeypatch):
    loader = PipelineDataLoader(Batches(count=2), ONE_GPU, 1, Model(), num_dataloader_workers=1)
    next(loader)
    alive, create = [], PipelineDataLoader._create_dataloader
    pids = {w.pid for w in loader.dataloader._iterator._workers}

    def counted(self, *args, **kwargs):
        self.dataloader = None
        alive.append(sum(p.pid in pids for p in multiprocessing.active_children()))
        create(self, *args, **kwargs)
    monkeypatch.setattr(PipelineDataLoader, '_create_dataloader', counted)
    next(loader) if how == 'epoch' else loader.resume_epoch_only(5)
    assert alive == [0]


class Spoils(Model):
    """A model that works on the tensors it is given."""

    def prepare_inputs(self, batch, timestep_quantile=None):
        features, label = super().prepare_inputs(batch, timestep_quantile)
        batch['latents'].zero_()
        batch.pop('mask')
        return features, label


@pytest.mark.parametrize('limit, reads', [(2 << 30, 3), (1, 3 + 2 * 2), (0, 9)])
def test_the_levels_of_an_evaluation_share_the_batches_they_read(monkeypatch, limit, reads):
    monkeypatch.setattr(dataset_util, 'EVAL_BATCH_BYTES', limit)

    def evaluate(loader, keeps):
        rows = []
        loader.keep_batches(keeps)
        for quantile in (0.1, 0.5, 0.9):
            loader.set_eval_quantile(quantile)
            rows += seen(loader, 3)
            assert loader.epoch == 2
            loader.reset()
        loader.keep_batches(False)
        return rows
    data = Counted(count=3)
    loader = PipelineDataLoader(data, ONE_GPU, 1, Spoils(), num_dataloader_workers=0)
    expected = evaluate(PipelineDataLoader(Batches(count=3), ONE_GPU, 1, Model(), num_dataloader_workers=0), False)
    for evaluation in (1, 2):
        assert_same(evaluate(loader, True), expected)
        assert len(data.reads) == evaluation * reads and loader.dataloader.dataset.kept is None


def test_the_batch_a_nan_check_calls_the_latest_is_the_one_that_trains():
    from utils.nan_check import NanCheck
    model, layers = Model(), torch.nn.Module()
    layers.forward_funcs = []
    check = NanCheck(layers, model, 0)
    loader = PipelineDataLoader(Batches(), ONE_GPU, 1, model, num_dataloader_workers=0)
    for size in (3, 4, 5):
        next(loader)
        assert check.batches[-1] == [f'latents (4, {size}) torch.float32']


def test_a_nan_check_on_the_last_stage_knows_the_batch_too(monkeypatch):
    from utils.nan_check import NanCheck
    stages, checks, loaders = LaterStages(monkeypatch), [], []
    for stage, data in enumerate((Batches, Unread)):
        model, layers = Model(), torch.nn.Module()
        layers.forward_funcs = []
        checks.append(NanCheck(layers, model, stage))
        loaders.append(PipelineDataLoader(data(), stages.engine(stage), 1, model, num_dataloader_workers=0))
    for size in (3, 4, 5):
        next(loaders[0]), next(loaders[1])
        assert checks[1].batches[-1] == [f'latents (4, {size}) torch.float32']
    assert checks[1].batches == checks[0].batches and checks[1].names == checks[0].names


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


class LaterStages:
    """What the first of two stages sends the last one, in one process."""

    def __init__(self, monkeypatch):
        self.sent = []
        monkeypatch.setattr(torch.distributed, 'get_backend', lambda *args: 'gloo')
        monkeypatch.setattr(torch.distributed, 'send_object_list', lambda values, rank, device=None: self.sent.append(*values))
        monkeypatch.setattr(torch.distributed, 'recv_object_list',
                            lambda values, rank, device=None: values.__setitem__(0, self.sent.pop(0)))
        monkeypatch.setattr(dataset_util.dist, 'send', lambda t, rank: self.sent.append(t))
        monkeypatch.setattr(dataset_util.dist, 'recv', lambda t, rank: t.copy_(self.sent.pop(0)))

    @staticmethod
    def engine(stage):
        grid = types.SimpleNamespace(stage_to_global=lambda stage: stage, pp_group=[0, 1])
        return types.SimpleNamespace(is_pipe_parallel=True, grid=grid, num_stages=2, is_first_stage=lambda: stage == 0,
                                     is_last_stage=lambda: stage == 1)


class Labels(Model):
    """A label of every kind of entry a model may have."""

    def prepare_inputs(self, batch, timestep_quantile=None):
        features, _ = super().prepare_inputs(batch, timestep_quantile)
        rows = torch.arange(24.0).view(4, 6)
        return features, ((rows + batch['number'])[:, :3], None, torch.arange(4), rows.to(torch.bfloat16), torch.empty(4, 0),
                          torch.tensor([True, False, True, True]) if batch['number'] % 2 else None)


class Unread(Batches):
    """The dataset of a stage that must not read it."""

    def __getitem__(self, i):
        raise AssertionError('the last stage read a batch')


@pytest.mark.parametrize('accumulation', [1, 2])
def test_the_last_stage_gets_the_label_as_the_first_one_has_it(monkeypatch, accumulation):
    stages = LaterStages(monkeypatch)
    first = PipelineDataLoader(Batches(kinds=True, count=3), stages.engine(0), accumulation, Labels(), num_dataloader_workers=0)
    last = PipelineDataLoader(Unread(kinds=True, count=3), stages.engine(1), accumulation, None, num_dataloader_workers=0)
    for step in range(7):
        for _ in range(accumulation):
            _, label = next(first)
            if stages.sent:
                assert all(t.is_contiguous() for t in stages.sent if torch.is_tensor(t))
            (unread,), received = next(last)
            assert unread.numel() == 1 and len(received) == len(label) == 6
            for mine, other in zip(received, label):
                assert mine.dtype == other.dtype and torch.equal(mine, other)
        assert not stages.sent
        assert (last.epoch, last.num_batches_pulled, last.kind) == (first.epoch, first.num_batches_pulled, first.kind)
    assert first.epoch == 3


@pytest.mark.parametrize('pulled', [0, 2, 3, 5])
def test_a_resumed_last_stage_is_where_the_first_one_is(monkeypatch, pulled):
    stages = LaterStages(monkeypatch)
    before = PipelineDataLoader(Batches(count=3), ONE_GPU, 1, Labels(), num_dataloader_workers=0)
    for _ in range(pulled):
        next(before)
    state = before.state_dict()
    loaders = [PipelineDataLoader(data(count=3), stages.engine(stage), 1, Labels(), num_dataloader_workers=0)
               for stage, data in enumerate((Batches, Unread))]
    for loader in loaders:
        loader.load_state_dict(state)
    first, last = loaders
    for _ in range(7):
        want, sent = next(before)[1], next(first)[1]
        got = next(last)[1]
        assert torch.equal(got[0], want[0]) and torch.equal(got[0], sent[0])
        assert last.epoch == first.epoch == before.epoch
    last.reset(), first.reset()
    assert torch.equal(next(first)[1][0], next(last)[1][0]) and last.epoch == 1


@pytest.mark.parametrize('fails', ['read', 'inputs', 'split', 'settle'])
def test_a_batch_the_first_stage_cannot_make_ends_the_last_one_with_the_reason(monkeypatch, fails):
    class Broken(Model):
        def prepare_inputs(self, batch, timestep_quantile=None):
            raise ValueError('no such size')

    class Unreadable(Batches):
        def __getitem__(self, i):
            raise ValueError('no such size')

    def fail(*args):
        raise ValueError('no such size')
    stages = LaterStages(monkeypatch)
    first = PipelineDataLoader(Unreadable() if fails == 'read' else Batches(), stages.engine(0), 1,
                               Broken() if fails == 'inputs' else Model(), num_dataloader_workers=0)
    if fails == 'split':
        monkeypatch.setattr(first, '_micro_batches', fail)
    if fails == 'settle':
        first.waiting = types.SimpleNamespace(place=lambda pictures: 'cpu', settle=fail)
    last = PipelineDataLoader(Unread(), stages.engine(1), 1, None, num_dataloader_workers=0)
    with pytest.raises(ValueError, match='no such size'):
        next(first)
    with pytest.raises(RuntimeError, match='first pipeline stage could not make this batch: ValueError: no such size'):
        next(last)


@pytest.mark.parametrize('stage', [1, 2])
def test_no_worker_starts_on_a_stage_that_reads_nothing(stage):
    loader = PipelineDataLoader(Unread(), LaterStages.engine(stage), 1, None, num_dataloader_workers=3)
    assert loader.dataloader is None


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
    """Encodes captions, as TextEncodingOnTheFly does."""

    def __init__(self, rank):
        self.rank = rank

    def __call__(self, batch, evaluating=False, relay=True):
        # The last stage gets the label these rows were made into, not the rows.
        assert self.rank == 0 and not relay
        return {**batch, 'rows': torch.randn(4, 1)}


class Drawn:
    """The first stage draws the noise, and half of the mask."""

    def prepare_inputs(self, batch, timestep_quantile=None):
        noise = torch.randn_like(batch['latents'])
        mask = torch.ones(4, 1) * (torch.rand(4, 1) < 0.5)
        return (batch['latents'] + noise,), (noise - batch['latents'], batch['rows'] * noise[:, :1], mask)


def _stage(rank, folder):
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
    loader = PipelineDataLoader((Batches if rank == 0 else Unread)(count=3), engine, 2, Drawn(), num_dataloader_workers=0,
                                text_encoding=Relayed(rank), teacher=teacher)
    steps = []
    for _ in range(5):
        steps.append([next(loader) for _ in range(2)])
        torch.distributed.barrier()
    torch.save((loader.epoch, steps), f'{folder}/{rank}')
    torch.distributed.destroy_process_group()


def test_two_pipeline_stages_train_on_one_batch(tmp_path, monkeypatch):
    # The processes import this file by its name: not the test.py of a submodule another test put in front.
    monkeypatch.syspath_prepend(str(Path(__file__).parent.parent))
    torch.multiprocessing.spawn(_stage, args=(str(tmp_path),), nprocs=2)
    (epoch, first), (last_epoch, last) = (torch.load(tmp_path / str(rank)) for rank in range(2))
    assert epoch == last_epoch == 2
    for (features, label), (unread, last_label) in zip(sum(first, []), sum(last, [])):
        *_, teacher, _ = label
        assert len(label) == len(last_label) == 5 and all(map(torch.equal, label, last_label))
        assert torch.equal(teacher, features[0] * 2)
        # The last stage reads no features: it is not given any.
        assert len(features[0]) == 2 and [t.numel() for t in unread] == [1]


def test_a_training_step_tells_the_teacher_its_step_before_it_asks_for_the_batch():
    """The body of train.py is run by no test: the batch is prepared when it is asked for, and the teacher runs then."""
    loop = (Path(__file__).parent.parent / 'train.py').read_text().split('    while not already_complete:\n', 1)[1]
    told = loop.index('teacher.set_step(step)')
    assert loop.count('teacher.set_step(step)') == 1
    asked = [loop.index(f'{name}(train_dataloader, model_engine)')
             for name in ('get_micro_batches_for_step', 'get_data_iterator_for_step')]
    assert told < min(asked) < loop.index('model_engine.train_batch(')
