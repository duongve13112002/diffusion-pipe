"""A [turbo] run in one process without DeepSpeed, for test_turbo_rollout.py and test_turbo_models.py."""

import types

import torch
from torch import nn

from utils.turbo import picture_loss
from utils.turbo.config import apply_turbo_config_defaults
from utils.turbo.losses import TurboLoss
from utils.turbo.run import TurboRun


class Loader:
    """What a run asks of a TurboLoader. make(n): the n-th micro batch of the dataset."""

    def __init__(self, make, first=0):
        self.make, self.given, self.calls = make, first, []

    def mark(self):
        self.calls.append('mark')
        self.marked = self.given

    def hold(self):
        self.calls.append('hold')

    def release(self):
        self.calls.append('release')

    def go_back(self):
        self.calls.append('go_back')
        self.given = self.marked

    def __next__(self):
        self.given += 1
        return self.make(self.given - 1)


class Engine:
    """The part of DeepSpeed's pipeline engine a run uses, for one stage on one GPU."""

    def __init__(self, network, loss_fn, accumulation, optimizer=None):
        self.module, self.loss_fn, self.accumulation, self.optimizer = network, loss_fn, accumulation, optimizer
        self.grid = types.SimpleNamespace(
            get_data_parallel_rank=lambda: 0, get_data_parallel_world_size=lambda: 1, get_data_parallel_group=lambda: None,
            get_pipe_parallel_rank=lambda: 0)
        self.num_stages, self.device = 1, torch.device('cpu')
        self._config = types.SimpleNamespace(steps_per_print=None)
        self.global_steps = self.global_samples = self.skipped_steps = self.micro_steps = 0
        self.lr_scheduler = self.timers = self.tput_timer = None
        self.losses = []

    def is_first_stage(self):
        return True

    is_last_stage = is_first_stage

    def zero_optimization_stage(self):
        return 0

    def reset_activation_shape(self):
        pass

    def train_batch(self, iterator):
        self.module.train()
        total = 0.0
        for _ in range(self.accumulation):
            features, label = next(iterator)
            with torch.enable_grad():
                loss = self.loss_fn(self.module(features), label) / self.accumulation
                loss.backward()
            total += float(loss.detach())
        self.optimizer.step()
        self.optimizer.zero_grad()
        self.global_steps += 1
        self.losses.append(total)
        return total


def configured(method, model=None, **table):
    config = {'model': dict(model or {}), 'turbo': {'method': method, 'steps': 2, **table}}
    if method == 'dmd':
        config['turbo'] = {'fake_updates': 1, 'fake_warmup': 1, **config['turbo']}
    config['gradient_accumulation_steps'] = 2
    config['nonfinite_patience'] = 10
    apply_turbo_config_defaults(config)
    return config


def made(tmp_path, pipe, network, make, method, *, rows=1, adapter=False, layers=None, lr=1e-3, teacher=None, replicas=1,
         run_layers=None,
         optimizer=torch.optim.SGD, resumed_from=None, config=None, **table):
    """A TurboRun that is ready for its first step. network: an nn.Module that takes the features. run_layers: how the layers
    pipe.to_layers() gives are run, in its place."""
    config = config or configured(method, **table)
    if adapter:
        config['adapter'] = {'type': 'lora'}
    run = TurboRun(config, pipe, replicas, rows, teacher)
    if run_layers is not None:
        layers = pipe.to_layers()
        network = Chain(layers, run_layers)
        for p in network.parameters():
            p.requires_grad_(p.is_floating_point())
        if run.head is not None:
            run.head.original.requires_grad_(False)
    if layers is not None:
        run.prepare_layers(layers)
    for key, p in network.named_parameters():
        if not hasattr(p, 'original_name'):
            p.original_name = key
    params = [p for p in network.parameters() if p.requires_grad]
    loss_fn = TurboLoss(None, pipe)
    engine = Engine(network, loss_fn, config['gradient_accumulation_steps'], optimizer(params, lr=lr))
    if run.needs_twin:
        run.twin_optimizer = optimizer(params, lr=lr)
    run.attach(engine, network, loss_fn)
    run.engine.accumulation_of_a_step = run.plan.accumulation
    run.start(Loader(make), tmp_path, resumed_from=resumed_from)
    run.net = network
    # What the micro batches are made from.
    run.given_items, hand_out = [], run._hand_out

    def recording(items, count):
        run.given_items = [item for item, in items]
        return hand_out(items, count)
    run._hand_out = recording
    return run


def step(run):
    """One optimizer step. Returns (its Items, the loss, the gradients, the scalars)."""
    batches = list(run.next_step())
    items = run.given_items
    assert len(batches) == len(items) == run.plan.accumulation
    run.net.train()
    total = 0.0
    for features, label in batches:
        with torch.enable_grad():
            loss = run.loss_fn(run.net(features), label) / len(batches)
            loss.backward()
        total += float(loss.detach())
    gradients = {p.original_name: p.grad.clone() for p in run.net.parameters() if p.grad is not None}
    run.engine.optimizer.step()
    run.engine.optimizer.zero_grad()
    return items, total, gradients, run.after_step()


class Chain(nn.Module):
    """Pipeline layers as one module."""

    def __init__(self, layers, run_layers):
        super().__init__()
        self.layers = layers
        self.modules_of = nn.ModuleList([layer for layer in layers if isinstance(layer, nn.Module)])
        self.run_layers = run_layers

    def forward(self, features):
        found = self.run_layers(self.layers, tuple(t.clone() for t in features))
        return found if torch.is_tensor(found) else found[0]


def without_networks(monkeypatch):
    """pfm compares the pictures by their mean square; no VGG, no DINOv2 and no VAE."""
    monkeypatch.setattr(picture_loss, 'PictureLoss', MeanSquare)
    monkeypatch.setattr('utils.turbo.run.PictureLoss', MeanSquare)
    for name in ('utils.rollout', 'utils.preview'):
        monkeypatch.setattr(f'{name}.empty_cuda_cache', lambda: None)
    for name in ('utils.turbo.run', 'utils.turbo.mixture'):
        monkeypatch.setattr(f'{name}.is_main_process', lambda: True)


class MeanSquare(picture_loss.PictureLoss):
    """The latents are the picture."""

    def __init__(self, table, model, device):
        self.table, self.model, self.device = table, model, device

    def _row(self, latents, clean, mask, sample, draws, note):
        way = latents - clean
        note('lpips', way.square().mean(), 1)
        return way.square().mean(), 2 * way / way.numel()
