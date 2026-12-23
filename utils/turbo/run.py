"""A [turbo] run (docs/turbo.md): what train.py calls.

Before every optimizer step it makes the step's training items from rows of the dataset: noise levels, states and what the
model should predict there, or what the loss needs to say so. The step itself is the engine's, with everything around it (EMA,
fp8, block swap, saves) as in any other run.

The items are made on the first pipeline stage of each data-parallel replica, which has the other stages run the forwards with
it (utils/rollout.py)."""

import collections
import contextlib
import dataclasses
import json
from pathlib import Path

import torch
import torch.distributed as torch_dist

from utils import fp8_training
from utils.common import all_ok, is_main_process, torch_save_atomic, warn_ignored, write_atomic
from utils.preview import _object_device, noise_share
from utils.rl.sampler import generator
from utils.rollout import Rollouts, WeightCopy
from utils.row_loader import RowLoader
from utils.turbo import mixture
from utils.turbo.config import FEW_IMAGES, METHOD_DEFAULTS, RECIPE_KEYS, cfg_scale, turbo_settings, uses_mixture
from utils.turbo.export import add_metadata
from utils.turbo.losses import linear_label, mse_label
from utils.turbo.picture_loss import PictureLoss, picture_label
from utils.turbo.rows import Rows
from utils.turbo.schedule import FIRST, LAST, Schedule, sample_for, shift_of

# A generator whose images spread this much more, or less, than at first is running away.
ALARM = 1.3
# Updates of each sampling step that the usual spread is measured over.
ALARM_AFTER = 8
# pfm: how much more than the dataset's latents the predicted ones may spread, on average over this many updates. A prediction
# from much noise is an average of pictures, which spreads less.
SPREAD_ALARM, SPREAD_UPDATES = 1.25, 20
LEAST_NORMALIZER = 1e-6
# Queries of the teacher for each step of piflow.
STATES, STATES_DISTILLED = 2, 4


class TurboLoader(RowLoader):
    table = 'turbo'


class MaskedTurboLoader(TurboLoader):
    """pfm compares pictures, and the part outside of a mask can be left out of that."""
    keeps_masks = True


@dataclasses.dataclass
class Plan:
    """rows: of a micro batch. gradient_accumulation: the user's. accumulation: micro batches of an optimizer step. pulled:
    batches a replica takes from the dataset for it."""
    rows: int
    gradient_accumulation: int
    accumulation: int
    pulled: int
    replicas: int

    @property
    def images_per_step(self):
        return self.rows * self.gradient_accumulation * self.replicas


@dataclasses.dataclass
class Item:
    """A micro batch of an optimizer step."""
    rows: Rows
    x: torch.Tensor
    quantile: float
    label: tuple
    conditioning: str = 'cond'
    guidance: float = None


class TurboRun(Rollouts):
    """Every public method is a collective."""

    def __init__(self, config, model, replicas, rows, teacher=None):
        """Once the model is loaded and before the engine is built. rows: of a micro batch. teacher: a ModelTeacher that holds
        frozen layers, or None where the teacher is the launch weights in the place of the trained ones."""
        self.table = table = config['turbo']
        self.config = config
        self.method = table['method']
        self.model = model
        self.is_adapter = 'adapter' in config
        self.disable_block_swap = config.get('disable_block_swap_for_eval', False)
        self.block_swap = bool(config.get('blocks_to_swap', 0))
        self.teacher, self.teacher_engine = teacher, None
        model.turbo_check(table)
        self.settings = {edits: turbo_settings(model, table, edits) for edits in (False, True)}
        # The output layer of policy = 'gmflow'.
        self.head = mixture.install(model, table, (config.get('adapter') or {}).get('init_from_existing')) \
            if uses_mixture(model, table) else None
        self.head_checked = False
        self.embedded_guidance = 'guidance' in self.settings[False]
        self.schedules = {}
        # Schedule.numbers() of the first one: what a saved model's recipe needs where the model has no shift.
        self.measured = None
        accumulation = config.get('gradient_accumulation_steps', 1)
        low, high = model.rl_trained_levels()
        self.partial = low > 0 or high < 1
        steps = self._steps_in_range()
        self.segments = len(steps)
        per_step = accumulation * self.segments if self.method == 'piflow' else accumulation
        pulled = accumulation * (1 + table['fake_updates']) if self.method == 'dmd' else accumulation
        self.plan = Plan(rows, accumulation, per_step, pulled, replicas)
        # Micro batches taken from the dataset so far, by each replica: their noise is drawn by their number.
        self.count = 0
        self.updates = 0
        self.launch = self.twin = self.pictures = None
        self.keeps_launch = False
        self.twin_optimizer = None
        # Updates of the auxiliary network before the first of the model, and whether it had those of the coming step.
        self.warmed, self.fake_done = 0, False
        # The spread of each sampling step's images in its first updates.
        self.spread = {}
        # x0_spread of pfm's last updates.
        self.recent = collections.deque(maxlen=SPREAD_UPDATES)
        self.alarmed = False
        self._warn(steps)

    def _steps_in_range(self):
        """The steps of the few-step sampler that this run trains: all of them, but for one of Wan 2.2's two models. Counted
        for a picture of a usual size; each size has its own schedule."""
        if not self.partial:
            return list(range(self.table['steps']))
        low, high = self.model.rl_trained_levels()
        sample = sample_for(self.settings[False], (1024, 1024, 1))
        shift_of(self.model, sample)
        quantiles = [self.model.preview_quantile(s) for s in (self.table['sigmas'] or self.model.turbo_sigmas(sample))]
        steps = [i for i, quantile in enumerate(quantiles) if low - 1e-6 <= quantile <= high + 1e-6]
        if not steps:
            raise ValueError(f'[turbo] none of the {len(quantiles)} steps ({", ".join(f"{q:.3f}" for q in quantiles)}) lies '
                             f'between [model] min_t = {low} and max_t = {high}: raise steps, or change shift or sigmas')
        return steps

    def _warn(self, steps):
        table, model = self.table, self.model
        own = model.preview_settings(False)
        images = self.plan.images_per_step
        if images < FEW_IMAGES[self.method] and is_main_process():
            print(f'WARNING: [turbo] an optimizer step averages over {images} image(s). Its noise levels are drawn once for each '
                  f'micro batch, so fewer than {FEW_IMAGES[self.method]} make the training noisy: raise '
                  'gradient_accumulation_steps or micro_batch_size_per_gpu.', flush=True)
        if own['steps'] <= 10 and own['cfg'] == 1 and is_main_process():
            print(f'WARNING: [turbo] {model.name} is made for {own["steps"]} steps without guidance already: there is little to '
                  'win here.', flush=True)
        if self.partial and is_main_process():
            low, high = model.rl_trained_levels()
            print(f'WARNING: [turbo] this run trains the noise levels {low} to {high} only ([model] min_t, max_t): step(s) '
                  f'{", ".join(str(i + 1) for i in steps)} of {table["steps"]}. The other steps need the other model, distilled '
                  'by a run of its own with the same [turbo] table.', flush=True)
        self.scales = {edits: cfg_scale(table, model, edits) for edits in (False, True)} if self.method != 'pfm' else {}
        for edits, scale in self.scales.items():
            model.rl_check(sample_for({**self.settings[edits], 'cfg': scale}, (1024, 1024, 1)))
        if self.method == 'dmd' and not self.embedded_guidance and all(scale == 1 for scale in self.scales.values()):
            warn_ignored(f'[turbo] cfg = 1: {model.name} has no guidance to build into the few-step model, so only the matching '
                         'of the distributions is left, which alone tends to give grey pictures. Set cfg if it can be guided.')
        if self.method == 'pfm' and not self._bakes and table['caption_dropout'] != METHOD_DEFAULTS['pfm']['caption_dropout']:
            warn_ignored('[turbo] caption_dropout ignored: without cfg_baking no prediction without a caption is asked for.')
        if self.method == 'piflow' and table['repulsion'] and not self.embedded_guidance:
            warn_ignored(f'[turbo] repulsion ignored: {model.name} is guided by cfg, and a higher cfg is the same thing.')
            table['repulsion'] = 0.0

    @property
    def needs_twin(self):
        return self.method == 'dmd'

    @property
    def loader_class(self):
        return MaskedTurboLoader if self.method == 'pfm' else TurboLoader

    def prepare_layers(self, layers):
        """Once the pipeline layers exist and before the engine has them."""
        if self.head is not None:
            mixture.wrap(self.head, layers)

    def steps_per_epoch(self, batches):
        if batches < self.plan.pulled:
            warn_ignored(f'[turbo] the dataset has {batches} micro batches for each replica and an optimizer step takes '
                         f'{self.plan.pulled}: every step goes through it more than once.')
        return max(batches // self.plan.pulled, 1)

    def attach(self, engine, pipeline_model, loss_fn):
        """Once the optimizer exists and before a checkpoint is loaded: the weights are those the run starts from."""
        self._attach(engine, pipeline_model)
        self.loss_fn = loss_fn
        if self.method == 'dmd':
            loss_fn.stats += tuple(f'x0_{name}_step{i + 1}' for i in range(self.table['steps']) for name in ('std', 'mean'))
        if self.head is not None:
            loss_fn.gmflow = mixture.MixtureLoss(self.table['components'])
        if self.method != 'pfm' and self.teacher is None:
            self.launch = WeightCopy(engine, pipeline_model, self.is_adapter)
        if self.needs_twin:
            self._make_twin(engine, pipeline_model)
        if self.method == 'pfm':
            error = None
            if engine.is_last_stage():
                try:
                    self.pictures = loss_fn.pictures = PictureLoss(self.table, self.model, engine.device)
                except Exception as e:  # noqa: BLE001
                    error = e
            all_ok(error)

    def _make_twin(self, engine, pipeline_model):
        from utils.loss_scale import LossScaler
        from utils.step_guard import NonFiniteGuard
        from utils.turbo.twin import Twin
        params = [p for p in pipeline_model.parameters() if p.requires_grad]
        guard = NonFiniteGuard(self.config['nonfinite_patience']) if getattr(engine, 'nonfinite_guard', None) else None
        scaler = LossScaler.from_spec(self.config['loss_scale']) if getattr(engine, 'loss_scaler', None) else None
        self.twin = Twin(engine, params, self.twin_optimizer, guard=guard, scaler=scaler, model=self.model,
                         by_content=self.block_swap)
        self.twin_optimizer = None

    def start(self, loader, run_dir, ema=None, resumed_from=None, weights_only=False):
        """Before the first step, after a checkpoint is loaded. resumed_from: its folder. weights_only: without the state of
        the optimizers."""
        self.loader = loader
        self.run_dir = Path(run_dir)
        self.ema = ema
        self.optimizer = self.engine.optimizer.optimizer if self.zero_engine and self.twin is not None else \
            self.engine.optimizer
        if resumed_from is not None:
            self._load(Path(resumed_from), weights_only)
        self._describe()

    def _describe(self):
        if not is_main_process():
            return
        table, plan = self.table, self.plan
        levels = '' if table['sigmas'] is None else f' at {table["sigmas"]}'
        print(f"[turbo] {self.method}: a model for {table['steps']} step(s){levels}, sampler '{table['sampler']}', without cfg. An "
              f'optimizer step has {plan.accumulation} micro batches on each of {plan.replicas} replica(s): '
              f'{plan.images_per_step} images.')
        if self.method == 'dmd':
            print(f'[turbo] The auxiliary network takes {table["fake_updates"]} steps for each of the model, and '
                  f'{table["fake_warmup"]} before the first. Its second set of trained weights takes '
                  f'{self.twin.num_bytes() / 1024 ** 3:.2f} GB on this GPU, and its optimizer as much as the model\'s own.')
        if self.method != 'pfm':
            source = table['teacher_path'] or 'the model this run starts from'
            print(f'[turbo] The teacher is {source}' + (' with the adapters of [teacher]' if table['teacher_adapters'] else '')
                  + (', a frozen copy on the GPU.' if self.launch is None else ', whose weights are put in the place of the '
                     'trained ones for its forwards.'))

    # The parts every method uses.

    def _pull(self, count):
        """Batches of the dataset; both ends of the pipeline take them off the data loader."""
        if not (self.first or self.engine.is_last_stage()):
            return None
        return [next(self.loader) for _ in range(count)]

    def _rows(self, raw):
        """The Rows of batches just pulled, on the first stage."""
        if not self.first:
            return []
        with self._making_inputs():
            rows = [self._as_rows(item, (self.count + i) * self.replicas + self.replica) for i, item in enumerate(raw)]
        return rows

    def _as_rows(self, item, number):
        settings, key = self.settings[item['edits']], (item['size'], item['edits'])
        if key not in self.schedules:
            batches = {'cond': {**item['batch'], 'mask': None}, 'uncond': {**item['null'], 'mask': None}}
            sample = sample_for(settings, item['size'], item['references'][0] or ())
            self.schedules[key] = schedule = Schedule(self.model, sample, self.model.rl_denoiser(batches),
                                                      self.table.get('noise_shift'))
            self.measured = self.measured or schedule.numbers()
        return Rows(self.model, item, self.schedules[key], settings, number, self.table['seed'])

    def _span(self, rows):
        """(the steps this run trains, the lowest and the highest position of its noise levels)."""
        schedule = rows.schedule
        if not self.partial:
            return list(range(len(schedule))), 0.0, 1.0
        low, high = self.model.rl_trained_levels()
        steps = [i for i, q in enumerate(schedule.quantiles) if low - 1e-6 <= q <= high + 1e-6]
        if len(steps) != self.segments:
            raise ValueError(f'[turbo] at {rows.size[0]}x{rows.size[1]} {len(steps)} of the steps lie in the trained noise levels '
                             f'and at 1024x1024 {self.segments}: set [turbo] sigmas or shift')
        ends = [schedule.position(noise_share(rows.denoiser, min(max(q, 1e-4), 1 - 1e-6))) for q in (low, high)]
        return steps, *ends

    def _place(self, kind, number, count):
        """A number from 0 to 1 for a micro batch, one in each of `count` equal parts for that many micro batches in a row."""
        order = torch.randperm(count, generator=generator(self.table['seed'], kind, number // count))
        draw = float(torch.rand((), generator=generator(self.table['seed'], kind, 'within', number), dtype=torch.float64))
        return (int(order[number % count]) + draw) / count

    @contextlib.contextmanager
    def _teaching(self):
        """The forwards inside are the teacher's."""
        if self.launch is not None:
            with self._sampling(self.launch), mixture.mode(self.model, 'original'):
                yield
            return
        self._on_teacher = True
        try:
            with self._sampling():
                yield
        finally:
            self._on_teacher = False

    _on_teacher = False

    def _forward(self, features, *command):
        if not self._on_teacher:
            return super()._forward(features, *command)
        with self.model.turbo_teacher_branch(*command), fp8_training.teacher_run():
            if self.stages > 1:
                return self._pipeline_forward(features, engine=self.teacher_engine)
            x = tuple(f.to(self.engine.device) for f in features)
            for layer in self.teacher.layers:
                x = layer(x)
            return self._prediction(x)

    def _features(self, item):
        return item.rows.features(item.x, item.quantile, item.guidance, item.conditioning)

    def _label(self, item):
        return item.label

    def _note(self, name, value):
        self.loss_fn.note(name, value, 1)

    # The training.

    def next_step(self):
        """The micro batches of the next optimizer step, as get_micro_batches_for_step gives them."""
        if self.method == 'dmd':
            self._warm_up()
        self.loader.mark()
        raw = self._pull(self.plan.pulled)
        self.loader.hold()
        items = {'pfm': self._pfm, 'dmd': self._dmd, 'piflow': self._piflow}[self.method](self._rows(raw))
        # Nothing can give the step up any more.
        self.count += self.plan.pulled
        self.fake_done = False
        self.loader.release()
        if self.head is not None:
            # Until after_step().
            self.head.mode = 'mixture'
        return self._hand_out([(item,) for item in items], self.plan.accumulation)

    def _pfm(self, batches):
        """One step from a noised picture of the dataset, whose result the loss decodes and compares with it."""
        table, drawn = self.table, []
        for rows in batches:
            steps, low, high = self._span(rows)
            share = rows.schedule.share(low + (high - low) * self._place('levels', rows.number,
                                                                         self.plan.accumulation * self.replicas))
            quantile, level = rows.schedule.at(rows.denoiser, min(max(share, 1e-3), 1.0))
            x0 = rows.clean()
            scale = self._baked_scale(rows)
            # A network that is asked without a caption too has to be trained without one now and then.
            dropped = scale > 1 and rows.draw('caption') < table['caption_dropout']
            drawn.append((rows, level.a * x0 + level.b * rows.noise('state'), x0, quantile, level, 1.0 if dropped else scale,
                          dropped))
        nulls = [None] * len(drawn)
        if self._bakes:
            def ask():
                if self.together and drawn:
                    # Another GPU may ask while this one has nothing to ask, and needs its forward for the weights.
                    rows, x, _, quantile, *_ = drawn[0]
                    self._last = rows.features(x, quantile, conditioning='uncond'), 'uncond', 0, False
                return [None if scale == 1 else rows.predict(self._one, x, quantile, 0, 'uncond', 'uncond')
                        for rows, x, _, quantile, _, scale, _ in drawn]
            with self._sampling():
                nulls = self._phase(ask)
        return [Item(rows, x, quantile, picture_label(rows, x, x0, level, null, level.s, 1 / scale),
                     'uncond' if dropped else 'cond')
                for (rows, x, x0, quantile, level, scale, dropped), null in zip(drawn, nulls or ())]

    @property
    def _bakes(self):
        """Whether any micro batch may need the prediction without its caption: the same on every rank."""
        first = self.table['cfg_baking']
        return max(2.0 if first is None and not self.embedded_guidance else first or 1.0, self.table['edit_cfg_baking']) > 1

    def _baked_scale(self, rows):
        if rows.edits:
            return self.table['edit_cfg_baking']
        if self.table['cfg_baking'] is not None:
            return self.table['cfg_baking']
        # Video models were trained this way without it.
        return 1.0 if self.embedded_guidance or rows.size[2] > 1 else 2.0

    # dmd: Decoupled DMD (spec in docs/turbo.md).

    def _start_step(self, turn, steps):
        """The sampling step that is trained in this turn: each once in as many turns. The same on every replica."""
        order = torch.randperm(len(steps), generator=generator(self.table['seed'], 'turn', turn // len(steps)))
        return steps[int(order[turn % len(steps)])]

    def _roll_out(self, batches, turn=None):
        """The few-step model's images from noise, stopped at a random step: what it predicts there is trained. turn: one step for
        all of them. The images of the sampling steps differ, and the auxiliary network is not told which one it sees: it has to
        know those the model is about to be trained on. None: one for each micro batch."""
        for rows in batches:
            steps, _, _ = self._span(rows)
            rows.step = self._start_step(rows.number // self.replicas if turn is None else turn, steps)
            rows.x, rows.x0, _ = rows.rollout(self._one, rows.step, steps[0])

    @property
    def _plain_guidance(self):
        """The guidance an embedded-guidance model takes for its prediction without any."""
        return 1.0 if self.embedded_guidance else None

    def _fake_item(self, rows):
        """The auxiliary network learns to denoise the few-step model's images as any diffusion model learns its dataset."""
        _, low, high = self._span(rows)
        place = low + (high - low) * (FIRST + (LAST - FIRST) * rows.draw('fake level'))
        noise = rows.noise('fake')
        quantile, level, x = rows.noised(rows.x0, noise, rows.schedule.share(place))
        return Item(rows, x, quantile, mse_label(rows.target(rows.x0, noise, level), [1.0] * len(rows)),
                    guidance=self._plain_guidance)

    def _fake_rates(self):
        """The auxiliary network's learning rates: a share of the model's, whose warm-up it does not take part in."""
        ratio, warming = self.table['fake_lr_ratio'], self.updates < self.config.get('warmup_steps', 0)
        return [ratio * (group.get('initial_lr', group['lr']) if warming else group['lr']) for group in self.optimizer.param_groups]

    def _train_fake(self, batches):
        """Its optimizer steps on these images, inside twin.in_place()."""
        size, rates = self.plan.gradient_accumulation, self._rates
        # The other stages have no images to count.
        for start in range(0, self.table['fake_updates'] * size, size):
            items = []
            if self.first:
                with self._making_inputs():
                    items = [self._fake_item(rows) for rows in batches[start:start + size]]
            iterator = self._hand_out([(item,) for item in items], size)
            for group, lr in zip(self._twin_groups(), rates):
                group['lr'] = lr
            self.engine.reset_activation_shape()
            with fp8_training.step_scope(training=True):
                self.engine.train_batch(iterator)
            guard = getattr(self.engine, 'nonfinite_guard', None)
            if guard is not None:
                guard.check_patience()

    def _twin_groups(self):
        optimizer = self.engine.optimizer
        return (optimizer.optimizer if self.zero_engine else optimizer).param_groups

    @contextlib.contextmanager
    def _as_fake(self):
        """The auxiliary network in the place of the model."""
        if self.ema is not None:
            # It may still read the weights of the last step.
            self.ema.wait()
        self._rates = self._fake_rates()
        with self.twin.in_place():
            self.loss_fn.on_fake = True
            try:
                yield
            finally:
                self.loss_fn.on_fake = False

    def _warm_up(self):
        """The auxiliary network starts as the model and has to know the few-step images before it is of use."""
        updates, size = self.table['fake_updates'], self.plan.gradient_accumulation
        if self.warmed < self.table['fake_warmup'] and is_main_process():
            print(f'[turbo] the auxiliary network takes {self.table["fake_warmup"] - self.warmed} steps before the model\'s first',
                  flush=True)
        while self.warmed < self.table['fake_warmup']:
            self.loader.mark()
            raw = self._pull(updates * size)
            self.loader.hold()
            batches = self._rows(raw)
            with self._sampling():
                self._phase(lambda: self._roll_out(batches))
            with self._as_fake():
                self._train_fake(batches)
            self.warmed += updates
            self.count += updates * size
            self.loader.release()

    def _dmd(self, batches):
        size = self.plan.gradient_accumulation
        fakes, mine = batches[:-size], batches[-size:]
        with self._sampling():
            # After SIGTERM in the middle of a step the auxiliary network has had its part of it.
            self._phase(lambda: self._roll_out(mine if self.fake_done else [*fakes, *mine], self.updates))
        with self._teaching():
            self._phase(lambda: [self._ask_teacher(rows) for rows in mine])
        with self._as_fake():
            if not self.fake_done:
                self._train_fake(fakes)
                self.fake_done = True
            with self._sampling():
                self._phase(lambda: [self._ask_fake(rows) for rows in mine])
        self._watch(mine)
        return [self._matched(rows) for rows in mine]

    def _ask_teacher(self, rows):
        """The teacher's prediction at the level the two networks are compared at, and what its guidance changes at a level
        below that of the step."""
        table, schedule = self.table, rows.schedule
        _, low, high = self._span(rows)

        def position(kind, most=1.0):
            first, last = max(FIRST, low), min(LAST, high, most)
            return first + (last - first) * rows.draw(kind) if last > first else None
        own = schedule.position(schedule.shares[rows.step])
        shared = table['schedule'] == 'shared'
        rows.match_share = schedule.share(position('match'))
        if shared:
            guide_share = rows.match_share
        else:
            place = position('guide', own)
            guide_share = schedule.shares[rows.step] / 2 if place is None else schedule.share(place)
        plain = self._plain_guidance
        rows.match_noise = rows.noise('match')
        quantile, level, x = rows.noised(rows.x0, rows.match_noise, rows.match_share)
        y = rows.predict(self._one, x, quantile, schedule.step_of(rows.match_share), guidance=plain)
        rows.teacher_x0 = level.split(x, y)[0]
        scale = self.scales[rows.edits]
        rows.guide_x0 = rows.teacher_x0
        if not self.embedded_guidance and scale == 1:
            rows.pull = torch.zeros_like(rows.x0)
            return
        quantile, level, x = rows.noised(rows.x0, rows.match_noise if shared else rows.noise('guide'), guide_share)
        step = schedule.step_of(guide_share)
        if self.embedded_guidance:
            conditional = rows.predict(self._one, x, quantile, step, guidance=plain)
            if scale == 1:
                guided = rows.predict(self._one, x, quantile, step)
            else:
                _, guided = rows.guided(self._one, x, quantile, guide_share, scale)
        else:
            conditional, guided = rows.guided(self._one, x, quantile, guide_share, scale)
        rows.guide_x0 = level.split(x, conditional)[0]
        rows.pull = level.split(x, guided)[0] - rows.guide_x0

    def _ask_fake(self, rows):
        quantile, level, x = rows.noised(rows.x0, rows.match_noise, rows.match_share)
        y = rows.predict(self._one, x, quantile, rows.schedule.step_of(rows.match_share), guidance=self._plain_guidance)
        rows.fake_x0 = level.split(x, y)[0]

    def _matched(self, rows):
        """The training item: the way the images should go, over how far the teacher would take them."""
        def distance(x):
            return x.abs().flatten(1).mean(1).clamp(min=LEAST_NORMALIZER).view(-1, *[1] * (x.ndim - 1))
        match = rows.teacher_x0 - rows.fake_x0
        if self.table['normalize'] == 'joint':
            normalizer = distance(rows.x0 - (rows.teacher_x0 + rows.pull))
            direction = (match + rows.pull) / normalizer
        else:
            normalizer = distance(rows.x0 - rows.teacher_x0)
            direction = match / normalizer + rows.pull / distance(rows.x0 - rows.guide_x0)
        if not torch.isfinite(direction).all():
            raise FloatingPointError('the prediction of the teacher or of the auxiliary network gave NaN or inf')
        level = rows.schedule.levels[rows.step]
        # x0 = (d x - b y) / (a d - b c), and the loss is half the mean square of the way that is left.
        slope = -level.b / level.determinant
        gradient = rows.denoiser.pack(direction) * -slope
        self._note('dm_rms', match.square().mean().sqrt())
        self._note('ca_rms', rows.pull.square().mean().sqrt())
        self._note('normalizer', normalizer.mean())
        return Item(rows, rows.x, rows.schedule.quantiles[rows.step],
                    linear_label(gradient, 0.5 * direction.square().flatten(1).mean(1)))

    def _watch(self, batches):
        """Pictures whose latents spread more and more are the usual way this training fails."""
        if not batches:
            return
        spread = sum(float(rows.x0.std()) for rows in batches) / len(batches)
        mean = sum(float(rows.x0.mean()) for rows in batches) / len(batches)
        # All of one sampling step. The average over the steps can look normal while the first grow and the last shrink.
        step = batches[0].step
        for name in ('', f'_step{step + 1}'):
            self._note(f'x0_std{name}', spread)
            self._note(f'x0_mean{name}', mean)
        usual = self.spread.setdefault(step, [])
        if len(usual) < ALARM_AFTER:
            usual.append(spread)
            return
        first = sum(usual) / len(usual)
        if not first / ALARM < spread < first * ALARM and not self.alarmed:
            self.alarmed = True
            print(f'WARNING: [turbo] the latents of the images of step {step + 1} now have a standard deviation of {spread:.3f}, '
                  f'and at first {first:.3f}: colours and contrast are probably running away. Look at the previews; stop at an '
                  'earlier save, or use a lower learning rate, a lower cfg or more fake_updates.', flush=True)

    # piflow: pi-Flow, with the model's own output as a velocity that holds for the whole step.

    @property
    def _states(self):
        return self.table['states'] or (STATES_DISTILLED if self.embedded_guidance else STATES)

    def _piflow(self, batches):
        if self.head is not None:
            return self._piflow_mixture(batches)
        with self._sampling():
            self._phase(lambda: self._walk(batches))
        with self._teaching():
            self._phase(lambda: [self._follow_policy(rows) for rows in batches])
        return [item for rows in batches for item in rows.items]

    def _walk(self, batches):
        for rows in batches:
            steps, _, _ = self._span(rows)
            _, _, rows.visited = rows.rollout(self._one, steps[-1], steps[0])
            rows.steps = steps

    def _follow_policy(self, rows):
        """What the velocity of each step should be: the teacher's, averaged over places on the way that step takes."""
        table, schedule = self.table, rows.schedule
        count = self._states
        rows.items = []
        for step, (x, x0, n) in zip(rows.steps, rows.visited):
            level, share = schedule.levels[step], schedule.shares[step]
            end = schedule.shares[step + 1] if step + 1 < len(schedule) else 0.0
            velocity = torch.zeros_like(x0)
            for i in range(count):
                # One in each of as many equal parts, away from the end where a state is all picture.
                place = (i + rows.draw('query', step, i)) / count
                quantile, at = schedule.at(rows.denoiser, max(share + (end - share) * place, 1e-3))
                state = at.a * x0 + at.b * n
                velocity += self._teacher_velocity(rows, state, quantile, at, step) / count
            target = (level.c + level.d) / (level.a + level.b) * x + velocity / level.gain
            rows.items.append(Item(rows, x, schedule.quantiles[step],
                                   mse_label(rows.denoiser.pack(target), [level.gain ** 2] * len(rows))))
            self._note('teacher_gap', (velocity - (n - x0)).square().mean().sqrt())

    def _teacher_velocity(self, rows, state, quantile, level, step):
        repulsion = self.table['repulsion']
        _, y = rows.guided(self._one, state, quantile, level.s, self.scales[rows.edits])
        if repulsion:
            plain = rows.predict(self._one, state, quantile, step, guidance=1.0)
            y = y + repulsion / (1 - repulsion) * (y - plain)
        clean, noise = level.split(state, y)
        return noise - clean

    # piflow with policy = 'gmflow': what one forward gives is a mixture that says how the velocity changes on the way.

    def _piflow_mixture(self, batches):
        fold = self.model.turbo_head_unfold
        with self._sampling():
            if not self.head_checked:
                with mixture.mode(self.model, 'channels'):
                    self._phase(lambda: mixture.check_groups(batches[0], self._one, self.head, fold))
                self.head_checked = True
            with mixture.mode(self.model, 'mixture'):
                self._phase(lambda: self._walk_mixtures(batches, fold))
        with self._teaching():
            self._phase(lambda: [self._follow_mixtures(rows, fold) for rows in batches])
        return [item for rows in batches for item in rows.items]

    def _walk_mixtures(self, batches, fold):
        for rows in batches:
            steps, _, _ = self._span(rows)
            rows.visited = mixture.walk(rows, self._one, steps, self.table, self._states, fold)

    def _follow_mixtures(self, rows, fold):
        """The teacher's velocity at the states the policy of each step visits."""
        rows.items, whole = [], sum(length for *_, length in rows.visited)
        for x, step, states, length in rows.visited:
            targets = []
            for (share, *_), z in states:
                quantile, level = rows.schedule.at(rows.denoiser, share)
                state = mixture.unfolded(z, fold, back=True) * (level.a + level.b)
                targets.append(mixture.unfolded(self._teacher_velocity(rows, state, quantile, level, step), fold))
            # What a step counts for is how long it is.
            label = mixture.label(rows, x, rows.schedule.levels[step], states, targets, length * len(rows.visited) / whole, fold)
            rows.items.append(Item(rows, x, rows.schedule.quantiles[step], label))

    def after_step(self):
        """After an optimizer step. Returns its scalars."""
        if self.head is not None:
            self.head.mode = 'plain'
        self.updates += 1
        table = self.loss_fn.take()
        if torch_dist.is_available() and torch_dist.is_initialized() and torch_dist.get_world_size() > 1:
            table = table.to(_object_device() or 'cpu')
            torch_dist.all_reduce(table)
        scalars = {f'turbo/{name}': total / count for name, (total, count) in zip(self.loss_fn.stats, table.tolist()) if count}
        self._watch_drift(scalars.get('turbo/x0_spread'))
        return scalars

    def _watch_drift(self, spread):
        if spread is None or self.alarmed:
            return
        self.recent.append(spread)
        average = sum(self.recent) / len(self.recent)
        if len(self.recent) == SPREAD_UPDATES and average > SPREAD_ALARM:
            self.alarmed = True
            if is_main_process():
                print(f'WARNING: [turbo] the predicted latents spread {average:.2f} times as much as those of the dataset: they drift '
                      'in a way the decoder does not show. Use latent_mse_weight = 0.1 or a lower learning rate, from an earlier save.',
                      flush=True)

    # Saved models.

    # The output layer of policy = 'gmflow' is small, and what it is for is precise.
    save_float32_prefixes = (mixture.PREFIX,)

    def recipe_for_samplers(self):
        """How the few-step model is sampled, for a person (turbo.json) and for the ComfyUI node. None: not known yet."""
        table, model = self.table, self.model
        sample = sample_for(self.settings[False], (1024, 1024, 1))
        source = shift_of(model, sample)
        if source is None and self.measured is None:
            return None
        shares = table['sigmas'] or (self.measured['shares'] if source is None else model.turbo_sigmas(sample))
        recipe = {
            'method': self.method, 'steps': table['steps'], 'cfg': 1.0, 'sampler': table['sampler'], 'shift': source,
            'sigmas': [round(float(s), 6) for s in shares], 'model': model.name, 'updates': self.updates}
        if source is None:
            recipe['curve'] = self.measured['curve']
        # The state of a flow model is (1 - s) x0 + s n, of the others in ComfyUI x0 + sigma n.
        flow = source is not None or self.measured['flow']
        manual = bool(table['sigmas']) or source is None
        if manual:
            recipe['comfyui_sigmas'] = [round(s if flow else s / (1 - s), 6) for s in shares] + [0.0]
        if self.embedded_guidance:
            recipe['guidance'] = sample['guidance']
        if self.method != 'pfm':
            recipe['teacher_cfg'] = self.scales[False]
        if self.head is None:
            recipe['how'] = (
                f"ComfyUI: load {'the base model with this LoRA at strength 1' if self.is_adapter else 'this model'}; KSampler with "
                f"steps {table['steps']}, cfg 1, sampler '{table['sampler']}', "
                + ('and `comfyui_sigmas` in a ManualSigmas node (SamplerCustomAdvanced)' if manual else
                   f"scheduler 'simple' and shift {source:g} (at 1024x1024)") + '. No negative prompt.')
        else:
            recipe['how'] = (
                "ComfyUI: the nodes of tools/comfyui_turbo_gmflow; load "
                + ('the base model with this LoRA at strength 1' if self.is_adapter else 'this model')
                + f', then Turbo GMFlow with {mixture.FILE}, SamplerCustomAdvanced and BasicGuider. No negative prompt.')
        return recipe

    def saving(self, state_dict):
        """Take what is not the model's out of a saved model's tensors, on the rank that writes it. Returns what adds the rest to
        its folder."""
        head = {key[len(mixture.PREFIX):]: state_dict.pop(key) for key in list(state_dict) if key.startswith(mixture.PREFIX)}
        recipe = self.recipe_for_samplers()

        def finish(folder):
            if recipe is None:
                # Saved before the first step, and this model's noise levels are only known from its inputs.
                return
            if head:
                mixture.write_head(folder / mixture.FILE, head, self.model, self.table, recipe)
            for path in folder.glob('adapter_model.safetensors'):
                add_metadata(path, {f'turbo.{key}': str(value) for key, value in recipe.items()})
            write_atomic(folder / 'turbo.json', (json.dumps(recipe, indent=2) + '\n').encode())
        return finish

    # Checkpoints.

    def _recipe(self):
        return {key: self.table[key] for key in RECIPE_KEYS}

    def _twin_file(self):
        """With ZeRO every rank holds a part of the auxiliary network's weights."""
        grid = self.engine.grid
        if self.zero_engine:
            return f'turbo_fake_rank_{torch_dist.get_rank():05d}.pt'
        return f'turbo_fake_stage_{grid.get_pipe_parallel_rank():02d}.pt'

    def save(self, folder):
        """Next to a checkpoint's own files: what a resumed run needs besides the weights."""
        folder, error = Path(folder), None
        try:
            if self.replica == 0:
                state = {'recipe': self._recipe(), 'count': self.count, 'updates': self.updates, 'warmed': self.warmed,
                         'measured': self.measured, 'fake_done': self.fake_done, 'spread': self.spread,
                         'launch': self.launch.shadow if self.keeps_launch else {}}
                folder.mkdir(parents=True, exist_ok=True)
                torch_save_atomic(state, folder / f'turbo_stage_{self.engine.grid.get_pipe_parallel_rank():02d}.pt')
            if self.twin is not None and (self.zero_engine or self.replica == 0):
                folder.mkdir(parents=True, exist_ok=True)
                torch_save_atomic({**self.twin.state_dict(), 'layout': self._layout()}, folder / self._twin_file())
        except Exception as e:  # noqa: BLE001
            error = e
        all_ok(error)

    def _layout(self):
        """What the parts of the auxiliary network's weights depend on."""
        return {'stages': self.stages, 'replicas': self.replicas if self.zero_engine else 1,
                'zero': self.twin.stage}

    def _load(self, folder, weights_only):
        error, files, fits = None, [], True
        try:
            files = sorted(folder.glob('turbo_stage_*.pt'))
            self._load_files(files)
            if self.twin is not None:
                fits = self._load_twin(folder, weights_only)
        except Exception as e:  # noqa: BLE001
            error = e
        all_ok(error)
        if not files:
            if self.launch is not None:
                # The distillation starts here, and what it learns from is what it starts from.
                self.launch.follow(0.0)
                self.keeps_launch = True
            elif self.teacher is not None and not self.table['teacher_path'] and is_main_process():
                print("WARNING: [turbo] the teacher is the model of [model]'s files, not the checkpoint this run goes on from. For "
                      "that one, start a new run whose [model] names it, or set [turbo] teacher_on = 'cpu'.", flush=True)
        if self.twin is not None and not self._everywhere(fits):
            # On every rank or on none.
            self.twin.restart()
            self.warmed, self.fake_done = 0, False
            warn_ignored('[turbo] the checkpoint has no auxiliary network that fits this run (another method, another split over '
                         'the GPUs, or not of a [turbo] run): it starts from the model as it is now, with its warm-up.')

    @staticmethod
    def _everywhere(value):
        if not (torch_dist.is_available() and torch_dist.is_initialized() and torch_dist.get_world_size() > 1):
            return value
        count = torch.tensor([int(not value)], device=_object_device() or 'cpu')
        torch_dist.all_reduce(count)
        return not int(count)

    def _load_twin(self, folder, weights_only):
        path = folder / self._twin_file()
        if not path.exists():
            return False
        state = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
        if state['layout'] != self._layout() or not self.twin.fits(state):
            return False
        self.twin.load_state_dict(state, optimizer=not weights_only)
        return True

    def _load_files(self, files):
        """Every rank reads every stage's file, so a run may resume with another split over the stages."""
        if not files:
            warn_ignored('The checkpoint is not of a [turbo] run: its weights are what this one starts from.')
            return
        states = [torch.load(path, map_location='cpu', weights_only=True, mmap=True) for path in files]
        state = states[0]
        self.count, self.measured = state['count'], state['measured']
        if state['recipe'] == self._recipe():
            self.updates, self.warmed, self.spread = state['updates'], state['warmed'], dict(state['spread'])
            self.fake_done = state['fake_done']
        else:
            changed = [f'{key} = {state["recipe"].get(key)!r} -> {value!r}' for key, value in self._recipe().items()
                       if state['recipe'].get(key) != value]
            warn_ignored(f'[turbo] the checkpoint was trained with other settings ({", ".join(changed)}): the run goes on from its '
                         'weights toward the new ones.')
            self.updates = state['updates']
        launch = {key: value for part in states for key, value in part.get('launch', {}).items()}
        if launch and self.launch is not None:
            self.keeps_launch = True
            for key, value in self.launch.shadow.items():
                value.copy_(launch[key])

