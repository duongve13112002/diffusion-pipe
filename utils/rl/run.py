"""An [rl] run (docs/rl.md): what train.py calls.

A rollout makes several images for each of a few prompts with the weights as they are, scores them and turns the scores into
training items: states of those images with a label that says which way the prediction there should move. The next optimizer
steps train on them, through the same engine and with everything around it (EMA, fp8, block swap, saves) as in any other run.

The images are made by utils/rl/sampler.py on the first pipeline stage of each data-parallel replica, which has the other
stages run the forwards with it (utils/preview.py StageForwards). Every replica has prompts of its own."""

import collections
import contextlib
import math
import time
from concurrent import futures
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.distributed as torch_dist
from torch.nn import functional as F

from utils import fp8_training, stop_signal
from utils.common import all_ok, empty_cuda_cache, is_main_process, torch_save_atomic, warn_ignored
from utils.isolate_rng import isolate_rng
from utils.preview import (Decoding, FailedElsewhere, Interrupted, Sample, StageForwards, Unsupported, _EmaWeights,
                           _from_every_rank, _object_device, default_size, sampling_noise_levels, write_frames)
from utils.rl import objectives
from utils.rl.config import micro_batch_size, plan, rollout_settings, trained_levels
from utils.rl.objectives import View
from utils.rl.rewards import RolloutBatch, RunContext, combine, reward_class
from utils.rl.sampler import PromptImages, generator

# nft adds its noise at levels from the noisier part of the schedule.
NFT_SHARE = 0.6
# The side the pooled latents of rdm are averaged down to.
POOLED = 8
# The methods whose images are made by a copy of the weights that follows them.
FOLLOWED = ('nft', 'spin')


class WeightCopy:
    """A copy of the trained weights that can take their place for a while. Data-parallel rank 0 of each pipeline stage holds
    it, on the CPU, and hands it to the others when it is needed."""

    def __init__(self, engine, pipeline_model, is_adapter, dtype=None):
        self.is_adapter = is_adapter
        self.dtype = dtype
        self.shadow = {}
        self.swap = _EmaWeights(self, pipeline_model, engine)
        self.follow(0.0)

    def wait(self):
        """Its updates are done when follow() returns."""

    @torch.no_grad()
    def follow(self, decay):
        """copy = decay * copy + (1 - decay) * weights."""
        from utils.zero_engine import gathered
        error = None
        for key, p in self.swap.params.items():
            with gathered([p]) if self.swap.partitioned else contextlib.nullcontext():
                if not self.swap.holds or error is not None:
                    continue
                try:
                    value = p.detach().to('cpu', self.dtype or p.dtype, copy=True)
                    self.shadow[key] = value if decay == 0 else self.shadow[key].lerp_(value, 1 - decay)
                except Exception as e:  # noqa: BLE001
                    error = e
        all_ok(error)

    def num_bytes(self):
        return sum(t.numel() * t.element_size() for t in self.shadow.values())

    @contextlib.contextmanager
    def in_place(self):
        """The copy in the place of the weights inside, and the very same weights as before afterwards."""
        self.swap.put()
        try:
            yield
        except Interrupted:
            self.swap.restore()
            raise
        # Any other error ends the run, and the other GPUs may not get here: restore() waits for them.
        self.swap.restore()


def pooled_view(images, spatial):
    """(the images averaged down to at most POOLED x POOLED, the way back of a change of them)."""
    def pool(x):
        x = spatial(x)
        flat = x.reshape(-1, 1, *x.shape[-2:])
        return F.adaptive_avg_pool2d(flat, tuple(min(side, POOLED) for side in x.shape[-2:])).reshape(len(x), -1)

    def pull_back(change):
        with torch.enable_grad():
            x = images.detach().clone().requires_grad_()
            (back,) = torch.autograd.grad(pool(x), x, change.reshape(len(x), -1).to(x.dtype))
        return back
    return pool(images), pull_back


def load_reference(path):
    """uint8 [H, W, 3] of a reference picture as the dataset decodes it."""
    from PIL import Image
    from models.base import convert_to_rgb
    from utils.table_source import open_media
    with Image.open(open_media(path)) as image:
        return np.array(convert_to_rgb(image))


def _tensor(picture):
    return None if picture is None else torch.from_numpy(np.ascontiguousarray(picture))


class RLRun(StageForwards, Decoding):
    """Every public method is a collective."""

    def __init__(self, config, model, dataset_config, replicas, micro_batch, vae=None):
        """Once the model is loaded: how many steps its sampler has decides how many micro batches an optimizer step has.
        vae: what model.get_vae gave, when the images are decoded (config.needs_vae)."""
        self.vae = vae
        self.table = table = config['rl']
        self.method = table['method']
        self.model = model
        self.is_adapter = 'adapter' in config
        self.disable_block_swap = config.get('disable_block_swap_for_eval', False)
        self.block_swap = bool(config.get('blocks_to_swap', 0))
        self.rewards = [reward_class(kind)(settings, name) for kind, name, settings in table['reward_tables']]
        self.candor = next((r for (kind, _, _), r in zip(table['reward_tables'], self.rewards) if kind == 'candor'), None)
        self.needs_pixels = any(r is not self.candor for r in self.rewards)
        self.needs_real_pixels = any(r.needs_real_images for r in self.rewards)
        width, height = default_size(dataset_config)
        self.settings = {edits: rollout_settings(model, table, edits) for edits in (False, True)}
        own_cfg = model.preview_settings(False)['cfg']
        if own_cfg > 1 and getattr(model, 'cfg', 1) > 1 and table['cfg'] == 1:
            print(f'WARNING: [rl] {model.name} trains the prediction that its [model] cfg = {own_cfg:g} guides, and the images are '
                  f'made without that guidance: weaker ones than it makes in use. [rl] cfg = {own_cfg:g} puts it back, at twice '
                  'the forwards.', flush=True)
        # Released to be used without guidance, with a guidance embedding or not.
        if self.candor is not None and own_cfg == 1:
            print(f'WARNING: [rl] {model.name} is guidance-distilled: it has hardly learned what an image without its prompt '
                  'looks like, so candor is a weak judge here. A vlm reward says more.', flush=True)
        steps = {}
        for edits, settings in self.settings.items():
            sample = Sample('', (), {**settings, 'width': width, 'height': height})
            model.rl_check(sample)
            steps[edits] = len(self._steps_in_range([model.preview_quantile(sigma) for sigma in model.preview_sigmas(sample)]))
        low, high = model.rl_trained_levels()
        if low > 0 or high < 1:
            print(f'WARNING: [rl] this run trains the noise levels {low} to {high} only ([model] min_t, max_t), {steps[False]} of '
                  "the steps an image takes. The images go through all of them with this one model, so what it does outside its "
                  'range is in the pictures and in their scores too.', flush=True)
            if self.candor is not None:
                self.candor.stay_within(low, high)
        kinds = [False] + [True] * bool(getattr(model, 'max_control_images', 0))
        self.steps = min(steps[kind] for kind in kinds)
        self.plan = plan(table, trained_levels(table, self.steps), replicas, micro_batch_size(micro_batch))
        self.rollout = 0
        # Rollouts the model was trained on; the warm-up of a reward is not one.
        self.trained = 0
        self.steps_since_refresh = 0
        # The usual distance between two images of a prompt in each view, as the first rollout measured it.
        self.distances = {}
        self.old = self.launch = self.tap = None
        # Whether the launch weights are not those of the [model] files, so that a checkpoint has to hold them.
        self.keeps_launch = False
        self.prompts = []
        self.updates_left = 0
        self.scalars = {}
        self.warming_up = False

    def _steps_in_range(self, quantiles):
        """The steps of a schedule the run trains: all, but for a model that has only a part of the noise levels."""
        low, high = self.model.rl_trained_levels()
        if low <= 0 and high >= 1:
            return list(range(len(quantiles)))
        steps = [i for i, quantile in enumerate(quantiles) if low - 1e-6 <= quantile <= high + 1e-6]
        if self.method == 'grpo' and steps and steps[-1] < len(quantiles) - 1:
            # trained_levels() takes the last one off, which draws no noise. Here that is another.
            steps.append(steps[-1] + 1)
        if len(steps) < 1 + (self.method == 'grpo'):
            raise ValueError(f'[rl] none of the {len(quantiles)} steps of an image lies between [model] min_t = {low} and max_t = '
                             f'{high}: raise [rl] steps')
        return steps

    def steps_per_epoch(self, prompts):
        """The optimizer steps one pass over a replica's prompts gives."""
        if prompts < self.plan.prompts:
            warn_ignored(f'[rl] the dataset has {prompts} prompts for each replica and a rollout takes {self.plan.prompts}: every '
                         'rollout goes through it more than once.')
        return max(prompts * self.plan.updates // self.plan.prompts, 1)

    def attach(self, engine, pipeline_model, loss_fn):
        """Once the optimizer exists and before a checkpoint is loaded: the weights are those the run starts from."""
        self._attach(engine, pipeline_model)
        self.loss_fn = loss_fn
        table = self.table
        if self.method == 'rdm' and table['features'] == 'model':
            self._find_features()
        if table['kl_beta'] > 0 or self.tap is not None:
            self.launch = WeightCopy(engine, pipeline_model, self.is_adapter)

    def _find_features(self):
        from utils.rl.features import ModelFeatures
        reason = None
        if self.stages > 1:
            reason = 'its layers are split over pipeline stages'
        elif self.together:
            reason = '[zero] stage = 3 keeps no whole layer on a GPU'
        elif self.block_swap:
            reason = 'blocks_to_swap moves its layers'
        else:
            try:
                self.tap = ModelFeatures(self.model, self.pipeline_model, self.engine.device, self.table['features_layer'],
                                         self.table['features_sigma'])
            except Unsupported as error:
                reason = str(error)
        if reason is not None:
            self._without_features(reason)

    def start(self, loader, run_dir, tb_writer=None, wandb=None, vae_in_loader=False, resumed_from=None):
        """Before the first step, after a checkpoint is loaded. resumed_from: its folder."""
        self.loader = loader
        self.run_dir = Path(run_dir)
        self.tb_writer, self.wandb = tb_writer, wandb
        self._keep_vae(vae_in_loader)
        grid = self.engine.grid
        self.context = RunContext(self.engine.device, self.replica, self.replicas,
                                  grid.get_data_parallel_group() if self.replicas > 1 else None, self.table['seed'], str(run_dir))
        error = None
        if self.first:
            try:
                for reward in self.rewards:
                    reward.prepare(self.context)
            except Exception as e:  # noqa: BLE001
                error = e
        all_ok(error)
        if self.method in FOLLOWED:
            # In float32: a slow average of bf16 weights would never move.
            self.old = WeightCopy(self.engine, self.pipeline_model, self.is_adapter,
                                  torch.float32 if self.method == 'nft' else None)
        if resumed_from is not None:
            self._load(Path(resumed_from))
        self._describe()

    def _describe(self):
        if not is_main_process():
            return
        plan, table = self.plan, self.table
        forwards = self.steps * (1 if table['cfg'] == 1 else 2)
        extra = []
        if self.candor is not None:
            extra.append(f'{self.candor.forwards()} for candor')
        if self.method in FOLLOWED:
            extra.append(f'{plan.levels * (2 if self.method == "spin" else 1)} for the predictions of the older weights')
        if table['kl_beta'] > 0:
            extra.append(f'{plan.levels} for the launch weights')
        print(f'[rl] {self.method}: a rollout is {plan.prompts * plan.replicas} prompts x {plan.images} images, in '
              f'{plan.updates} optimizer step(s) of {plan.accumulation} micro batches of {plan.rows} rows on each of '
              f'{plan.replicas} replica(s).')
        print(f'[rl] Each image takes {forwards} forwards to make' + (f', {", ".join(extra)}' if extra else '')
              + f', and is trained at {plan.levels} noise levels. Rewards: '
              + (', '.join(f'{r.name} (weight {r.weight:g})' for r in self.rewards) or 'none') + '.')
        if table['cfg'] != 1:
            print('[rl] cfg is on for the images; the training moves the prediction with the prompt alone.')

    # A phase: forwards on every rank.

    def _branch(self, branch, step, fresh):
        return self.model.rl_branch(branch, step, fresh)

    def _forward(self, features, *command):
        with fp8_training.step_scope(training=False):
            return super()._forward(features, *command)

    def _one(self, features, branch, step, fresh):
        """One forward, on the first stage."""
        self._in_forward = True
        if self.together:
            self._last = features, branch, step, fresh
        prediction = self._run(features, branch, step, fresh)
        self._in_forward = False
        return prediction

    def _phase(self, work):
        """work() on the first stage of every replica, with the other stages running its forwards. Returns when every rank is
        done; an error on one is raised on all."""
        self._in_forward, self._last = False, None
        result, error = None, None
        try:
            if self.first:
                result = work()
                self._command(None)
            else:
                self._follow()
        except (Interrupted, FailedElsewhere) as stopped:
            if isinstance(stopped, Interrupted):
                raise
        except Exception as e:  # noqa: BLE001
            if not self.first or (self._in_forward and (self.together or self.stages > 1)):
                # The other GPUs are in the middle of the same forward: nothing brings them back.
                raise
            error = e
            self._command(None)
        while True:
            stop, busy, failed = self._tick(False, failed=error is not None)
            if stop:
                raise Interrupted()
            if not busy:
                break
            if self.together and not failed:
                # The others gather each layer's weights from this GPU too, so it has to run the forward with them.
                self._forward(*self._last)
        all_ok(error)
        return result

    @contextlib.contextmanager
    def _sampling(self, weights=None):
        """Forwards outside a training step, with these weights (None: the model's). Nothing in here changes the training."""
        module = self.engine.module
        was_training = module.training
        empty_cuda_cache()
        self.model.prepare_block_swap_inference(disable_block_swap=self.disable_block_swap)
        try:
            with torch.no_grad(), isolate_rng(), sampling_noise_levels(self.model):
                module.eval()
                with weights.in_place() if weights is not None else contextlib.nullcontext():
                    yield
        finally:
            module.train(was_training)
            empty_cuda_cache()
            self.model.prepare_block_swap_training()

    # A rollout.

    def _pull(self):
        """The prompts of a rollout; both ends of the pipeline take them off the data loader."""
        if not (self.first or self.engine.is_last_stage()):
            return None
        return [next(self.loader) for _ in range(self.plan.prompts)]

    def _kept_steps(self, prompt):
        """The steps whose states are trained. grpo: neighbours in the noisier half, the same for every prompt."""
        if self.method in FOLLOWED:
            return []
        steps = self._steps_in_range(prompt.quantiles)
        count, wanted = len(steps), self.plan.levels
        if self.method == 'grpo':
            places = max(count // 2, wanted) - wanted + 1
            start = int(torch.randint(places, (1,), generator=generator(self.table['seed'], 'window', self.rollout)))
            return steps[start:start + wanted]
        if wanted >= count:
            return steps
        chosen = torch.randperm(count, generator=generator(self.table['seed'], 'steps', prompt.number))[:wanted]
        return sorted(steps[i] for i in chosen)

    def _positions(self, prompt):
        """Where nft and spin add noise to finished images: one random point in each of as many equal parts of the schedule."""
        steps = self._steps_in_range(prompt.quantiles)
        first, last = steps[0], steps[-1]
        # Beyond the last step of a range that ends early lie levels the run does not train.
        length = last - first + (last == len(prompt.levels) - 1)
        end = length * (NFT_SHARE if self.method == 'nft' else 1.0)
        draws = torch.rand(self.plan.levels, generator=generator(self.table['seed'], 'levels', prompt.number)).tolist()
        return [first + (i + draw) / self.plan.levels * end for i, draw in enumerate(draws)]

    def _make(self, raw):
        """The images of every prompt, with all that has to be measured with the weights that made them."""
        prompts = []
        for index, row in enumerate(raw):
            references = row['references']
            # Counted over all replicas, so that the images do not depend on how many there are.
            number = (self.rollout * self.plan.prompts + index) * self.replicas + self.replica
            prompt = PromptImages(self.model, row['batch'], row['null'], row['size'], self.settings[row['edits']], references,
                                  number, self.table)
            prompt.name = row['name']
            keep = self._kept_steps(prompt)
            prompt.make(self._one, self.plan.images, keep, keep if self.method == 'grpo' else ())
            if self.method in FOLLOWED:
                clean, count = prompt.images, self.plan.images
                if self.method == 'spin':
                    clean = torch.stack([prompt.real().expand_as(clean), clean], 1).flatten(0, 1)
                for n, position in enumerate(self._positions(prompt)):
                    noise = prompt.noise('again', range(count), n)
                    if self.method == 'spin':
                        noise = noise.repeat_interleave(2, 0)
                    quantile, step = prompt.between(position)
                    prompt.add_noised(self._one, clean, noise, quantile, step)
            if self.candor is not None:
                prompt.candor = self.candor.measure(prompt, self._one) if self.candor.applies(references) else \
                    self.candor.nothing(len(prompt.images))
            prompt.forget()
            prompts.append(prompt)
        return prompts

    def _pixels(self, x, sample):
        return self.model.rl_decode(x, self.vae, sample)

    def _pictures(self, prompts, samples_due):
        """(frames of every image, the dataset's own picture of every prompt), as uint8; None where nobody looks at them."""
        images, real = [], []
        for prompt in prompts:
            wanted = self.needs_pixels or (samples_due and len(images) < self.plan.images * self.table['save_samples_prompts'])
            for x in prompt.images:
                self.context.leave_on_sigterm()
                images.append(self._decode(x[None], prompt.sample) if wanted else None)
            real.append(self._decode(prompt.real(), prompt.sample) if self.needs_real_pixels else None)
        self._put_vae_away()
        return images, real

    def _judge(self, prompts):
        """On the first stage: (one score per image of this replica, float32 [prompts, images], NaN where there is none; how
        much each prompt's scores differ, from 0 to 1; the batch the rewards have seen)."""
        every = self.table['save_samples_every']
        samples_due = bool(every) and self.rollout % every == 0 and self.replica == 0
        batch, scores, error = None, [], None
        if self.first:
            try:
                images, real = ([None] * (len(prompts) * self.plan.images), [None] * len(prompts))
                if self.needs_pixels or samples_due:
                    images, real = self._pictures(prompts, samples_due)
                pictures = [[load_reference(path) for path in prompt.references] if self.needs_pixels else []
                            for prompt in prompts]
                # One tensor per picture, however many images were made with it: that is how the rewards know it again.
                pictures = [[_tensor(picture) for picture in row] for row in pictures]
                index = torch.arange(len(prompts)).repeat_interleave(self.plan.images)
                batch = RolloutBatch([_tensor(image) for image in images], [prompts[i].caption for i in index], index,
                                     [pictures[i] for i in index],
                                     [_tensor(picture) for picture in real], self.rollout,
                                     {'prompt_ids': [prompt.name for prompt in prompts]})
            except Exception as e:  # noqa: BLE001
                error = e
        self._agree(error)
        if self.first:
            try:
                if self.candor is not None:
                    batch.extra['candor'] = self.candor.finish(torch.cat([p.candor for p in prompts]), self.context)
                scores = self._scores(batch)
            except Exception as e:  # noqa: BLE001
                error = e
        self._agree(error)
        if not self.first:
            return None, None, None
        if self.rewards:
            total, differ = combine(scores, self.rewards, batch, self.context)
        else:
            total, differ = torch.zeros(len(batch)), torch.ones(len(prompts))
        self._note(batch, scores, total)
        if samples_due:
            self._save_samples(prompts, images, scores, total)
        return total.reshape(len(prompts), -1), differ, batch

    @staticmethod
    def _agree(error):
        """Every rank leaves the rollout when one of them has failed or got SIGTERM."""
        all_ok(None if isinstance(error, Interrupted) else error)
        if stop_signal.requested():
            raise Interrupted()

    def _learn(self, batch):
        """Rewards that are trained learn from the rollout. Last, when nothing can give the rollout up any more: it would be
        made again and learned from twice."""
        if not self.first:
            return
        for reward in self.rewards:
            # Raises on every replica or on none.
            reward.learn(batch)
            self._found.update({f'rl/{reward.name}_{key}': float(value) for key, value in reward.metrics().items()})

    def _scores(self, batch):
        """[scores of every image] for each reward, those that wait for servers at the same time."""
        def score(reward):
            values = reward.score(batch).detach().float().cpu()
            return torch.where(reward.chosen(batch), values, torch.full_like(values, float('nan')))

        remote = [reward for reward in self.rewards if reward.remote]
        threads = ThreadPoolExecutor(max(len(remote), 1))
        try:
            waiting = {id(reward): threads.submit(score, reward) for reward in remote}
            scores = []
            for reward in self.rewards:
                self.context.leave_on_sigterm()
                while reward.remote and not futures.wait([waiting[id(reward)]], timeout=1).done:
                    self.context.leave_on_sigterm()
                scores.append(waiting[id(reward)].result() if reward.remote else score(reward))
            return scores
        finally:
            # After SIGTERM not even for the requests under way: the checkpoint comes first.
            threads.shutdown(wait=not stop_signal.received(), cancel_futures=True)

    def _note(self, batch, scores, total):
        """What the rewards say about the rollout, for the log."""
        found = {}
        for reward, values in zip(self.rewards, scores):
            known = values[torch.isfinite(values)]
            if reward is not self.candor and len(known):
                found[f'rl/{reward.name}_mean'] = float(known.mean())
        if self.rewards:
            found['rl/unscored'] = float((~torch.isfinite(total)).float().mean())
        self._found.update(found)

    def _share_scalars(self, started):
        """The mean over the replicas of what each noted."""
        gathered = [found for found in _from_every_rank(self._found if self.first else None) if found is not None]
        self.scalars = {}
        for name in dict.fromkeys(name for found in gathered for name in found):
            values = [found[name] for found in gathered if name in found and math.isfinite(found[name])]
            if values:
                self.scalars[name] = sum(values) / len(values)
        self.scalars['rl/rollout'] = self.rollout
        self.scalars['rl/rollout_seconds'] = time.monotonic() - started

    def _save_samples(self, prompts, images, scores, total):
        """The images of the first prompts, from the best score to the worst, to see what the rewards like."""
        folder = self.run_dir / 'rl_samples' / f'rollout{self.rollout:06d}'

        def warn(error):
            print(f'WARNING: the images of rollout {self.rollout} are not all saved: {type(error).__name__}: {error}', flush=True)

        lines, count = [], self.plan.images
        for p, prompt in enumerate(prompts[:self.table['save_samples_prompts']]):
            rows = range(p * count, (p + 1) * count)
            order = sorted(rows, key=lambda i: -float(total[i]) if math.isfinite(total[i]) else math.inf)
            lines.append(f'{p:02d}: {prompt.caption}')
            for place, i in enumerate(order):
                parts = [f'{reward.name} {float(values[i]):.4g}' for reward, values in zip(self.rewards, scores)]
                lines.append(f'    {place + 1}: ' + ', '.join([f'score {float(total[i]):.3f}', *parts]))
            try:
                if len(images[order[0]]) == 1:
                    strip = np.concatenate([images[i] for i in order], axis=2)
                    write_frames(folder / f'{p:02d}', strip, 1)
                    self._log_picture(f'rl/{p:02d}', strip[0], prompt.caption)
                else:
                    for name, i in (('best', order[0]), ('worst', order[-1])):
                        write_frames(folder / f'{p:02d}_{name}', images[i], getattr(self.model, 'framerate', None) or 16)
            except Exception as error:  # noqa: BLE001
                warn(error)
        try:
            folder.mkdir(parents=True, exist_ok=True)
            (folder / 'prompts.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8', errors='surrogateescape')
        except OSError as error:
            warn(error)

    def _log_picture(self, tag, picture, caption):
        if self.tb_writer is not None:
            self.tb_writer.add_image(tag, picture, self.rollout, dataformats='HWC')
        if self.wandb is not None:
            self.wandb.log({tag: self.wandb.Image(picture, caption=caption)})

    def _look(self, prompts):
        """rdm: each prompt's images in every view they are compared in, as {view: (features, the way back)}."""
        for prompt in prompts:
            prompt.views = {'latent': (prompt.images, None), 'pooled': pooled_view(prompt.images, prompt.denoiser(1).spatial)}
        self._no_features = None
        if self.tap is not None:
            for prompt in prompts:
                try:
                    prompt.views['model'] = self.tap.of(prompt, self.table['seed'])
                except Unsupported as error:
                    self._no_features = str(error)

    def _agree_on_features(self, prompts):
        """A prompt whose image tokens are not found (its size may be the reason) is compared by its latents. A model of which
        the first rollout finds none is so from then on, on every replica."""
        told = _from_every_rank((self._no_features, any('model' in prompt.views for prompt in prompts or ())))
        reasons = [reason for reason, _ in told if reason is not None]
        if not reasons:
            return
        if 'model' in self.distances or any(found for _, found in told):
            warn_ignored(f"[rl] features = 'model' left out for some prompts, whose images are compared as latents: {reasons[0]}.")
        else:
            self._without_features(reasons[0])

    def _without_features(self, reason):
        warn_ignored(f"[rl] features = 'model' ignored, the images are compared as latents: {reason}.")
        self.tap = None

    def _measure_bandwidths(self, prompts):
        """How far apart the images of a prompt are in each view; the first time decides the kernels' widths. A collective
        over the replicas."""
        for name in ('latent', 'pooled', *(['model'] if self.tap is not None else [])):
            distances = [objectives.pair_distances(prompt.views[name][0]) for prompt in prompts if name in prompt.views]
            sums = torch.tensor([sum(float(d.median()) for d in distances),
                                 sum(float(d.std(unbiased=False) / d.mean().clamp(min=1e-12)) for d in distances),
                                 len(distances)], dtype=torch.float64)
            typical, spread, count = self.context.all_reduce(sums).tolist()
            if not count:
                continue
            self.distances.setdefault(name, typical / count)
            self._found[f'rl/distance_{name}'] = typical / count
            self._found[f'rl/distance_spread_{name}'] = spread / count

    def _point(self, prompts, scores, differ):
        """art and rdm: the way each image should go, by the images of its own group. A direction has the same size whatever
        the scores, so it is made smaller where the scores hardly differ."""
        for prompt, values, size in zip(prompts, scores, differ.tolist()):
            if self.method == 'art':
                direction, prompt.active = objectives.art_direction(prompt.images, values)
                prompt.direction = direction * size
                continue
            views = []
            for name, (features, back) in prompt.views.items():
                width = None
                if self.table['kernel'] == 'gaussian':
                    width = max(self.table['bandwidth'] * self.distances[name], 1e-6)
                views.append(View(features, back, width, self.table['features_weight'] if name == 'model' else 1.0))
            direction, prompt.active = objectives.rdm_direction(prompt.images, values, views)
            prompt.direction = direction * size
            prompt.views = {}

    def _image_parts(self, prompt):
        """The images of a prompt each update trains on: all of them for rdm, whose updates have prompts of their own."""
        parts = 1 if self.method == 'rdm' else self.plan.updates
        order = torch.randperm(self.plan.images, generator=generator(self.table['seed'], 'parts', prompt.number))
        return [part.sort().values for part in order.chunk(parts)]

    def _roll(self):
        """One rollout: images, scores, and the training items of the next updates."""
        started = time.monotonic()
        self.loader.mark()
        raw = self._pull()
        self.loader.hold()
        self._found = {}
        with self._sampling(self.old):
            prompts = self._phase(lambda: self._make(raw))
        scores, differ, batch = self._judge(prompts)
        ready = [value for value in _from_every_rank(
            all(getattr(reward, 'ready', True) for reward in self.rewards) if self.first else None) if value is not None]
        if not all(ready):
            self.warming_up = True
            if is_main_process():
                print(f'[rl] rollout {self.rollout}: images for a reward to learn from first, the model is not trained on them',
                      flush=True)
            self._learn(batch)
            self._share_scalars(started)
            self.rollout += 1
            self.loader.release()
            return
        if self.warming_up and is_main_process():
            print(f'[rl] rollout {self.rollout}: every reward is ready, the training starts', flush=True)
        self.warming_up = False
        if self.launch is not None or self.method in objectives.DIRECTION_METHODS:
            # The model's features are those of the launch weights, so that they mean the same all through the run.
            with self._sampling(self.launch):
                self._phase(lambda: self._read(prompts))
                if self.tap is not None:
                    self._agree_on_features(prompts)
                if self.method == 'rdm' and self.first:
                    self._measure_bandwidths(prompts)
                if self.method in objectives.DIRECTION_METHODS:
                    self._phase(lambda: self._point(prompts, scores, differ))
        if self.first:
            for prompt, values in zip(prompts, scores):
                prompt.scores = values
                prompt.forget()
        self._learn(batch)
        self.prompts = prompts if self.first else []
        self.updates_left = self.plan.updates
        self._share_scalars(started)
        self.rollout += 1

    def _read(self, prompts):
        if self.table['kl_beta'] > 0:
            for prompt in prompts:
                prompt.add_reference(self._one)
        if self.method == 'rdm':
            self._look(prompts)

    # The training.

    def next_step(self):
        """The micro batches of the next optimizer step, as get_micro_batches_for_step gives them, after a rollout when the
        last one is used up."""
        while not self.updates_left:
            self._roll()
        update = self.plan.updates - self.updates_left
        self.updates_left -= 1
        items = self._items(update) if self.first else []
        if not self.updates_left:
            self.prompts = []
            self.loader.release()
        if self.stages == 1:
            return self._micro_batches(items)
        # All of them before the step: its own sends and receives go between the same GPUs. One at a time: each passes
        # through the memory of both.
        grid = self.engine.grid
        if self.first:
            for item in items:
                with self._making_inputs():
                    label = self._label(*item)
                torch_dist.send_object_list([label], dst=grid.stage_to_global(self.stages - 1), device=_object_device())
            return self._micro_batches(items)
        if not self.engine.is_last_stage():
            return None
        labels = collections.deque()
        for _ in range(self.plan.accumulation):
            box = [None]
            torch_dist.recv_object_list(box, src=grid.stage_to_global(0), device=_object_device())
            labels.append(box[0])
        # The last stage reads the labels only.
        return (((torch.zeros(1),), labels.popleft()) for _ in range(len(labels)))

    def _items(self, update):
        """[(prompt, state, rows)] of an update, one per micro batch, in the same order on every replica: with [zero] stage = 3
        all of them have to be at the same kind of prompt."""
        prompts = self.prompts
        if self.method == 'rdm':
            count = len(prompts) // self.plan.updates
            prompts = prompts[update * count:(update + 1) * count]
        items = []
        for prompt in prompts:
            part = self._image_parts(prompt)[0 if self.method == 'rdm' else update]
            for state in prompt.states:
                if self.method == 'spin':
                    items += [(prompt, state, torch.stack([2 * rows, 2 * rows + 1], 1).flatten())
                              for rows in part.split(self.plan.rows // 2)]
                else:
                    items += [(prompt, state, rows) for rows in part.split(self.plan.rows)]
        assert len(items) == self.plan.accumulation, (len(items), self.plan)
        return items

    @contextlib.contextmanager
    def _making_inputs(self):
        with torch.no_grad(), isolate_rng(), sampling_noise_levels(self.model):
            yield

    def _micro_batches(self, items):
        """One (features, label) after the other, when the engine asks: the features of a whole step hold the text of a
        prompt hundreds of times. What is used up is let go: the next rollout is made before this ends."""
        items = collections.deque(items)
        while items:
            prompt, state, rows = items.popleft()
            with self._making_inputs():
                with prompt.conditioning():
                    features = prompt.denoiser(len(rows)).features(state.x[rows], state.quantile, 'cond')
                # The last stage reads the labels it was sent.
                label = self._label(prompt, state, rows) if self.stages == 1 else (torch.zeros(1),)
            del prompt, state, rows
            yield features, label

    def _label(self, prompt, state, rows):
        """What the loss needs for these rows of a state."""
        table, level, penalty = self.table, state.level, self.table['kl_beta']
        if self.method == 'spin':
            second = state.second[rows]
            numbers = [objectives.spin_numbers(level, table['beta'], table['guard'], True, penalty) for _ in rows]
        elif self.method in objectives.DIRECTION_METHODS:
            second = prompt.denoiser(len(rows)).pack(prompt.direction[rows])
            numbers = [objectives.direction_numbers(level, prompt.active[i], table['eta'], penalty) for i in rows]
        else:
            second = state.second[rows]
            scores = prompt.scores[rows]
            known = torch.isfinite(scores)
            scores = torch.where(known, scores, torch.zeros_like(scores))
            if self.method == 'nft':
                numbers = [objectives.nft_numbers(level, share, active, table['beta'], penalty) for share, active in
                           zip(objectives.nft_share(scores).tolist(), known.tolist())]
            else:
                clip = table['clip_range'] or objectives.grpo_clip(math.prod(prompt.shape))
                numbers = [objectives.grpo_numbers(level, score, clip, penalty) for score in scores.tolist()]
        reference = None if state.reference is None else state.reference[rows]
        return objectives.label(state.y[rows], second, numbers, reference)

    def after_step(self):
        """After an optimizer step: let the copy of the weights that makes the images follow. Returns the step's scalars."""
        self.steps_since_refresh += 1
        if not self.updates_left:
            self.trained += 1
            if self.method == 'nft':
                self.old.follow(min(self.table['old_decay_step'] * self.trained, self.table['old_decay_max']))
            elif self.method == 'spin' and self.steps_since_refresh >= self.table['refresh_every']:
                self.old.follow(0.0)
                self.steps_since_refresh = 0
        table = self.loss_fn.take()
        if torch_dist.is_available() and torch_dist.is_initialized() and torch_dist.get_world_size() > 1:
            table = table.to(_object_device() or 'cpu')
            torch_dist.all_reduce(table)
        scalars = dict(self.scalars)
        for name, (total, count) in zip(objectives.RLLoss.STATS, table.tolist()):
            if count:
                scalars[f'rl/{name}'] = total / count
        return scalars

    # Checkpoints.

    def save(self, folder):
        """Next to a checkpoint's own files: what a resumed run needs besides the weights."""
        error = None
        if self.replica == 0:
            stage = self.engine.grid.get_pipe_parallel_rank()
            state = {'rollout': self.rollout, 'trained': self.trained, 'steps_since_refresh': self.steps_since_refresh,
                     'distances': self.distances, 'method': self.method,
                     'old': self.old.shadow if self.old is not None else {},
                     'launch': self.launch.shadow if self.keeps_launch else {},
                     'rewards': {reward.name: reward.state_dict() for reward in self.rewards} if self.first else {}}
            try:
                Path(folder).mkdir(parents=True, exist_ok=True)
                torch_save_atomic(state, Path(folder) / f'rl_stage_{stage:02d}.pt')
            except Exception as e:  # noqa: BLE001
                error = e
        all_ok(error)

    def _load(self, folder):
        error = None
        try:
            files = sorted(folder.glob('rl_stage_*.pt'))
            self._load_files(files)
        except Exception as e:  # noqa: BLE001
            error = e
        all_ok(error)
        if not files and self.launch is not None:
            # The rl run starts here, and what it holds on to is what it starts from.
            self.launch.follow(0.0)
            self.keeps_launch = True

    def _load_files(self, files):
        """Every rank reads every stage's file, so a run may resume with another split over the stages."""
        if not files:
            warn_ignored('The checkpoint is not of an [rl] run: its weights are what this one starts from.')
            return
        states = [torch.load(path, map_location='cpu', weights_only=True, mmap=True) for path in files]
        self.rollout = states[0]['rollout']
        self.distances = dict(states[0].get('distances', {}))
        same_method = states[0]['method'] == self.method
        if same_method:
            self.trained, self.steps_since_refresh = states[0]['trained'], states[0]['steps_since_refresh']
        else:
            warn_ignored(f"The checkpoint is of method = '{states[0]['method']}': '{self.method}' starts from its weights as "
                         'in a new run. The rollouts are counted on and the rewards keep what they learned.')
        launch = {key: value for state in states for key, value in state.get('launch', {}).items()}
        if launch and self.launch is not None:
            self.keeps_launch = True
            for key, value in self.launch.shadow.items():
                value.copy_(launch[key])
        if same_method and self.old is not None and self.old.shadow:
            shadows = {key: value for state in states for key, value in state['old'].items()}
            missing = [key for key, value in self.old.shadow.items()
                       if key not in shadows or shadows[key].shape != value.shape]
            if missing:
                warn_ignored(f"The checkpoint has no older weights for method = '{self.method}' in {len(missing)} of "
                             f'{len(self.old.shadow)} tensors: they start from the current ones.')
            for key in self.old.shadow.keys() - set(missing):
                self.old.shadow[key].copy_(shadows[key])
        if self.first:
            saved = {name: state for part in states for name, state in part['rewards'].items()}
            for reward in self.rewards:
                if reward.name in saved:
                    reward.load_state_dict(saved[reward.name])
                elif reward.state_dict():
                    warn_ignored(f'The checkpoint has no state for the reward {reward.name}, which starts afresh.')
