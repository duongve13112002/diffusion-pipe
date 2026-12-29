"""What a reward gets and gives, and how several of them become one score per image."""

import collections
import dataclasses
import math

import torch
import torch.distributed as torch_dist

from utils.common import warn_ignored

# The most one image counts, in standard deviations of a prompt's scores.
LARGEST_SCORE = 5.0
APPLIES_TO = ('all', 'reference', 'no_reference')
# Keys every reward's table takes.
# name: in the log and in messages; empty for the table's own.
COMMON_DEFAULTS = {'name': '', 'weight': 1.0, 'applies_to': 'all'}


@dataclasses.dataclass
class RunContext:
    """The part of a run a reward may use. Rewards run on the first pipeline stage of each data-parallel replica; `group`
    holds those ranks, one per replica (None: the default group, or a single process)."""
    device: torch.device
    rank: int = 0
    world_size: int = 1
    group: object = None
    seed: int = 0
    run_dir: str = ''

    def all_reduce(self, tensor):
        """The sum over the replicas, in place, on every one of them. Every replica has to call it."""
        if self.world_size > 1:
            where = self.device if torch_dist.get_backend(self.group) == 'nccl' else torch.device('cpu')
            moved = tensor.to(where)
            torch_dist.all_reduce(moved, group=self.group)
            if moved is not tensor:
                tensor.copy_(moved)
        return tensor

    @staticmethod
    def leave_on_sigterm():
        """Raises when this process got SIGTERM. To call now and then in anything that takes long: the launcher gives a run
        thirty seconds, checkpoint included."""
        from utils import stop_signal
        from utils.preview import Interrupted
        if stop_signal.received():
            raise Interrupted()


@dataclasses.dataclass
class RolloutBatch:
    """One replica's images of one rollout. Image i was made from captions[i]; the images of one prompt have the same
    number in `groups`, stand next to each other and share their references and real image."""
    # uint8 [F, H, W, 3] on the CPU: one frame for an image. Sizes may differ from prompt to prompt.
    images: list
    captions: list
    # int64 [n], 0, 1, 2, ... on this replica.
    groups: torch.Tensor
    # For each image, the uint8 [H, W, 3] reference pictures its prompt came with (an empty list: text to image).
    references: list
    # For each prompt (not image), the dataset's own picture as uint8 [F, H, W, 3], through the same VAE; None without.
    real: list
    # Counts the rollouts of the run, from 0; a resumed run goes on counting.
    rollout: int = 0
    # What the candor reward needs and no other: scores in the model's own terms, filled in by the sampler.
    extra: dict = dataclasses.field(default_factory=dict)

    def __len__(self):
        return len(self.images)

    def __post_init__(self):
        assert len(self.images) == len(self.captions) == len(self.groups) == len(self.references)


class Reward:
    """A reward of its own `[rl.<key>]` table. Higher is better; only differences between the images of one prompt count.

    A score that could not be had (a server that did not answer, a caption with nothing to ask about) is NaN, never 0: that
    image is then left out for this reward instead of being punished for it."""

    # The keys of the table and their values when left out, next to COMMON_DEFAULTS.
    defaults = {}
    # Two images of a prompt whose scores differ by less than this are the same to it: the smallest standard deviation a
    # prompt's scores are divided by, in the units of score().
    std_floor = 1e-4
    # Whether it compares with the dataset's pictures.
    needs_real_images = False
    # Whether score() mostly waits for other machines: such rewards score at the same time.
    remote = False

    def __init__(self, table, name):
        """table: the reward's settings with every default filled in (config.py has checked the names). Raises ValueError
        for a value that makes no sense. Loads nothing: this runs before the model is loaded, on every rank."""
        self.table = table
        own = table.get('name', '')
        if not isinstance(own, str):
            raise ValueError(f'{name}: name must be a string, got {own!r}')
        self.name = name = own or name

        def number(key, value):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f'{name}: {key} must be a number, got {value!r}')
            return float(value)

        self.weight = number('weight', table['weight'])
        self.applies_to = table['applies_to']
        self.std_floor = number('std_floor', table.get('std_floor', self.std_floor))
        if not math.isfinite(self.weight) or self.weight < 0:
            raise ValueError(f'{name}: weight must be a number of at least 0, got {table["weight"]!r}')
        if self.applies_to not in APPLIES_TO:
            raise ValueError(f'{name}: applies_to must be one of {", ".join(APPLIES_TO)}, got {self.applies_to!r}')
        if not math.isfinite(self.std_floor) or self.std_floor <= 0:
            raise ValueError(f'{name}: std_floor must be a number above 0, got {self.std_floor!r}')

    def applies(self, references):
        """Whether applies_to names a prompt with these reference pictures."""
        return self.applies_to == 'all' or bool(references) == (self.applies_to == 'reference')

    def chosen(self, batch):
        """bool [len(batch)]: the images of the prompts applies_to names."""
        return torch.tensor([self.applies(references) for references in batch.references], dtype=torch.bool)

    def prepare(self, context):
        """Load what it needs and test it (contact each server once), before the first rollout. On the first stage of every
        replica. An exception stops the run."""
        self.context = context

    def join(self, context):
        """What the replicas do together before the first rollout: a collective, once prepare() has worked on all of them."""

    def score(self, batch):
        """float32 [len(batch)], NaN where an image could not be scored. No collective in here: one replica may take longer
        than another."""
        raise NotImplementedError

    def learn(self, batch):
        """After the scores of the rollout are used: for a reward that trains itself. A collective over the replicas."""

    def metrics(self):
        """{name: value} to log for the last rollout, averaged over the replicas by the caller; NaN is left out."""
        return {}

    def state_dict(self):
        """What a resumed run needs, as tensors, numbers and containers of them; the same on every replica."""
        return {}

    def load_state_dict(self, state):
        pass


class Failures:
    """Decides when a judge fails so often that the run has to stop: over several rollouts, so that one caption a server
    refuses does not end a run whose replicas have a few prompts each."""

    WINDOW = 5

    def __init__(self, name, ratio):
        self.name = name
        self.ratio = float(ratio)
        self.recent = collections.deque(maxlen=self.WINDOW)

    def share_at_once(self):
        """The share of the images of a single rollout that is too many."""
        return max(self.ratio, min(0.5, self.WINDOW * self.ratio))

    def judge(self, lost, asked, reasons):
        """lost: the prompt number of each image without a score; asked: how many images there were; reasons: why, the most
        frequent first. Raises RuntimeError, or prints a warning."""
        self.recent.append((len(lost), asked, len(set(lost))))
        if not lost:
            return
        why = '; '.join(list(dict.fromkeys(reasons))[:3])
        all_lost, all_asked, prompts = (sum(column) for column in zip(*self.recent))
        # The first rollouts are judged as if the rest of the window had gone well.
        too_many = all_lost > self.ratio * max(all_asked, self.WINDOW * asked) or len(lost) > self.share_at_once() * asked
        # A single prompt never stops a run, however small its rollouts.
        if too_many and prompts > 1:
            raise RuntimeError(f'{self.name}: {all_lost} of the last {all_asked} images got no score, more than '
                               f'max_failure_ratio = {self.ratio:g} allows, although a server is up: {why}')
        print(f'WARNING: {self.name}: {len(lost)} of {asked} images got no score and are left out for this reward: {why}',
              flush=True)


def group_statistics(scores, groups, count):
    """The mean and standard deviation (over n, not n - 1) of each group's finite scores, and how many there are. A group
    without any gets NaN."""
    finite = torch.isfinite(scores)
    values, index = scores[finite].double(), groups[finite]
    number = torch.zeros(count, dtype=torch.float64).index_add_(0, index, torch.ones_like(values))
    mean = torch.zeros(count, dtype=torch.float64).index_add_(0, index, values) / number
    square = torch.zeros(count, dtype=torch.float64).index_add_(0, index, (values - mean[index]) ** 2) / number
    return mean, square.sqrt(), number


def combine(scores, rewards, batch, context):
    """(one score per image, float32 [n], NaN for an image no reward could score; how much each prompt's scores differ,
    float32 [prompts] from 0 to 1: 1 when at least one reward's scores differ by its std_floor).

    Rewards have units of their own (a probability, a loss ratio, HPSv3's points), and some prompts score higher than others
    whatever the image. So each reward's scores are centred on their prompt's mean and divided by its standard deviation,
    which std_floor keeps from blowing up differences that mean nothing. The weighted sum of these is the score.
    A collective: the last step brings the scores of all replicas to the size the scores of one reward would have, whatever
    the number and weights of the rewards."""
    groups = batch.groups
    count = int(groups.max()) + 1 if len(groups) else 0
    total = torch.zeros(len(batch), dtype=torch.float64)
    scored = torch.zeros(len(batch), dtype=torch.bool)
    differ = torch.zeros(count, dtype=torch.float64)
    for reward, values in zip(rewards, scores):
        mean, std, _ = group_statistics(values, groups, count)
        z = (values.double() - mean[groups]) / std.clamp(min=reward.std_floor)[groups]
        # With weight 0 a reward is only looked at in the log.
        if reward.weight > 0:
            scored |= torch.isfinite(z)
            differ = torch.maximum(differ, (std.nan_to_num(nan=0.0) / reward.std_floor).clamp(max=1))
        known = torch.isfinite(z)
        total += reward.weight * torch.where(known, z, torch.zeros_like(z))
    total = torch.where(scored, total, torch.full_like(total, float('nan')))
    # Images one of the rewards missed have shifted their prompt's mean.
    mean, _, _ = group_statistics(total, groups, count)
    total = total - mean[groups]
    known = torch.isfinite(total)
    sums = context.all_reduce(torch.stack([total[known].square().sum(), differ[groups][known].square().sum()]))
    if sums[0] > 0:
        total = total * (sums[1] / sums[0]).sqrt()
    # A whole prompt shrinks where one image stands out too far: cutting that image alone would move the prompt's mean.
    for group in range(count):
        rows = groups == group
        largest = float(total[rows & known].abs().max()) if (rows & known).any() else 0.0
        if largest > LARGEST_SCORE:
            total[rows] *= LARGEST_SCORE / largest
    return total.float(), differ.float()


def fill_table(name, table, defaults):
    """A reward's table with its defaults; keys it does not have are named and ignored."""
    known = {**COMMON_DEFAULTS, **defaults}
    if unknown := sorted(set(table) - set(known)):
        warn_ignored(f'[rl.{name}] has unknown keys, which are ignored: {", ".join(unknown)}')
    return {**known, **{key: value for key, value in table.items() if key in known}}
