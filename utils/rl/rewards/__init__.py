"""The rewards of [rl]. Each scores the images of one rollout; combine() makes one number per image of them."""

from utils.rl.rewards.base import Reward, RolloutBatch, RunContext, combine

NAMES = ('candor', 'adversarial', 'vlm', 'tags', 'hpsv3', 'http', 'custom')


def reward_class(name):
    """The class of a reward, imported only when a run uses it."""
    if name == 'candor':
        from utils.rl.rewards.candor import Candor as cls
    elif name == 'adversarial':
        from utils.rl.rewards.adversarial import Adversarial as cls
    elif name == 'vlm':
        from utils.rl.rewards.vlm import VLMJudge as cls
    elif name == 'tags':
        from utils.rl.rewards.tags import TagReward as cls
    elif name in ('hpsv3', 'http'):
        from utils.rl.rewards.http import HTTPReward as cls
    elif name == 'custom':
        from utils.rl.rewards.custom import CustomReward as cls
    else:
        raise ValueError(f'unknown reward {name!r}: one of {", ".join(NAMES)}')
    return cls
