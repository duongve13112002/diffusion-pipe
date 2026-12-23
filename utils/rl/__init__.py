"""Reinforcement learning after training ([rl], docs/rl.md): the model makes images from the dataset's prompts, rewards
score them, and the weights move toward what scored well. Every model that can make previews can be trained this way.

config.py      the [rl] table: defaults, checks, warnings
objectives.py  the methods (rdm, art, nft, grpo, spin): directions, targets and losses
features.py    the image features the rdm method compares images with
runner.py      forwards on every pipeline stage, and the frozen copies of the weights the methods compare with
sampler.py     the model's own noise levels for a batch of images
source.py      rollouts, scores and training batches in place of the data loader's
rewards/       candor, adversarial, vlm, tags, hpsv3, http, custom"""
