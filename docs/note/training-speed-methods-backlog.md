# Backlog: methods that could make training faster

Date: 2026-12-29. Prompted by the question of which training methods of language models (DualPipe and others) would speed up diffusion training here, after runs with `pipeline_stages` were slow and ran out of memory at a higher `gradient_accumulation_steps`.

**Status: backlog, nothing implemented.** The owner does not see a benefit that justifies the work at the moment. None of the numbers below were measured in this repository; they come from the papers named, on language models or on ImageNet models trained from scratch.

## What limits a run with pipeline stages today

DeepSpeed runs the 1F1B schedule. With `S` stages and `M` micro batches per step (`gradient_accumulation_steps`) a GPU is busy at most `M / (M + S - 1)` of the time:

| Stages | M = 1 | M = 2 | M = 4 | M = 8 | M = 16 |
| --- | --- | --- | --- | --- | --- |
| 8 | 12.5% | 22% | 36% | 53% | 70% |

Raising `M` costs memory: stage `k` (from 0) holds the activations of up to `min(S - k, M)` micro batches, so the first stages run out first.

What the repository has already: `[zero]` stage 2 and 3 with `pipeline_stages = 1` (no pipeline, so no such waiting), fewer stages, and `activation_checkpointing` (`true`, `'unsloth'`, or `activation_checkpointing_fraction`).

## Candidates

| Method | What it does | Helps when | Verdict |
| --- | --- | --- | --- |
| V-shaped pipeline (V-Half) | Every GPU holds two pieces of the model, one from each half, so long and short activation lifetimes share a GPU | `pipeline_stages > 1` and memory is short | First, if any |
| Zero bubble (V-ZB) | Splits backward into input gradients and weight gradients and fills the waiting time with the second | `pipeline_stages > 1` and memory is not short | With the V shape: the same scheduler, another order |
| Sequence parallel (Ulysses) | Splits the tokens of a sample over GPUs | Video and very large images | After the two above |
| Tensor parallel | Splits every matrix product | A single layer is too large | Not now: the layers of about 30 model files would change, and ZeRO covers most of the need |
| Expert parallel | Splits the experts of a mixture-of-experts model | Large MoE models | Not now: HiDream is the only MoE model trained here, with 4 experts |
| Token dropping (SPRINT) | The middle blocks see 25% of the tokens, then a short training on all of them | Training from scratch | Not for fine-tuning without evidence |
| REPA for every model | Aligns features with a pretrained image encoder | Training from scratch | Exists for Iris-3B only |

DualPipe is a relative of the V shape; in its original form it keeps two copies of the weights per device.

Published numbers:

- V-shaped schedules ([arXiv 2405.15362](https://arxiv.org/abs/2405.15362)), against 1F1B on language models: V-Half about 1/2 of the activation memory and about 1/2 of the waiting; V-ZB almost no waiting at the memory of 1F1B; 7% to 55% more throughput with pipeline parallelism alone, 16% in a grid search over hybrid settings.
- Zero bubble ([arXiv 2401.10241](https://arxiv.org/abs/2401.10241)): up to 23% more throughput than 1F1B at a similar memory limit, 31% with a relaxed one.
- SPRINT ([arXiv 2510.21986](https://arxiv.org/abs/2510.21986)), ImageNet 256, 1M iterations: 1.94x less computing than the baseline with FID 2.29 against 2.36. Its 9.8x compares with the original, longer training. Low resolution first was cheaper still in the same table, with a worse FID (2.95).

## Doubts

- The V shape and zero bubble remove the same waiting: their gains do not add up, and with `[zero]` there is none to remove.
- With activation checkpointing on, the activations in flight are already small, so V-Half would save less memory than the paper reports.
- A LoRA has few weight gradients, so splitting them off fills less of the waiting than in a full fine-tune (reasoned, not measured).
- The schedule of DeepSpeed's `PipelineEngine` would have to be replaced, along with everything `utils/patches.py` hooks into it.

## Design notes, if it is taken up

- EMA: updated after the optimizer step, so the schedule does not matter. In the V shape a GPU averages its two pieces. With sequence parallelism one GPU of the group holds the average.
- `[teacher]`: the loss of a V-shaped pipeline is computed on the first GPU, so the teacher's pipeline has to be V-shaped too for its output to arrive there. It only runs forward, so zero bubble does not speed it up. In the V shape the first GPU also runs the teacher's last piece, which takes away the head start it has on the student today; running the teacher's forwards inside the student's waiting time could win it back. With sequence parallelism the teacher must see the same noise and timesteps and split the tokens as the student does.
- Checkpoints: the optimizer and EMA states are per stage, so resuming with another schedule has to redistribute them.
- Opt-in in the TOML config, the current schedule as the default. Loss, gradients, teacher output and EMA have to match 1F1B within rounding, on one node and on several.

## When to look at it again

- A run needs `pipeline_stages > 1` because `[zero]` does not fit it or does not support what it uses, and the `step ... time` lines show the GPUs waiting for each other rather than for data.
- Video or very large images become the main work (sequence parallelism).
- A large MoE model is added (expert parallelism).
- A model is trained from scratch (REPA, token dropping).

A cheap first step before any of it: measure on the real hardware how much of a step is waiting, with `[zero]` as the comparison.
