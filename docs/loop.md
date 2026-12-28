# Looped models: the `[loop]` table

A diffusion transformer is a list of blocks, each with weights of its own. In a looped model some of them run several times and the
others they replace are gone: the same amount of computing with fewer weights. `[loop]` turns a model into such a one by distillation
from the original.

```toml
[loop]
# Blocks 0 and 14 to 33 stay as they are, block 1 runs 13 times in place of blocks 1 to 13.
keep = '0-1, 14-33'
segments = [{blocks = 1, times = 13}]
rank = 512
```

**What it is for: less memory and a smaller file, not speed.** A looped model that stands for 34 blocks runs 34 blocks. The LoRAs of the
passes add a little: 6% in the looped Ideogram 4.6 of [1]. It becomes faster only when the passes are fewer than the original's blocks,
which costs quality. For fewer steps there is [`[turbo]`](turbo.md), and a looped model can go through it afterwards.

**What has been checked and what has not.** For every model but SDXL: with full rank the looped model computes what the original does,
a saved one comes back the same, adapters can be trained on it, and ComfyUI's own network computes with the file what the training does (tiny
random models on the CPU). Whole runs of `train.py` with a tiny MOSS-Image: one and several replicas, two pipeline stages, ZeRO-2 and 3,
resuming, previews, and LoRA, fp8, rewards and `[turbo]` on a looped model. **No real model has been looped with it yet, and nothing has run on
a GPU.** The numbers in this file come from the papers under [Sources](#sources), and say so.

- [In short](#in-short)
- [Which blocks: measure first](#which-blocks-measure-first)
- [Writing a plan](#writing-a-plan)
- [With or without a LoRA per pass](#with-or-without-a-lora-per-pass)
- [The training run](#the-training-run)
- [Is it as good as the original?](#is-it-as-good-as-the-original)
- [Using it: ComfyUI and other programs](#using-it-comfyui-and-other-programs)
- [Going on from a looped model](#going-on-from-a-looped-model): a LoRA, a fine-tune, `[turbo]`, `[rl]`
- [All settings](#all-settings)
- [With the other features](#with-the-other-features)
- [Notes on some models](#notes-on-some-models)
- [What the published experiments say](#what-the-published-experiments-say)
- [Sources](#sources)

## In short

1. Take a training config of your model: `[model]`, `dataset`, `[optimizer]`. [examples/loop/loop.toml](../examples/loop/loop.toml) is one.
2. Find out which blocks can loop. This trains nothing:
   ```bash
   python tools/loop_measure.py --config my_loop.toml --out /data/loop/measure
   ```
3. Paste the `[loop]` table of one of its `plan_*.toml` into the config and train:
   ```bash
   deepspeed --num_gpus=8 train.py --deepspeed --config my_loop.toml
   ```
4. Compare the result with the original:
   ```bash
   python tools/loop_measure.py --config my_loop.toml --out /data/loop/result --no-search --looped /data/runs/x/epoch10/model.safetensors
   ```
5. Load it in ComfyUI with the nodes in `tools/comfyui_looped`.

The original's files are never written to. The result is one new `model.safetensors`.

## Which blocks: measure first

Which blocks can share their weights differs from model to model, and from intuition. In Ideogram 4.6 [1] two blocks of the first third that
share their weights move the model's output by 0.009 (the median), two of the rest by 0.070, eight times as much, neighbours included. `tools/loop_measure.py` makes that
measurement on your model and your data:

```bash
python tools/loop_measure.py --config my_loop.toml --out /data/loop/measure                      # the search
python tools/loop_measure.py --config my_loop.toml --out /data/loop/measure --trial_steps 500    # and trains the best three
python tools/loop_measure.py --config my_loop.toml --out /data/loop/mine --no-search --tables my_plan.toml   # a [loop] table of yours
```

- The **error** of a looped model is `|its output - the original's|² / |the original's output|²` on noisy samples of your dataset, the mean over
  the samples and four noise levels. 0 is the original.
- Every segment of 2, 3, 4, 6, 8, 12 and 16 blocks, from every block on, is looped alone, with no LoRA and with three ranks. `report.txt` has a table of all of them
  with the parameters each saves.
- The segments that together save 10, 15, ... 50% of the parameters for the smallest sum of errors become plans. Each is measured as a whole
  model, next to the same blocks without the loops (the column `deleted`), which tells what the loops do.
- `plan_01.toml`, ... are `[loop]` tables to paste.

It uses every GPU, each holding the whole model, and the next free GPU takes the next block. A search that was stopped goes on with the same `--out`, as long as the
model, the dataset file, `--samples`, `--final_samples` and `--levels` are the same. `--sizes 1,2` also tries segments of two blocks that take turns, `--help` lists the rest.
A call with `--no-search` writes `compared.txt` and `compared.json` and leaves a search in the same folder as it is.

**How long it takes.** For a model of 60 blocks the default search is about 1,500 looped models, each run on 16 probes from the looped block on: some 13,000 whole forwards, plus
about 36,000 low-rank fits for the ranks above 0, and 64 forwards for each plan and its control. For a 20B image model expect hours on one GPU, divided by the number of GPUs. The log says after every block
how much is left at most. `--ranks 0,256`, `--lengths 2,4,8` or `--samples 2` cut it accordingly. A model that does not fit on a GPU goes there one layer at a time, which moves all of its weights
for every forward: that takes many times as long, so cut the search down first.

The error covers everything the model predicts (for MiniMax-H3 the pictures and the sound). Samples without a picture to make (the text rows of Beers) are left out, and the captions of
a training dataset are never dropped here.

**The error before training does not always say which plan is best after it.** For taking layers out of SDXL, half of them, the output's error was the best guide of those compared in [8], and the
errors of single layers could be added up. When half the blocks of a DiT are deleted it is not: in TinyFusion [7] the choice with the lowest error ended at FID 20.7 and one with a middling
error at 5.7. For rank 0 it says the least, as there the training does all the work. Hence `--trial_steps`: it trains the best plans for so many steps with your
config and measures them again. Choose by that when it matters.

## Writing a plan

`keep` numbers the original's blocks, `segments` number the kept ones. Both start at 0 and include both ends.

```toml
[loop]
# 16 of 46 blocks
keep = '0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45'
rank = 64
segments = [
    {blocks = [2, 4], times = 3},
    {blocks = [4, 6], times = 2, rank = 128},
    {blocks = [13, 15], times = 3},
]
```

The log prints what runs. By the original's numbers this is:

```
[loop] layers: 46 blocks in the original, 16 kept, 32 executions: 0, 3, (6, 9, 12) x3 as a group rank 64, (12, 15, 18) x2 as a group rank 128, 21, 24, 27, 30, 33, 36, (39, 42, 45) x3 as a group rank 64
[loop] layers: blocks 1, 2, 4, 5, 22, 23, 25, 26, 28, 29, 31, 32, 34, 35, 37, 38 of the original are not kept and no segment stands for them: nothing runs in their place
```

The second line names blocks that are taken out with nothing in their place, here because the plan keeps every third block everywhere and loops only some. It is worth a look: a deleted block costs more than a looped one
(see [the published experiments](#what-the-published-experiments-say)).

- `blocks` is one block or `[first, last]`. Segments may share blocks at their ends, as `[2, 4]` and `[4, 6]` do: block 4 then runs in both, 5 times
  here. One inside another is refused.
- `keep` is left out to keep all blocks: `{blocks = [2, 4], times = 2}` then makes the model longer.
- `keep` is a text because TOML files here take no list that mixes numbers and ranges. `[0, 1, 14]` and `[[0, 1], [14, 33]]` work too.
- `order = 'group'` (the default) runs `2 3 4 2 3 4`, `'each'` runs `2 2 3 3 4 4`. For one block there is no difference. **For a pretrained model
  `'each'` is likely the better one**, as every pass then stands closer to where its block was: LoopDrive [5] reaches 63.9 with it and 59.9 in turns, with the same two blocks. The default
  is the reading of "blocks 2 to 4, three times".
- A pass is told which blocks of the original it stands for: a segment stands for the blocks from its first kept one up to the next kept block after it, and its passes divide
  them in order. That decides which block a pass takes its LoRA and its own tensors from, and where the hidden states are compared with the original's.
- Leave the first and the last block alone where you can. In [5] and [6] the plans that keep both ends are the best ones, and in [6] the last blocks matter more (4.6 points of
  success rate) than the first (0.5).

Models with two kinds of blocks have a list of each, and a segment says which one it is of:

```toml
keep = {single = '0, 9-37'}
segments = [{stack = 'single', blocks = 0, times = 9, rank = 64}]
```

A list that `keep` does not name stays whole.

| blocks | models |
|---|---|
| `double`, `single` | Flux, Flux 2, Chroma, AuraFlow, HiDream, HunyuanImage-2.1, HunyuanVideo |
| `double`, `single`, `pixel` | Iris-3B |
| `double` | HunyuanVideo 1.5 |
| `layers` | Z-Image, Lumina 2, OmniGen2, Ernie Image, Ideogram 4 / 4.6, MOSS-Image, Beers |
| `blocks` | Wan, Qwen-Image, Qwen-Image-2.1, Krea 2, SD3, LTX-Video, LTX-2, Cosmos, Cosmos-Predict2, Anima, MiniMax-H3, MiniMax-H3-Image, P-H3-Image |
| cannot loop | SDXL: a UNet, whose layers differ in width and resolution. `[loop]` is ignored with a warning |

With one list, `stack` is not needed.

## With or without a LoRA per pass

- **`rank` above 0**: the passes of a block share its large matrices, and every pass adds a LoRA of its own to them. Norms, biases and modulation tables are each pass's own. It starts
  from the mean of the blocks a loop replaces, with each LoRA the best fit of that rank to what its block had besides, so it is close to the original
  before any training. The looped Ideogram 4.6 has this layout [1]; the start is that of [4].
- **`rank = 0`** (the default): the passes share everything. What tells them apart is a small vector per pass that is added to the timestep's embedding and starts at zero (`pass_embedding`, as in
  TinyLoop [2]); in models whose blocks hold a modulation table (Wan, LTX, Krea 2, the main blocks of Iris) each pass has that table to itself instead, and `pass_embedding` does nothing. It starts from the kept block and depends on
  the training entirely. It saves the most.
- A segment can have its own `rank`, so both can be in one model.

A LoRA costs `rank × (in + out)` a matrix. Sharing one matrix among K passes saves something only below
`rank = (K - 1) / K × in × out / (in + out)`: 1152 for a 4608 × 4608 matrix and two passes. **A matrix is shared only while a pass's LoRA is at most half its size**, `rank ≤ in × out / (2 (in + out))`,
which is that number for two passes, whatever the number of passes; above it every pass keeps the whole matrix of its own block. Small matrices reach that first, and small models altogether: 384 for the 1536 × 1536 matrices of Wan 1.3B.
The log says how many matrices are shared and how many are whole, how large the model is next to the original, and warns when it is not smaller.

The published errors before training for Ideogram 4.6 [1], for blocks 2 to 13 or 1 to 13:

| blocks × passes | rank | error | parameters saved |
|---|---|---|---|
| 6 × 2 | 256 | 0.012 | 14% |
| 4 × 3 | 256 | 0.032 | 19% |
| 3 × 4 | 256 | 0.042 | 22% |
| 2 × 6 | 256 | 0.054 | 25% |
| 1 × 13 | 128 | 0.134 | 32% |
| 1 × 13 | 256 | 0.079 | 30% |
| 1 × 13 | 384 | 0.053 | 29% |
| 1 × 13 (the released one) | 512 | 0.041 | 27% |
| 9 blocks deleted instead | | 0.165 | 26% |

There one block with a high rank does as well as three with half of it. The page does not say how its error is computed, so do not compare yours with it.

## The training run

It is an ordinary run with your dataset and `[optimizer]`. The original model is loaded as a frozen teacher, and the loss is

```
data_weight × loss on your data  +  loss_weight × distance to the original's output  +  feature_weight × distance to its hidden states
```

- All three are on by default (1.0, 1.0, 0.1). TinyLoop [2] tried them one by one: with all three FID 2.76, with data and features 3.15, and training **diverged** without the data or without the features.
- The hidden states are compared after each group of passes, with those the original has after the last block the group stands for. The number in the log is `loop_feature_loss`: 1 means
  all of the original's variation is missed, 0 none.
- `loss_weight` and `decay` are those of [`[teacher]`](training-options.md), which is switched on for you. `loss_weight = 0` switches the teacher off, and the hidden states' loss with it. `[teacher] path` distils from another model of the same architecture.
- `train = 'all'` (the default) trains every weight. `'looped'` trains the looped blocks only and leaves the rest exactly the original's, as the looped Ideogram 4.6 has it [1]. `'lora'`
  trains only the passes' LoRAs and embeddings.

Settings to start from. For Qwen-Image TinyLoop used lr 1e-5, a batch of 32, 10,000 steps, bfloat16, gradient clipping 1.0, no weight decay and no EMA, on 100,000 images the original had made itself. Pictures of the
original, with the guidance you use it with, are a good dataset here: the point is to keep what the model does.

**Memory.** The run holds the original and the looped model, and for `train = 'all'` the optimizer states of the latter. `pipeline_stages`, `[zero]`, `[fp8_training]`, `activation_checkpointing`
and cached latents and text embeddings work as in any run.

## Is it as good as the original?

- `tools/loop_measure.py --no-search --looped a.safetensors b.safetensors` gives the error of trained models against the original on the same samples, at every noise level, and the time of a forward. The
  config is the training config, whose `[loop]` is not read. Give it an `eval_datasets` entry with pictures the training did not see: they are taken for the probes.
  With `--trial_steps` it trains the `--tables` it is given too, in `compared_trials/`, beside the `trials/` of a search in the same `--out`.
- `[[preview.sample]]` prompts in the training config draw the same pictures during the run. Draw them once with the original (a run with `max_steps = 1` and `before_first_step = true`) and compare.
- The eval loss (`eval_datasets`) is of the looped model on data, without the teacher: the original's own value is what it should come near.
- Look at small text, hands, counts and long prompts with your own eyes. A small error does not say what is lost.

## Using it: ComfyUI and other programs

ComfyUI does not know loops. **Its own Load Diffusion Model takes the file with no more than warnings in the log** (`unet missing`, `unet unexpected`) and gives a broken model that draws noise. Copy or link the folder `tools/comfyui_looped` into `ComfyUI/custom_nodes`, put `model.safetensors` into `models/diffusion_models`, and use

- **Load Looped Diffusion Model** in place of Load Diffusion Model. Everything after it stays as it is. `memory = 'looped'` holds each shared matrix once, `'expanded'` gives every pass its
  own: as much memory as an ordinary model of so many blocks, and every other LoRA node works.
- **Load LoRA (Looped Model)** for LoRA, LoHa and LoKr files, trained on the looped model or on the original. ComfyUI's ordinary LoRA loader cannot give each pass its own part of a LoRA and must not be used with `'looped'`.
  DoRA, GLoRA, OFT and BOFT need `memory = 'expanded'`; the node says so. For SD3 use this node with `'expanded'` too: ComfyUI's loader swaps scale and shift of the wrong block when the number of blocks is not the original's.
  The log names the parts of a file that found no place in the model.

With too little VRAM ComfyUI leaves matrices in RAM and copies a shared one to the GPU for every pass: the result is the same, and slower.

Beers and Iris-3B are not in ComfyUI: `tools/beers_inference.py --looped model.safetensors` draws with a looped Beers, and for Iris

```bash
python tools/loop_expand.py --looped /data/runs/x/epoch10/model.safetensors --out /data/models/iris_expanded
```

writes an ordinary Iris with a block per pass, by the `config.yaml` the run saved beside the file (`--config` names another). It does so for any model whose passes have no pass embedding (`rank` above 0, `pass_embedding = false`, or a modulation table), for programs
that count the blocks of a file. Chroma and HiDream are the exception: their blocks read the condition by their number, so the tool refuses them unless as many blocks run as the original has, each in the
place it stands for. The result is as large as a model of that many blocks.

## Going on from a looped model

`path` names the looped model, `[model]` stays the **original** it was made from:

```toml
[loop]
path = '/data/runs/x/epoch10/model.safetensors'

[adapter]
type = 'lora'
rank = 32
```

The plan is read from the file. Without `[adapter]` this is a full fine-tune, and the result is a looped model again. `[turbo]` and `[rl]` work the same way; the teacher of `dmd` and `piflow` is the looped model as the run starts from it. A `[teacher]` is off unless the config has one, and then it is the original, or the model of its `path`; its `merge_adapters` go into that one.
An adapter has weights of its own for every pass, as if it were an ordinary model of that many blocks. A pass's own LoRA (`rank`) belongs to the model and stays frozen under an adapter.
DoRA and OPLoRA work with the matrix a pass computes with, its LoRA included.

A run writes `loop_plan.json` beside its adapters. It says which model they are of: `init_from_existing` refuses an adapter of another plan, and takes one without the file for an adapter of the **original**
and gives every pass the part of the block it stands for (the log says so). `merge_adapters` refuses adapters of a looped model, as it merges into the original.
[examples/loop/lora_on_looped.toml](../examples/loop/lora_on_looped.toml) is a whole config.

## All settings

| key | default | |
|---|---|---|
| `segments` | needed | `[{blocks, times, rank, order, stack}, ...]`: which kept blocks run how often. `rank` and `order` default to those below |
| `keep` | all | the original's blocks that stay: `'0-1, 14-33'`; `{double = '...', single = '...'}` for two kinds |
| `rank` | `0` | rank of the LoRA each pass has; 0: none |
| `order` | `'group'` | `2 3 2 3`, or `'each'`: `2 2 3 3` |
| `pass_embedding` | `true` | a vector per pass where passes share everything; no effect on Wan, LTX, Krea 2 and the main blocks of Iris, whose passes have a modulation table of their own. TinyLoop: FID 2.76 with, 3.33 without on DiT-XL; its Qwen-Image run did without |
| `train` | `'all'` | `'looped'`: only the looped blocks; `'lora'`: only the passes' LoRAs and embeddings. Ignored under `[adapter]` |
| `feature_weight` | `0.1` | weight of the hidden states' loss; 0 switches it off. Without a `[teacher]`, or with its `loss_weight = 0`, there is none |
| `data_weight` | `1.0` | weight of the ordinary loss next to the teacher's |
| `path` | | a looped model to go on from. `segments`, `keep`, `rank`, `order` and `pass_embedding` are then ignored with a warning: the file says them |

## With the other features

| | |
|---|---|
| several GPUs and nodes, `pipeline_stages`, `[zero]` 2 and 3 | work. A block whose passes lie on two stages is on both, and they are kept equal |
| `partition_method = 'memory'` | counts a shared weight once per stage |
| `[fp8_training]` | works; `cache_frozen_weights` keeps one copy of a shared weight |
| `transformer_dtype` / `diffusion_model_dtype = 'float8'` | for an `[adapter]` run with `path`, where the model is frozen; ignored with a warning in a run that trains it |
| activation checkpointing | works. With `[zero]`, `'unsloth'` and the reentrant checkpoint are replaced by the ordinary one, with a warning |
| EMA, eval, previews, resuming, `save_every_*`, `save_on_sigterm`, `--nan_check` | work. A checkpoint resumes only with the plan it was made with |
| cached or on-the-fly latents and text embeddings | work |
| `[adapter]`, `[rl]`, `[turbo]` in a run that **makes** a looped model | ignored with a warning: loop first, then a second run with `path` |
| `[model] merge_adapters` | merged into the original before it is looped; ignored with `path` |
| `blocks_to_swap`, `[optimizer] gradient_release` | ignored with a warning: a weight is still needed after its first pass |
| `[turbo]` of Iris-3B without a `method` | its own trainers; `[loop]` is ignored with a warning |
| a looped file as `[model]` or `[teacher]` weights | refused: it belongs in `[loop] path` |

## Notes on some models

- **SD3**: the last block is built differently and stays the last. It cannot be in a segment.
- **Chroma, HiDream**: a block's place decides its row in the modulation table, or its layer of the text encoder. A pass with a LoRA has those of the block it stands for; a pass without one those of its own block, as it is that block again.
- **Beers**: the pass embedding is added to the hidden states, as its blocks take no timestep. In **Flux 2** and **Chroma** it goes on the finished shifts and scales, elsewhere on what they are computed from. Text rows of Beers
  are learned from the data and the hidden states; the original's text output is no target.
- **Anima with the refiner** and **MOSS-Image with reference images** learn both of their parts from the original.
- **MOSS-Image**: `compile = true` is ignored in a run with a teacher.
- **Iris-3B**: `repa_weight` is ignored in a run with a teacher.

## What the published experiments say

| question | finding |
|---|---|
| Loop or delete? | Looping. DiT-XL/2 with 14 of its 28 blocks: FID 3.73 when each runs once, 2.76 looped, the original 2.27. Qwen-Image with 30 of 60: GenEval 0.663, looped 0.739, the original 0.870 [2] |
| How many times? | Two is most of it. TinyLoop let the model learn it, with up to four allowed: almost all blocks ran twice, a few three times, none four [2] |
| All loops in one place? | The first five blocks 4 times each: diverged. The last five: FID 4.00, the middle five 3.45, all 14 twice 3.33, learned 2.76 [2] |
| One long loop or several short ones? | Several, split where the original's hidden states change: 67.0 with three segments and both ends kept, 53.6 for one block 10 times [5]. With a high LoRA rank one block can do [1] |
| A LoRA per pass? | On a detector whose blocks loop: 50.1 with rank 32, 49.4 to 49.5 with embeddings or norms per pass [9]. In language models rank 512 with a fitted start: 55.5 points, 51.7 with rank 0 [4] |
| Which start for rank 0? | A copy of one block (51.7) and not the mean (46.7) [4], which is what is done here |

Differences of a few tenths of an FID in [2] may be chance: it gives no repeats. None of these say what will happen with your model. That is what the measuring tool is for.

## Sources

1. [Looped Ideogram 4.6](https://www.tanmaypatil.com/looped-diffusion/) and its code. 9.28B to 6.75B parameters, 18.6 to 13.5 GB. Neither its training nor its error metric is published
2. TinyLoop, [arXiv:2612.10823](https://arxiv.org/abs/2612.10823), Tables 1 to 4, 7 and 9, and its code
3. Distill to Loop, [arXiv:2611.31977](https://arxiv.org/abs/2611.31977): loops whose number of passes can be chosen when sampling, by scaling each pass. Not implemented here, where the number is fixed
4. Relaxed Recursive Transformers, [arXiv:2410.20672](https://arxiv.org/abs/2410.20672), Table G.2: the mean of the blocks and a LoRA from the SVD of the rest
5. LoopDrive, [arXiv:2612.06316](https://arxiv.org/abs/2612.06316)
6. LoopedWAM, [arXiv:2611.25595](https://arxiv.org/abs/2611.25595), on Wan 2.1 1.3B
7. TinyFusion, [arXiv:2412.01199](https://arxiv.org/abs/2412.01199), Table 3
8. LAPTOP-Diff, [arXiv:2404.11098](https://arxiv.org/abs/2404.11098)
9. LoopDVR, [arXiv:2611.32067](https://arxiv.org/abs/2611.32067)
