# Reinforcement learning: the `[rl]` table

Ordinary training shows a model pictures and asks it to copy them. An `[rl]` run lets the model make its own pictures,
scores them, and moves it towards the better ones. It is a last stage, for a model that already works: it sharpens prompt
following, anatomy, text or a look; it does not teach new subjects.

```toml
[rl]
# Everything else has a default: method = 'rdm' with the rewards candor + adversarial, which need no other model to be
# trained or served and no scores from people.
```

It runs with the ordinary trainer and dataset, for every model of `train.py`, text to image, reference images / editing or
both in one run, as an adapter (LoRA, LoKr, DoRA, ...) or a full fine-tune:

```bash
deepspeed --num_gpus=8 train.py --deepspeed --config my_rl.toml
```

**What has been checked and what has not.** The mathematics is tested against each method's definition and on every model's
own noise convention. Whole runs of a tiny random MOSS-Image on CPUs learn a simple reward with `rdm`, `art`, `nft` and
`grpo`, and prefer the dataset's pictures with `spin`; one and several replicas, two pipeline stages, ZeRO-3, LoRA, EMA and
resuming agree. The smoke test below has passed on 8 GPUs of one node: every method, full fine-tune and LoRA, the rewards
`candor`, `adversarial` and `vlm` (a mock endpoint), and a resume. **Nothing has been run with a real model or on several nodes
yet**, nor against a live vLLM or HPSv3 server. Start with the smoke test. Numbers in this file that come from a paper say so.

- [Before a real run: the smoke test](#before-a-real-run-the-smoke-test)
- [Which to choose](#which-to-choose)
- [How a run works](#how-a-run-works)
- [The methods](#the-methods): [rdm](#rdm), [art](#art), [nft](#nft), [grpo](#grpo), [spin](#spin)
- [The rewards](#the-rewards): [candor](#candor), [adversarial](#adversarial), [vlm](#vlm), [tags](#tags),
  [hpsv3 and http](#hpsv3-and-http), [custom](#custom)
- [All settings](#all-settings)
- [Cost](#cost)
- [Reading the log](#reading-the-log)
- [Trouble](#trouble)
- [Datasets](#datasets)
- [With the other features](#with-the-other-features)
- [Example configs](#example-configs)
- [Sources](#sources)

## Before a real run: the smoke test

```bash
python tools/rl_smoke_test.py
```

A tiny model with random weights goes through the real `train.py` on your GPUs. No download, no dataset, a few minutes; it needs
`pip install pytest`. Every
method has to learn: it is trained once to make bright pictures and once to make dark ones, and the two must end up apart. The
rewards, a mock VLM endpoint and a resume are checked too. Then your own model and data, a few steps of each method:

```bash
python tools/rl_smoke_test.py --config my_rl.toml --methods rdm
```

It checks the numbers a first step has to give, tells the time of a rollout and the peak GPU memory, and stops before
anything is saved. As many images are made at once as your `rollout_batch_size` says, so the memory is that of the real run,
but the rollout is a small one: `--full_rollout` uses the config's own size and gives the real time. `--mock_reward` leaves its
rewards out. The first run caches the dataset as well; raise `--timeout` (60 minutes) if that takes longer.

**It seems to stand still?** Every check is a run of its own (more than twenty in all), and each starts one Python process per GPU, which reads
PyTorch, DeepSpeed and ComfyUI from disk again. From a network volume that alone can take minutes. The script says every 30 seconds how
far a run is, and where its log lies. A first look with fewer runs:

```bash
python tools/rl_smoke_test.py --num_gpus 1 --methods rdm --train lora
```

The two runs of a method go at the same time, so there are two processes per GPU: with many GPUs mind the memory (RAM) limit of a pod.

**Several nodes.** Run the smoke test on one of them, then the real config with a small `max_steps` on all. The addresses of
judges and reward servers are used from every node: write one that all can reach, never `127.0.0.1`.

## Which to choose

| you have | use |
|---|---|
| a dataset of good pictures with captions, nothing else | leave `[rl]` empty: `rdm` with `candor` + `adversarial` |
| images that ignore parts of the prompt | add `vlm` |
| references whose character or style gets lost | add `vlm`: it asks about the references by itself |
| booru-style tags | add `tags`, and `vlm` for the prose |
| only prompts, no pictures | `real_images = false`: `candor`, better with `vlm` |
| a dataset clearly better than what the model makes, and no reward you trust | `method = 'spin'` |
| a score of your own (a detector, an OCR, a classifier) | `custom` or `http` |
| a model distilled for guidance or for few steps | not `candor` alone: `vlm` or `adversarial`; not `nft` |

| method | in one line | choose it when |
|---|---|---|
| `rdm` (default) | each image moves towards the better images near it | start here |
| `art` | all images of a prompt move the same way | `rdm` misbehaves; fewer than 8 images per prompt |
| `nft` | trains on fresh noise, against a slowly following copy | video, or very long samplers |
| `grpo` | makes the good images' own random steps more likely | to compare with Flow-GRPO / DanceGRPO results |
| `spin` | real pictures against the model's own, no scores | see above |

The published comparisons disagree about `art` and `nft`: the authors of ART measure 0.968 against 0.849 on GenEval with
FLUX.1-dev, the authors of FlowRDM 0.924 against 0.965 with SD3.5-M over a longer run. In that second table `rdm` has 0.918 on
the latents alone, which is the default here, 0.941 with `features = 'model'`, and 0.967 with a selection of groups that is not
built here. So no published number puts the default ahead. It is the default because it does what `art` does when an image's
neighbours say nothing, and keeps the different good answers to a prompt apart when they do; try `art` too if you can afford
two runs.

## How a run works

1. **Rollout.** For each of `prompts_per_rollout` prompts of the dataset the model makes `images_per_prompt` images in `steps`
   steps, at the size of the prompt's bucket and with its reference images.
2. **Rewards.** Every reward scores every image. Only the differences between the images of *one* prompt count.
3. **Updates.** The model trains on the states those images went through, in `updates_per_rollout` optimizer steps.
4. Again, with the changed model.

Example: the prompt "two cats on a red sofa" gives four images. The judge says 0.9 (two cats, red sofa), 0.8, 0.3 (one cat)
and 0.2 (a blue sofa). Their mean is 0.55, so the first two pull and the last two push. A prompt whose images all get 0.9
teaches nothing, however good they are.

**Several rewards.** Each reward's scores are turned into standard scores inside each prompt (minus the mean, divided by the
standard deviation) before they are added with their `weight`. A weight therefore says how much a reward counts, whatever
units it has. Differences below a reward's `std_floor` are treated as noise: they count less, and the direction of `rdm` and `art` for
such a prompt is shorter. An image one reward could not
score is left to the others; it is never counted as 0.

## The methods

### rdm

FlowRDM. For each image it asks: compared with all images of the prompt, in which direction are the better ones? "Better ones
near me" counts more than "better ones far away", through a Gaussian kernel. The model is then trained by regression to
predict what it predicted during the rollout, plus a small step in that direction.

*Example.* Of 16 portraits the good ones are of two kinds, some looking left and some looking right. `art` would push
everything towards their average; `rdm` pushes each portrait towards the good ones of its own kind.

- **Use it** for any reward and any model. It needs neither random steps in the sampler nor a gradient of the reward.
- **Not** with very few images per prompt: with 2 to 4 it is close to `art`.

| key | default | meaning |
|---|---|---|
| `eta` | 1.0 | size of the step along the direction. Lower it when `drift` grows fast or images break |
| `kernel` | `'gaussian'` | `'linear'` moves all images of a prompt the same way, as `art` does, but with the 8 x 8 view counted as much as the full latents |
| `bandwidth` | 0.5 | width of the kernel, as a share of the usual distance between two images of a prompt, which is measured on the first trained rollout and kept |
| `features` | `'latent'` | `'model'` also compares the images inside the model, in the tokens after a third of its first kind of block. Better in the paper (GenEval 0.941 instead of 0.918 with SD3.5-M) for 1.2 x the time. Not with `pipeline_stages` above 1, block swap or ZeRO-3: it warns and uses the latents. A prompt whose tokens cannot be placed is compared by the latents only |
| `features_weight` | 1.0 | how much that view counts next to the two latent ones |
| `features_layer` | a third | the block to look at, counted from 1 over all kinds |
| `features_sigma` | 0.5 | the noise share at which the model looks at the images |

The latents are always compared twice: as they are, and averaged down to 8 x 8, which sees composition.

### art

DiffusionART. The direction is the covariance between reward and image, one for the whole prompt: "images with a higher score
have more of *this*".

- **Use it** as the plainest method with the fewest settings, with 4 to 8 images per prompt, and for few-step models.
- **Known limit:** images of one prompt can start to look alike, because all are pushed the same way.
- One key: `eta` (1.0), as above.

`rdm` and `art` share a guard: an image stops being trained at a noise level once the model has moved far enough there
and would move further (`kept` in the log is the share still trained). That is what makes two updates per rollout safe.

### nft

DiffusionNFT. The images are made by an older copy of the weights. A finished image gets fresh noise, and the model learns to
predict it a little better than the copy if the image was good, a little worse if it was bad.

- **Use it** when storing the states of the sampler is too much (video), or to compare.
- **Not** for few-step distilled models: the follow-up of the ART authors reports that it hurts them. Not with a
  single reward that is easily fooled.
- One optimizer step per rollout instead of the two of `rdm`, so the images cost twice as much per step.
- It needs a second forward for the copy, and the copy itself in main memory, as float32.

| key | default | meaning |
|---|---|---|
| `beta` | 1.0 | how strongly the model is held near the older copy. Lower (0.1) learns faster and is less stable, higher is slower and safer |
| `old_decay_step` | 0.001 | after update i the copy keeps min(`old_decay_step` x i, `old_decay_max`) of itself |
| `old_decay_max` | 0.5 | higher follows more slowly: more stable, slower |

### grpo

Flow-GRPO / DanceGRPO in their fast form. In a window of two sampler steps each image draws random noise of its own; the
model learns to make the good images' draws more likely. The images of a prompt start from the same noise, so what differs is
what those steps did.

- **Use it** to reproduce GRPO results. It is the most sensitive: 16 images per prompt or more (24 in the paper; 12 and 6
  collapsed there).
- `clip_range` (automatic: 2e-6 at 65536 numbers per latent, larger for smaller images) limits a step's change.
- It is always run without guidance.

### spin

No scores at all. Each picture of the dataset is paired with an image the model made for the same caption; the model learns to
predict the real one better, compared with itself before, and its own one less well.

- **Use it** as a stage after ordinary fine-tuning has stopped improving, with a dataset whose pictures are clearly better
  than the model's and whose captions are right.
- **Not** when the data is no better than the model, for a few hundred pictures of one style (use a plain LoRA), or to gain
  one measurable thing such as counting.
- Its loss starts at 0.693 (ln 2) and falls. Falling to 0 fast means the difference is too easy: lower `beta` or the
  learning rate. Text alignment can go down while looks improve; watch your previews.

| key | default | meaning |
|---|---|---|
| `beta` | 500 for an adapter, 1000 for a full fine-tune | how sharply the pairs are judged |
| `guard` | 0.9 / 0.99 | holds back the push away from the model's own image where that would only make it worse |
| `refresh_every` | 300 | optimizer steps after which the opponent is the current model |

It has its own defaults: 64 prompts per rollout with one image each. `rewards` next to it are ignored with a warning.

## The rewards

`rewards = [...]` names them; a table `[rl.<name>]` holds the settings. Leave `rewards` out for `candor` + `adversarial`
(or `candor` alone with `real_images = false`) plus every reward you wrote a table for. All have:

| key | default | meaning |
|---|---|---|
| `weight` | 1.0 (`adversarial` 0.5) | how much it counts. 0: only in the log, a judge to compare with |
| `applies_to` | `'all'` | `'reference'`: only prompts with reference images; `'no_reference'`: only the others. The reward does no work for the rest |
| `name` | the table's name | its name in the log. Several tables of one kind get a number |
| `std_floor` | by reward | differences inside a prompt below this are noise |

### candor

How much does the caption help the model to explain this image? Noise is added to the finished image, and the model removes it
once with the caption and once without. If the caption makes the guess much better, the image shows what the caption says.

*Example.* A grey wall is easy to denoise with or without "a red car": no difference, score 0. A red car is much easier with
the caption: a high score. Because the difference counts, plain images get no bonus for being easy.

- **Good for** prompt following, composition and written text, without another model in memory. One reward for prose,
  tags and JSON alike, and for references (they stay in both predictions, so what counts is the instruction).
- **Weak for** taste and anatomy, where the model does not know better itself; for models whose guidance is distilled in (a
  warning says so); for models never trained with dropped captions.
- **Cost:** 2 x `probes` x number of `levels` forwards per image, 80 by default: more than the rollout itself.

| key | default | meaning |
|---|---|---|
| `probes` | 8 | noises per level, an even number (each is used with both signs). 4 is noisier and half the price |
| `levels` | `[0.79, 0.71, 0.60, 0.465, 0.28]` | shares of noise to look at |
| `per_level_scale` | true | lets every level count alike |

A cheap setting is `probes = 4, levels = [0.79, 0.71, 0.60]`: 24 forwards. It keeps the levels that carry most of the signal;
nobody has published a training run with it.

### adversarial

How much does an image look like the dataset? A frozen vision network (DINOv2) turns pictures into features, and a small head
learns during the run to tell the dataset's pictures from the model's. Its opinion is the reward. As the model improves the
head keeps learning, so a trick stops working after a while.

*Example.* The model's skin looks like plastic. The head finds that out from the pictures, and images with more natural skin
score higher; nobody had to name the fault.

- **Good for** the look: texture, anatomy, style, artefacts. It needs `real_images`.
- **Weak for** the prompt: a beautiful wrong image scores well. That is why it goes with `candor` or `vlm`.
- **Your dataset is the target**, its faults included: watermarks and JPEG marks are learned too.
- The first two rollouts only train the head (`adversarial_warmup = 1`), and the model does not change. Many different
  prompts per rollout matter more than many images.
- About 0.2 GB on the GPU for `dinov2-base`; the first run downloads it (set `backbone` to a folder on a machine without
  internet).

| key | default | meaning |
|---|---|---|
| `backbone` | `'facebook/dinov2-base'` | also `dinov2` with registers, `dinov3_vit`, `siglip`; an id or a folder |
| `size` | 518 | pictures are scaled to the area of a square with this side; lower is faster and sees less detail |
| `cls_weight`, `patches` | 0.7, 64 | the picture as a whole against its details, and how many places are looked at |
| `head_steps`, `head_batch_size`, `head_lr` | 4, 64, 1e-4 | how much the head learns per rollout |
| `warmup_steps` | 100 | head steps before its scores count |
| `buffer_rollouts` | 4 | rollouts the head remembers |
| `loss` | `'hinge'` | or `'logistic'`, `'pairwise'` |
| `r1` | 0.0 | smooths the head; 0.1 to 1 when `adversarial_accuracy` stays at 1 |
| `hidden`, `dtype`, `feature_batch_size`, `frames`, `offload` | 512, `'auto'`, 16, 4, false | size of the head; precision; pictures per pass; frames of a video; keep it in main memory between rollouts |

### vlm

A vision-language model looks at each image and answers yes/no questions made from the caption. The score is how sure it is of
"yes". **It is off unless you add it.**

*Example.* "1girl, red hair, holding a sign that says OPEN" becomes: exactly one girl? red hair? does the sign say "OPEN"?
With reference images: is it the same character, is it the same style? For those prompts the score is the geometric mean of
the two halves, so that copying the reference while ignoring the request does not pay.

Captions may be tags, prose, `Special:`-style lines or JSON (MOSS, Ideogram), mixed in one dataset. Tags one cannot see
(quality, year, artist, rating), watermarks and signatures, bad hands and the like, and negative prompts are not asked about.

**1. Endpoints**, any OpenAI-compatible server. vLLM wants a Python environment of its own:

```bash
CUDA_VISIBLE_DEVICES=7 vllm serve Qwen/Qwen3-VL-8B-Instruct --port 8000 --max-model-len 16384 --limit-mm-per-prompt '{"image": 11}'
```

```toml
[rl]
rewards = ['candor', 'adversarial', 'vlm']

# Several endpoints in one table are copies of one model: they share the work.
[[rl.vlm]]
model = 'Qwen/Qwen3-VL-8B-Instruct'
endpoints = ['http://10.0.0.5:8000/v1', 'http://10.0.0.5:8001/v1']
weight = 1.0

# Another table is another judge with a weight of its own.
[[rl.vlm]]
model = 'Qwen/Qwen3.6-27B'
endpoints = ['http://10.0.0.6:8000/v1']
weight = 0.5
```

`--limit-mm-per-prompt` is the number of pictures in one question: the references plus the image, or for a video its `frames` plus the references (4 frames and 2 references: 6). Set it to the largest a prompt of your dataset needs. Every endpoint is asked a
test question at the start, and the run waits up to `wait_minutes` for one that is still loading its model. It starts as soon as
one answers: the others join when they are up, and one that serves another model or refuses the question is left out with a
warning. During the run a dead endpoint's work goes to the others; when all are dead the run waits `wait_minutes` and then stops
with an error. An image that got no answer is left out.

**2. On the training GPUs**, one copy per replica (about 18 GB for an 8B model in bfloat16):

```toml
[[rl.vlm]]
path = '/models/Qwen3-VL-8B-Instruct'
```

On eight GPUs with memory to spare `path` is simplest. If the model needs all of the memory, give one GPU to vLLM and train on
seven.

The settings of the answer are the same for both ways:

| key | default | meaning |
|---|---|---|
| `thinking` | false | let the judge reason first. Much slower (hundreds of words per question instead of one) and sometimes more right |
| `thinking_effort` | `''` | `'low'`, `'medium'`, `'high'`: sent as `reasoning_effort` |
| `max_tokens` | 2048 with thinking | most tokens of an answer; without thinking it is one word |
| `temperature`, `top_p`, `seed` | 0.0, off, off | sampling of the reasoning |
| `extra_body` | `{}` | anything else for the server, e.g. `{top_k = 20, chat_template_kwargs = {enable_thinking = true}}`; with `path`: `chat_template_kwargs`, `top_k`, `min_p`, `repetition_penalty` |

Without `thinking`, the settings of the reasoning are ignored with a warning: the answer is read from the probabilities of
"yes" and "no", which needs no sampling and gives finer scores.

| key | default | meaning |
|---|---|---|
| `endpoints` | `[]` | addresses that serve the same model; exactly one of `endpoints` and `path` is needed |
| `model` | the served one | its name there, when a server has several |
| `path` | `''` | an id or a folder: the judge runs on the training GPUs |
| `questions` | `'auto'` | `'caption'`: one question about the whole caption. A list: your own, `{caption}` is filled in |
| `reference_questions` | true | false: none. A list: your own |
| `max_questions` | 8 | most questions per image. Those about the references are always asked and count; a longer caption gets another selection every rollout |
| `score` | `'prob'` | `'logit'` spreads out the scores of a judge that is nearly always sure |
| `max_side`, `frames` | 1024, 4 | size of the pictures shown; frames of a video |
| `api_key_env` | `''` | the *name* of the environment variable with the key |
| `timeout`, `max_retries`, `max_concurrent`, `wait_minutes` | 60 (600 with thinking), 4, 32 per replica, 10 | endpoints only. Keep `wait_minutes` below the timeout of the process group |
| `max_failure_ratio` | 0.1 | more unanswered images than this, over the last five rollouts, stop the run. A single prompt never does |
| `batch_size`, `dtype`, `offload` | 4, `'bfloat16'`, false | `path` only |

Before a long run let the judge score twenty of your real pictures with their own captions and with each other's. If the two
means are not clearly apart, this judge cannot teach what you want. With a public API your prompts and pictures leave
your machines.

### tags

A tagger looks at the image, and the score is how sure it is of the caption's tags. For booru-style captions; tags it does not
know and prose are left out, and an image with fewer than `min_tags` known tags gets no score. Needs `pip install -U timm`
(1.0.16 or newer).

| key | default | meaning |
|---|---|---|
| `path` | `'SmilingWolf/wd-eva02-large-tagger-v3'` | an id or a folder |
| `min_tags` | 2 | known tags a caption must have |
| `extra_tags_penalty` | 0.0 | above 0: points off for tags the caption does not have. Captions are never complete, so keep it small |
| `batch_size`, `dtype`, `frames` | 16, `'float32'`, 3 | |

### hpsv3 and http

Scores from a server of its own. HPSv3 (human preference), EditReward and EditScore (editing: was the instruction followed,
was the rest kept) need other package versions than the trainer, so `tools/reward_server.py` runs in *their* environment, on a GPU
of its own (the trainer does not give back the memory it has used once):

```bash
CUDA_VISIBLE_DEVICES=7 python tools/reward_server.py --backend hpsv3 --port 9000
```

```toml
[rl.hpsv3]
endpoints = ['http://127.0.0.1:9000']
weight = 0.5

[[rl.http]]
name = 'edit'
endpoints = ['http://127.0.0.1:9001']
applies_to = 'reference'
```

`endpoints` lists copies of one reward, which share the work. `batch_size` (8), `max_side` (1024), `frames` (4), `timeout` (600
seconds, the wait in the server's queue included), `max_retries` (4), `max_concurrent` (2 per replica: such a server scores one
batch after the other), `max_failure_ratio` (0.1) and `wait_minutes` (10) are as for `vlm`. The protocol is at the top of the
script; your own server only has to speak it. `127.0.0.1` is right on one node only. A preference model alone is easily fooled
(saturated colours, one face): add a reward that knows the prompt.

### custom

A Python function of yours, run in the training process:

```python
def score(images, captions, references, scale=1.0):
    """images: uint8 arrays [H, W, 3], or [F, H, W, 3] for a video. references: a list of pictures for each image."""
    return [scale * image.std() for image in images]      # one number, or None, per image
```

```toml
[[rl.custom]]
name = 'contrast'
function = '/path/my_reward.py:score'      # or 'package.module:name'
options = {scale = 2.0}
```

`function` is the file or module and the name in it, `options` its keyword arguments. A class is made once with `options` and then
called with the three lists: load a model in its `__init__`.

## All settings

`[rl]`, for every method:

| key | default | meaning and advice |
|---|---|---|
| `method` | `'rdm'` | |
| `rewards` | see above | |
| `real_images` | true | false: the dataset's pictures are only there for their sizes (see [Datasets](#datasets)) |
| `prompts_per_rollout` | 32 (`spin` 64) | over all GPUs of all nodes. At least 16 *per optimizer step*: one prompt's direction is mostly noise, which only many prompts average out. `rdm` gives each update its own half of the prompts, the others half of the images |
| `images_per_prompt` | 16 (`spin` 1) | fewer than 8 makes the comparison inside a prompt noisy |
| `updates_per_rollout` | `rdm`, `art` 2; others 1 | |
| `train_steps` | `'all'`; `nft`, `spin` 4; `grpo` 2 | noise levels each image is trained at |
| `steps` | 10, or fewer if the model's own setting is | sampler steps. Too few and the rewards judge blur |
| `cfg` | 1.0 | guidance while making the images; above 1 doubles their price. 1 teaches the model to do without; the prediction with the caption is what is trained |
| `guidance` | the model's own | the guidance number a distilled model takes as an input. `[model] guidance` is not used |
| `shift` | the model's own | shift of the sampler's schedule |
| `rollout_batch_size` | 4 | images made at once on a GPU. Raise it until the memory is used: it changes nothing but the speed |
| `kl_beta` | `rdm`, `art` 0.001; others 0 | holds the model near where it started. 0 saves a forward per trained state and a copy of the weights; raise it when quality falls while the reward climbs |
| `seed` | 0 | |
| `save_samples_every` | 10 | rollouts between saved samples (0: none), best to worst, with their scores, in `<run>/rl_samples/` |
| `save_samples_prompts` | 4 | prompts of a saved rollout |

From the rest of the config: **resolution** is the dataset's (512 is a good start: the papers train there, and it is four
times cheaper than 1024). **Learning rate:** 1e-4 to 3e-4 for an adapter, 1e-5 for a full fine-tune with `rdm`, `art` and
`nft`; 1e-4 / 1e-5 with `grpo`; 5e-6 / 1e-6 with `spin`. `warmup_steps = 0` to 20. **`micro_batch_size_per_gpu`** is the
rows of one backward; `gradient_accumulation_steps` follows from the rollout and is ignored. An epoch is as many steps as it
takes to use each prompt once; `max_steps` of 300 to 1000 is a usual run.

## Cost

Forwards of the model per image, with the defaults and S = `steps` = 10:

| | rollout | reward `candor` | labels | training (forward + backward) |
|---|---|---|---|---|
| `rdm`, `art` | 10 (20 with `cfg`) | 80, or 24 with the cheap setting | 10 with `kl_beta` | 10 |
| `nft` | 10 | 80 / 24 | 4 | 4 |
| `grpo` | 10 | 80 / 24 | 0 | 2 |
| `spin` | 10 | - | 8 | 8 |

So `candor` is the largest part of a run that uses it. Example, 32 prompts x 16 images on 8 GPUs with the cheap setting:
64 images per GPU, 64 x (10 + 24 + 10) = 2816 forwards and 640 forward + backward passes for two optimizer steps.

Memory on the GPU: that of ordinary training with the same `micro_batch_size_per_gpu`, plus the VAE and the rewards' models.
The rollout holds no gradients and swaps blocks as the training does. In main memory: the states of the images (float32,
`steps` x images x latent size x 3; for 64 images of a 128 x 32 x 32 latent about 1 GB per GPU) and, for `nft`, `spin` and
`kl_beta`, a copy of the trained weights on the first replica.

## Reading the log

All under `rl/` in TensorBoard and wandb.

| number | healthy | what it means otherwise |
|---|---|---|
| `<reward>_mean`, `candor_raw` | rises over dozens of rollouts; single ones jump, as the prompts differ | flat after 100 updates: see Trouble |
| `drift` | `rdm`, `art`, `grpo`: about 0 on the first update of a rollout | how far the prediction has moved from the rollout's. bf16 rounding alone gives up to about 0.02; clearly more than on the same run's other first updates, or more than on second updates, is a bug: tell us. `nft`, `spin`: the distance to the older copy, about 0 only at the very first step (`spin`: also after a refresh) |
| `kl` | below 1e-4 | the same in units of the sampler's noise |
| `kept` | above 0.5 | share still trained. Near 0: the learning rate is too high |
| `unscored` | 0 | share of images without any score |
| `distance_spread_<view>` | above 0.03 | below, all images are equally far apart and `rdm` is close to `art` |
| `ratio_change` | below the clip range | `grpo` only: how much the likelihood moved |
| `won` | 0 at the first step and after a refresh, then above 0.5 and rising | `spin`: pairs in which the real picture is favoured |
| `adversarial_accuracy` (prompts the head never trained on), `adversarial_accuracy_train` | 0.6 to 0.9 | at 1 the head has won and says nothing useful; 0.5: it learned nothing |
| `<vlm>_p_yes` | rises slowly | above 0.98 it is saturated: harder questions or `score = 'logit'` |
| `<vlm>_yes_no_mass` | above 0.95 | near 0.5: the judge does not answer yes or no |
| `<vlm>_no_difference` | below 0.3 | near 1: the images of a prompt all get the same answer |
| `<vlm>_failures`, `<other>_failed` | 0 | the server's log says why |
| `rollout_seconds` | | time of a rollout with its rewards |

**The reward going up is not success.** It says that the model pleases the reward. Look at `rl_samples/` and at `[preview]`
pictures with fixed prompts, and keep one judge out of the training to compare with.

## Trouble

| you see | likely | do |
|---|---|---|
| reward rises, pictures get worse (one face, burnt colours, no background) | the reward is being fooled | stop earlier; add a second kind of reward; lower the weight; raise `kl_beta` to 0.003 or 0.01 |
| reward flat | the images of a prompt get the same score, or the learning rate is too low | look at the scores in `rl_samples/*/prompts.txt`; other questions; more images; 2 x the learning rate |
| images become noisy or striped | too large steps | half the learning rate, or `eta = 0.5` |
| the images of a prompt become alike | the known limit of `art`; too long a run | `rdm`; fewer steps; `adversarial` with a lower weight |
| good with guidance before, worse now | the model learned to do without | sample with `cfg` 1 to 2, or roll out with your `cfg` |
| out of memory in the rollout | | `rollout_batch_size`, then `[rl.vlm] offload = true` |
| out of memory in training | | `micro_batch_size_per_gpu` |
| "an optimizer step sees N different prompts" | the rollout is small | `prompts_per_rollout` |

## Datasets

The ordinary dataset config. Captions, tags dropped at random, buckets, reference images (`control_path`), caching or
encoding on the fly all work as in training. `caption_dropout_rate` is ignored with a warning.
Mixed text-to-image and reference folders train in one run; `num_repeats` and the number of files decide how often each comes
up. Conversation datasets are refused.

For **prompts without pictures** the trainer still needs a picture per prompt, for its size. A tool writes blank ones:

```bash
python tools/prompts_to_dataset.py prompts.txt /data/prompts --sizes 512x512 448x576 576x448
```

Set `real_images = false`. Video models are scored on `frames` frames of each clip; rollouts of clips are expensive.

With MOSS-Image, MiniMax-H3-Image and P-H3-Image and cached text, `[rl]` also caches the empty caption together with the
reference pictures, which `candor` and `cfg` compare with: the text cache of reference folders is made anew once.

The clips of MiniMax-H3 are made and trained without sound; a warning says so.

## With the other features

Works as in ordinary training: adapters and full fine-tuning, `[fp8_training]`, activation checkpointing, block swap,
learning rates per component, `[zero]` 2 and 3, `pipeline_stages`, several GPUs and nodes, EMA, `[preview]`, evaluation,
saving, resuming.

**Resuming.** A checkpoint in the middle of a rollout, after a SIGTERM too, makes that rollout again with the same prompts. A
SIGTERM is noticed while images are made and judged, except inside one long call of a `custom` function. Settings may change at a
resume; with another `method` its counts and its older copy start afresh. To put `[rl]` after ordinary training, either start a
new run from the saved model (`init_from_existing` for an adapter), or add the table and `--resume_from_checkpoint`: `kl_beta`
then holds on to the weights of that checkpoint. While the `adversarial` head warms up, rollouts use up prompts without a step.
`save_every_n_examples` and `eval_every_n_examples` count images trained, and one step trains many: smaller values act once per
step.

**Wan 2.2.** Each of the two experts trains in its own range of noise, `[model] min_t` and `max_t`: only the steps of the sampler
inside it are trained, and `candor` looks at levels inside it. The images are made by the expert alone, over the whole schedule.

**MiniMax-H3** with `[model] cfg` above 1 trains the prediction that this guidance is put on afterwards, so images made without
it are weaker than the ones you will see. A warning names the `[rl] cfg` that puts it back, at twice the forwards.

Ignored with a warning: `[teacher]`, `[model.stream_loss]`, `gradient_accumulation_steps`, `image_micro_batch_size_per_gpu`,
`[optimizer] gradient_release`, adapter dropout, masks, the settings of the ordinary loss (Huber, weighting by noise level,
`repa_weight`, ...), `[model] guidance`, and `[model]` settings about noise levels (an image is trained at the levels it was made at).

For a few-step model train with `[rl]` first and distil what comes out with `[turbo]` ([turbo.md](turbo.md)), for any model. An Iris-3B
config whose `[turbo]` has no `method` uses the Iris Turbo trainer ([iris_turbo.md](iris_turbo.md)).

## Example configs

- [`examples/rl/rl_lora.toml`](../examples/rl/rl_lora.toml): a LoRA for any model, with the defaults.
- [`examples/rl/rl_prompts_only.toml`](../examples/rl/rl_prompts_only.toml): prompts without pictures and a VLM judge.
- [`examples/rl/rl_spin.toml`](../examples/rl/rl_spin.toml): no scores.
- [`examples/moss_image/moss_image_rl_full_8xb200.toml`](../examples/moss_image/moss_image_rl_full_8xb200.toml): MOSS-Image, a full
  fine-tune on text to image and references.
- [`examples/moss_image/moss_image_rl_lora.toml`](../examples/moss_image/moss_image_rl_lora.toml): the same as a LoRA.

## Sources

rdm: FlowRDM ([2612.16508](https://arxiv.org/abs/2612.16508)). art: DiffusionART ([2610.12572](https://arxiv.org/abs/2610.12572))
and its follow-up ([2612.26994](https://arxiv.org/abs/2612.26994)). nft: DiffusionNFT
([2509.16117](https://arxiv.org/abs/2509.16117)). grpo: Flow-GRPO ([2505.05470](https://arxiv.org/abs/2505.05470)), DanceGRPO
([2505.07818](https://arxiv.org/abs/2505.07818)), MixGRPO ([2507.21802](https://arxiv.org/abs/2507.21802)), GRPO-Guard
([2510.22319](https://arxiv.org/abs/2510.22319)). candor: CANDOR ([2611.25457](https://arxiv.org/abs/2611.25457)). spin: SPIN-Diffusion
([2402.10210](https://arxiv.org/abs/2402.10210)), with the guard of SDPO ([2511.03317](https://arxiv.org/abs/2511.03317)). adversarial:
Adv-GRPO ([2511.20256](https://arxiv.org/abs/2511.20256)). The code here is written anew for models of any noise convention; it
differs from the papers where this file gives other defaults.
