"""The adversarial reward: what the head sees, how it learns, that replicas agree, and that a resumed run goes on exactly."""

import io
import math
import threading

import pytest
import torch
import torch.nn.functional as F

from utils import common
from utils.rl.rewards import RolloutBatch, RunContext, reward_class
from utils.rl.rewards import adversarial
from utils.rl.rewards.adversarial import Adversarial
from utils.rl.rewards.base import fill_table

NAME = 'adversarial'
PATCH = 14


@pytest.fixture(scope='module', autouse=True)
def one_thread():
    """These networks are too small to share out, and waiting for busy cores makes the file many times slower."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.fixture(scope='module')
def folders(tmp_path_factory):
    """Tiny random backbones, saved the way the Hub has them."""
    import transformers

    common_keys = dict(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, image_size=56, patch_size=PATCH)
    models = {
        'dinov2': (transformers.Dinov2Model, transformers.Dinov2Config(**common_keys)),
        'registers': (transformers.Dinov2WithRegistersModel,
                      transformers.Dinov2WithRegistersConfig(**common_keys, num_register_tokens=3)),
        'dinov3': (transformers.DINOv3ViTModel,
                   transformers.DINOv3ViTConfig(**common_keys, intermediate_size=64, num_register_tokens=4)),
        'siglip': (transformers.SiglipVisionModel,
                   transformers.SiglipVisionConfig(**common_keys, intermediate_size=64)),
        'clip': (transformers.CLIPVisionModel, transformers.CLIPVisionConfig(**common_keys, intermediate_size=64)),
    }
    out = {}
    for name, (cls, config) in models.items():
        torch.manual_seed(1)
        model = cls(config)
        if name == 'dinov2':
            # A random network hardly tells pictures apart: let more of the pixels through.
            model.embeddings.patch_embeddings.projection.weight.data *= 20
        out[name] = str(tmp_path_factory.mktemp(name))
        model.save_pretrained(out[name])
    return out


class Replica(RunContext):
    """A replica of several in one process, each in a thread: all_reduce waits for the others and adds up."""

    def __init__(self, rank, world):
        super().__init__(device=torch.device('cpu'), rank=rank, world_size=world.size, seed=7)
        self.world = world

    def all_reduce(self, tensor):
        return self.world.add_up(self.rank, tensor)


class World:
    def __init__(self, size):
        self.size = size
        self.barrier = threading.Barrier(size, timeout=60)
        self.tensors = [None] * size
        self.calls = [0] * size

    def add_up(self, rank, tensor):
        self.calls[rank] += 1
        self.tensors[rank] = tensor.detach().clone()
        self.barrier.wait()
        assert len({(t.shape, t.dtype) for t in self.tensors}) == 1, 'the replicas reduce different things'
        total = torch.stack(self.tensors).sum(0)
        self.barrier.wait()
        tensor.copy_(total)
        return tensor

    def run(self, function):
        """function(context) on every replica at once; their results."""
        results, errors = [None] * self.size, []

        def work(rank):
            try:
                results[rank] = function(Replica(rank, self))
            except BaseException as error:
                errors.append(error)
                self.barrier.abort()

        threads = [threading.Thread(target=work, args=(rank,)) for rank in range(self.size)]
        [thread.start() for thread in threads]
        [thread.join() for thread in threads]
        if errors:
            raise errors[0]
        return results


def table(folders, **keys):
    return fill_table(NAME, {'backbone': folders['dinov2'], 'size': 56, 'patches': 8, 'hidden': 32, **keys},
                      Adversarial.defaults)


def make(folders, context=None, **keys):
    reward = Adversarial(table(folders, **keys), NAME)
    context = context or RunContext(device=torch.device('cpu'), seed=7)
    reward.prepare(context)
    reward.join(context)
    return reward


def picture(seed, bright=False, size=(40, 56), frames=1):
    """Noise around a grey level: the dataset's pictures are bright, the model's dark."""
    noise = torch.randint(0, 100, (frames, *size, 3), generator=torch.Generator().manual_seed(seed))
    return (noise + (150 if bright else 0)).to(torch.uint8)


def rollout(number, prompts, images=4, real=True, size=(40, 56), frames=1):
    """A batch of `prompts` (a list of captions). Pictures depend on the caption and the rollout only."""
    out, captions, groups, reals = [], [], [], []
    for index, caption in enumerate(prompts):
        base = adversarial._digest(caption, number) % 10**6
        for image in range(images):
            out.append(picture(base + image, size=size, frames=frames))
            captions.append(caption)
            groups.append(index)
        has = real if isinstance(real, bool) else real[index]
        reals.append(picture(base + 1000, bright=True, size=size, frames=frames) if has else None)
    return RolloutBatch(images=out, captions=captions, groups=torch.tensor(groups, dtype=torch.int64),
                        references=[[] for _ in out], real=reals, rollout=number)


def prompts_of(kind, count, seed=7, start=0):
    """Captions the reward keeps from the head ('held') or trains it on ('trained')."""
    out = []
    while len(out) < count:
        caption = f'prompt {start}'
        if (adversarial._digest(seed, caption) % adversarial.HELD_OUT == 0) == (kind == 'held'):
            out.append(caption)
        start += 1
    return out


def turn(reward, batch):
    scores = reward.score(batch)
    reward.learn(batch)
    return scores


def test_is_registered_and_wants_real_pictures():
    assert reward_class('adversarial') is Adversarial
    assert Adversarial.needs_real_images
    assert fill_table(NAME, {}, Adversarial.defaults)['weight'] == 0.5


@pytest.mark.parametrize('key, value', [
    ('backbone', ''), ('backbone', 3), ('size', 8), ('size', 518.0), ('dtype', 'int8'), ('feature_batch_size', 0),
    ('frames', 0), ('offload', 'yes'), ('patches', 0), ('cls_weight', 1.2), ('cls_weight', -0.1), ('hidden', 0),
    ('loss', 'wgan'), ('head_lr', 0), ('head_lr', float('nan')), ('head_steps', 0), ('head_steps', True),
    ('head_batch_size', 0), ('warmup_steps', -1), ('buffer_rollouts', 0), ('r1', -1e-5), ('std_floor', 0),
    ('weight', -1), ('applies_to', 'some')])
def test_bad_values_are_refused(key, value):
    with pytest.raises(ValueError, match=key) as error:
        Adversarial(fill_table(NAME, {key: value}, Adversarial.defaults), NAME)
    assert repr(value) in str(error.value)


def test_bounds_are_allowed():
    for keys in ({'cls_weight': 0}, {'cls_weight': 1}, {'warmup_steps': 0}, {'r1': 0}, {'head_steps': 1}):
        Adversarial(fill_table(NAME, keys, Adversarial.defaults), NAME)


def test_patches_without_weight_are_ignored(folders, capsys):
    reward = make(folders, cls_weight=1, patches=16)
    assert 'patches does nothing' in capsys.readouterr().out
    batch = rollout(0, prompts_of('trained', 2))
    scores = turn(reward, batch)
    assert reward.buffer[0]['images'].shape[1] == 1 and scores.isfinite().all()
    common._warned.clear()
    Adversarial(table(folders, cls_weight=1, patches=64), NAME)
    assert 'patches' not in capsys.readouterr().out


def test_unknown_and_unusable_backbones(folders):
    with pytest.raises(RuntimeError, match='clip.*dinov2'):
        make(folders, backbone=folders['clip'])
    with pytest.raises(RuntimeError, match='/no/such/folder'):
        make(folders, backbone='/no/such/folder')


def test_offload_on_a_cpu_is_ignored(folders, capsys):
    assert not make(folders, offload=True).offload
    assert 'offload does nothing' in capsys.readouterr().out


def test_offload_brings_the_backbone_back_and_away(folders, monkeypatch):
    reward = make(folders)
    reward.offload = True
    events = []
    monkeypatch.setattr(reward.backbone, 'to', lambda device: events.append(str(device)))
    features = reward._backbone_features
    monkeypatch.setattr(reward, '_backbone_features', lambda *a: events.append('run') or features(*a))
    reward.score(rollout(0, ['a'], images=2))
    assert events == ['cpu', 'run', 'cpu']


@pytest.mark.parametrize('size', [(1024, 1024), (832, 1216), (40, 56), (300, 1200)])
def test_pictures_are_looked_at_in_their_own_shape(size):
    reward = Adversarial(fill_table(NAME, {}, Adversarial.defaults), NAME)
    reward.patch = PATCH
    height, width = reward._sides(*size)
    assert height % PATCH == width % PATCH == 0
    assert height * width == pytest.approx(518**2, rel=0.05)
    assert height / width == pytest.approx(size[0] / size[1], rel=0.06)
    assert size != (1024, 1024) or (height, width) == (518, 518)


def expected_tokens(folder, image, sides, has_cls=True, registers=0, mean=None, std=None):
    """The features of one frame, worked out the plain way."""
    import transformers

    mean = torch.tensor(mean or (0.485, 0.456, 0.406)).view(3, 1, 1)
    std = torch.tensor(std or (0.229, 0.224, 0.225)).view(3, 1, 1)
    pixels = image.permute(2, 0, 1)[None].float() / 255
    pixels = F.interpolate(pixels, size=sides, mode='bicubic', antialias=True).clamp(0, 1)
    model = transformers.AutoModel.from_pretrained(folder).eval()
    with torch.no_grad():
        if has_cls:
            hidden = model((pixels - mean) / std).last_hidden_state[0]
            return hidden[0], hidden[1 + registers:]
        out = model((pixels - mean) / std, interpolate_pos_encoding=True)
        return out.pooler_output[0], out.last_hidden_state[0]


def scaled(token):
    return token / token.norm() * math.sqrt(len(token))


@pytest.mark.parametrize('name, has_cls, registers, mean', [
    ('dinov2', True, 0, None), ('registers', True, 3, None), ('dinov3', True, 4, None), ('siglip', False, 0, (0.5,) * 3)])
def test_the_head_sees_the_features_of_the_picture(folders, name, has_cls, registers, mean):
    reward = make(folders, backbone=folders[name], patches=12, dtype='float32')
    # Black and white: resizing overshoots both.
    image = (picture(3, size=(80, 120)) > 50).to(torch.uint8) * 255
    sides = reward._sides(80, 120)
    assert sides == (42, 70)
    tokens = reward._tokens([image], ['a'], 0)[0].float()
    whole, patches = expected_tokens(folders[name], image[0], sides, has_cls, registers, mean, mean)
    assert len(patches) == 15
    assert torch.allclose(tokens[0], scaled(whole), atol=5e-3)
    _, places = reward._choose('a', 0, 1, 15)
    assert len(set(places.tolist())) == 12
    for token, place in zip(tokens[1:], places):
        assert torch.allclose(token, scaled(patches[place]), atol=5e-3)


def test_a_video_is_the_mean_of_frames_and_patches_from_all_of_them(folders):
    reward = make(folders, patches=40, frames=3, dtype='float32')
    video = torch.cat([picture(seed, size=(56, 56)) for seed in range(6)])
    tokens = reward._tokens([video, picture(9, size=(56, 56))], ['a', 'a'], 0).float()
    frames, places = reward._choose('a', 0, 6, 16)
    assert len(frames) == 3 and frames == sorted(frames)
    assert set((places // 16).tolist()) == {0, 1, 2} and places.max() < 48
    parts = [expected_tokens(folders['dinov2'], video[frame], (56, 56)) for frame in frames]
    assert torch.allclose(tokens[0, 0], scaled(torch.stack([whole for whole, _ in parts]).mean(0)), atol=5e-3)
    for token, place in zip(tokens[0, 1:], places.tolist()):
        assert torch.allclose(token, scaled(parts[place // 16][1][place % 16]), atol=5e-3)
    # 40 patches of the 16 a picture has: some are taken twice, none is missing.
    assert (tokens[1].norm(dim=-1) - math.sqrt(32)).abs().max() < 1e-2


def test_batches_and_mixed_sizes_do_not_change_the_features(folders):
    images = [picture(seed, size=size) for seed, size in enumerate([(40, 56), (56, 40), (40, 56), (28, 28), (56, 40)])]
    together = make(folders, feature_batch_size=2)._tokens(images, list('abcde'), 1)
    reward = make(folders, feature_batch_size=1)
    alone = torch.cat([reward._tokens([image], [name], 1) for image, name in zip(images, 'abcde')])
    assert torch.allclose(together.float(), alone.float(), atol=1e-2)


def test_places_are_shared_by_a_prompt_and_new_in_each_rollout(folders):
    reward = make(folders)
    assert torch.equal(reward._choose('a', 0, 1, 500)[1], reward._choose('a', 0, 1, 500)[1])
    assert not torch.equal(reward._choose('a', 0, 1, 500)[1], reward._choose('a', 1, 1, 500)[1])
    assert not torch.equal(reward._choose('a', 0, 1, 500)[1], reward._choose('b', 0, 1, 500)[1])
    frames = [reward._choose('a', rollout, 9, 500)[0] for rollout in range(40)]
    assert {len(set(chosen)) for chosen in frames} == {4} and set(sum(frames, [])) == set(range(9))
    assert reward._choose('a', 0, 2, 500)[0] == [0, 1]


def test_scoring_and_training_see_the_same(folders):
    """The scores handed out, and the ones the head's training looks at, of the images and of the dataset's pictures."""
    reward = make(folders, warmup_steps=0)
    batch = rollout(0, prompts_of('trained', 3))
    turned = RolloutBatch(images=batch.real, captions=batch.captions[::4], groups=torch.arange(3),
                          references=[[]] * 3, real=[None] * 3, rollout=0)
    real_scores = reward.score(turned)
    scores = turn(reward, batch)
    metrics = reward.metrics()
    assert metrics['score_fake'] == pytest.approx(float(scores.mean()), abs=1e-5)
    assert metrics['score_real'] == pytest.approx(float(real_scores.mean()), abs=1e-5)
    assert metrics['gap'] == pytest.approx(metrics['score_real'] - metrics['score_fake'])
    expected = scores.view(3, 4).std(dim=1, unbiased=False).mean()
    assert metrics['prompt_std'] == pytest.approx(float(expected), abs=1e-5)


def test_the_score_weighs_the_whole_picture_and_the_patches(folders):
    reward = make(folders, cls_weight=0.6)
    batch = rollout(0, ['a'])
    scores = reward.score(batch)
    logits = reward.head(reward._scored[2].float()).squeeze(-1)
    assert torch.allclose(scores, 0.6 * logits[:, 0] + 0.4 * logits[:, 1:].mean(1), atol=1e-5)
    assert scores.dtype == torch.float32 and scores.shape == (4,) and not scores.requires_grad


def test_score_changes_nothing_and_learn_does(folders):
    reward = make(folders, warmup_steps=10)
    batch = rollout(0, prompts_of('trained', 2))
    first = reward.score(batch)
    assert torch.equal(first, reward.score(batch)) and reward.steps == 0 and not reward.buffer
    reward.learn(batch)
    assert not torch.equal(first, reward.score(batch))


def test_learn_uses_the_features_score_worked_out(folders, monkeypatch):
    reward = make(folders, warmup_steps=0)
    batch = rollout(0, prompts_of('trained', 2))
    seen = []
    tokens = reward._tokens
    monkeypatch.setattr(reward, '_tokens', lambda images, *a, **k: seen.append(len(images)) or tokens(images, *a, **k))
    turn(reward, batch)
    assert seen == [8, 2]
    # Scores of something else in between: worked out again rather than mixed up.
    kept = reward.buffer[0]['images']
    other = make(folders, warmup_steps=0)
    other.score(batch)
    other.score(rollout(0, ['x', 'y']))
    other.learn(batch)
    assert torch.equal(other.buffer[0]['images'], kept)
    # A new batch object around the same pictures, in another order.
    again = make(folders, warmup_steps=0)
    again.score(batch)
    order = [4, 5, 6, 7, 0, 1, 2, 3]
    again.learn(RolloutBatch(images=[batch.images[i] for i in order], captions=[batch.captions[i] for i in order],
                             groups=batch.groups, references=batch.references, real=batch.real[::-1], rollout=0))
    assert torch.equal(again.buffer[0]['images'], kept[order])
    # The same pictures in another rollout are looked at in other places.
    later = make(folders, warmup_steps=0)
    later.score(batch)
    batch.rollout = 1
    later.learn(batch)
    direct = make(folders, warmup_steps=0)
    direct.learn(batch)
    assert torch.equal(later.buffer[0]['images'], direct.buffer[0]['images'])
    assert not torch.equal(later.buffer[0]['images'], kept)


@pytest.mark.parametrize('loss', adversarial.LOSSES)
def test_the_head_learns_to_tell_them_apart(folders, loss):
    reward = make(folders, loss=loss, warmup_steps=60, head_lr=1e-3)
    prompts = prompts_of('trained', 6) + prompts_of('held', 2)
    assert not reward.ready and reward.metrics()['warmup'] == 1
    turn(reward, rollout(0, prompts))
    assert reward.steps == 30 and not reward.ready and reward.metrics()['warmup'] == 1
    turn(reward, rollout(1, prompts))
    # The warm-up is over, but these scores are from before its second half.
    assert reward.steps == 60 and reward.warm and not reward.ready and reward.metrics()['warmup'] == 1
    turn(reward, rollout(2, prompts))
    metrics = reward.metrics()
    assert reward.ready and metrics['warmup'] == 0
    assert reward.steps == 64 and metrics['head_steps'] == 64
    assert metrics['accuracy'] == 1 and metrics['accuracy_train'] == 1 and metrics['held_out_prompts'] == 2
    assert metrics['gap'] > 0.3 and metrics['loss'] < 0.5 and metrics['grad_norm'] > 0
    assert ('accuracy_real' in metrics) == (loss != 'pairwise') and ('inside_margin' in metrics) == (loss == 'hinge')
    # A prompt never seen, one image of which looks like the dataset: that one wins.
    batch = rollout(3, ['something new'], real=False)
    batch.images[2] = picture(77, bright=True)
    assert int(reward.score(batch).argmax()) == 2


def test_warm_up_lengths(folders):
    batch = rollout(0, prompts_of('trained', 2), images=1)
    assert make(folders, warmup_steps=0).ready
    for warmup, steps, expected in ((5, 4, [4, 8]), (7, 1, [4, 7, 8]), (101, 4, [51, 101, 105])):
        reward = make(folders, warmup_steps=warmup, head_steps=steps)
        done = []
        for _ in expected:
            reward.learn(batch)
            done.append(reward.steps)
        assert done == expected and reward.warm


def by_hand(loss, real, fake, whole):
    if loss == 'hinge':
        terms = 0.5 * ((1 - real).clamp(min=0) + (1 + fake).clamp(min=0))
    elif loss == 'logistic':
        terms = 0.5 * (torch.log1p(torch.exp(-real)) + torch.log1p(torch.exp(fake)))
    else:
        terms = torch.stack([torch.log1p(torch.exp(fake[:, 0] - real[:, 0])),
                             torch.log1p(torch.exp(fake[:, 1:].mean(1) - real[:, 1:].mean(1)))], 1)
    return whole * terms[:, 0] + (1 - whole) * terms[:, 1:].mean(1)


@pytest.mark.parametrize('loss', adversarial.LOSSES)
@pytest.mark.parametrize('r1', [0.0, 0.3])
def test_the_first_step_is_the_gradient_of_the_loss(folders, loss, r1):
    """One step of the head against Adam on the loss written out, R1 with the slope of the network worked out by hand."""
    reward = make(folders, loss=loss, r1=r1, warmup_steps=0, head_steps=1, head_lr=1e-3)
    start = {key: value.clone() for key, value in reward.head.state_dict().items()}
    batch = rollout(0, prompts_of('trained', 3), images=2)
    turn(reward, batch)
    entry = reward.buffer[0]
    head = torch.nn.Sequential(torch.nn.Linear(32, 32), torch.nn.GELU(), torch.nn.Linear(32, 1))
    head.load_state_dict(start)
    real, fake = entry['pictures'][entry['pair']].float(), entry['images'].float()
    value = by_hand(loss, head(real)[..., 0], head(fake)[..., 0], 0.7).mean()
    assert reward.metrics()['loss'] == pytest.approx(value.item(), abs=1e-5)
    if r1:
        inner = head[0](real)
        derivative = 0.5 * (1 + torch.erf(inner / math.sqrt(2))) + inner * torch.exp(-inner**2 / 2) / math.sqrt(2 * math.pi)
        slope = (derivative * head[2].weight[0]) @ head[0].weight
        square = slope.square().sum(-1)
        value = value + r1 / 2 * (0.7 * square[:, 0] + 0.3 * square[:, 1:].mean(1)).mean()
    value.backward()
    norm = torch.cat([p.grad.flatten() for p in head.parameters()]).norm()
    assert reward.metrics()['grad_norm'] == pytest.approx(float(norm), rel=1e-3)
    optimizer = torch.optim.Adam(head.parameters(), lr=1e-3, betas=(0.5, 0.999))
    optimizer.step()
    for mine, theirs in zip(reward.head.parameters(), head.parameters()):
        assert torch.allclose(mine, theirs, atol=2e-5)
    assert reward.optimizer.param_groups[0]['betas'] == (0.5, 0.999)


def test_the_head_stays_in_float32_and_starts_from_the_seed(folders):
    reward = make(folders, dtype='bfloat16')
    assert reward.backbone.dtype == torch.bfloat16
    assert make(folders).backbone.dtype == torch.float32
    assert {p.dtype for p in reward.head.parameters()} == {torch.float32}
    assert not any(p.requires_grad for p in reward.backbone.parameters()) and not reward.backbone.training
    before = torch.get_rng_state()
    same = make(folders)
    assert torch.equal(same.head[0].weight, reward.head[0].weight)
    assert float(same.head[0].weight.detach().std()) == pytest.approx(1 / math.sqrt(3 * 32), rel=0.1)
    other = make(folders, RunContext(device=torch.device('cpu'), seed=8))
    assert not torch.equal(other.head[0].weight, reward.head[0].weight)
    turn(same, rollout(0, prompts_of('trained', 2), images=2))
    with torch.autocast('cpu', dtype=torch.bfloat16):
        turn(reward, rollout(0, prompts_of('trained', 2), images=2))
        assert reward.score(rollout(1, ['a'])).unique().numel() == 4
    assert torch.equal(torch.get_rng_state(), before)


def test_learns_where_gradients_are_off(folders):
    reward = make(folders, warmup_steps=0)
    before = reward.head[0].weight.clone()
    with torch.no_grad():
        turn(reward, rollout(0, prompts_of('trained', 2)))
    assert not torch.equal(before, reward.head[0].weight)


def recorded_draws(reward, monkeypatch):
    """The prompts of every minibatch the head trains on, and from which rollouts of the buffer the images are."""
    drawn = []
    step = reward._step

    def record(chosen):
        prompts = {int(reward.buffer[n]['prompts'][reward.buffer[n]['pair'][i]]) for n, i in chosen.tolist()}
        drawn.append((chosen.clone(), prompts, len(reward.buffer)))
        return step(chosen)

    monkeypatch.setattr(reward, '_step', record)
    return drawn


def test_held_out_prompts_are_never_trained_on(folders, monkeypatch):
    reward = make(folders, warmup_steps=20)
    drawn = recorded_draws(reward, monkeypatch)
    trained, held = prompts_of('trained', 5), prompts_of('held', 3)
    for number in range(3):
        turn(reward, rollout(number, held + trained))
    digests = {adversarial._digest(7, prompt) for prompt in trained}
    assert set().union(*(prompts for _, prompts, _ in drawn)) == digests
    assert reward.metrics()['held_out_prompts'] == 3 and not reward.released


def test_held_out_accuracy_is_that_of_the_held_out_pictures(folders):
    reward = make(folders, warmup_steps=0, head_steps=3)
    batches = [rollout(number, prompts_of('trained', 2) + prompts_of('held', 2)) for number in range(2)]
    for batch in batches:
        turn(reward, batch)
    # A head that calls the dataset's pictures and some of the images real.
    entries = reward.buffer
    fakes = torch.cat([reward._scores(entry['images'])[8:] for entry in entries])
    reals = torch.cat([reward._scores(entry['pictures'])[2:] for entry in entries])
    reward.head[2].bias.data -= fakes.median()
    fakes, reals = fakes - fakes.median(), reals - fakes.median()
    metrics = reward._held_out_metrics()
    assert metrics['accuracy_fake'] == pytest.approx(float((fakes < 0).float().mean()), abs=0.07)
    assert 0.3 < metrics['accuracy_fake'] < 0.7
    assert metrics['accuracy_real'] == float((reals > 0).float().mean())
    assert metrics['accuracy'] == pytest.approx((metrics['accuracy_real'] + metrics['accuracy_fake']) / 2)


def test_about_one_prompt_in_eight_is_held_out():
    share = sum(adversarial._digest(7, f'prompt {i}') % adversarial.HELD_OUT == 0 for i in range(4000)) / 4000
    assert share == pytest.approx(1 / 8, abs=0.02)


def test_a_dataset_of_held_out_prompts_only_is_trained_on(folders, monkeypatch):
    reward = make(folders, warmup_steps=20)
    held = prompts_of('held', 2)
    turn(reward, rollout(0, held[:1]))
    assert reward.steps == 10 and reward.released == {adversarial._digest(7, held[0])}
    assert 'accuracy' not in reward.metrics() and reward.metrics()['held_out_prompts'] == 0
    drawn = recorded_draws(reward, monkeypatch)
    turn(reward, rollout(1, held))
    # The other one can stay out now, and the first is not held out again.
    assert reward.released == {adversarial._digest(7, held[0])}
    assert all(prompts == reward.released for _, prompts, _ in drawn)
    assert reward.metrics()['held_out_prompts'] == 1


def test_the_order_of_tags_does_not_make_a_new_prompt(folders):
    reward = make(folders)

    def names(captions, **extra):
        batch = rollout(0, captions, images=2)
        batch.extra.update(extra)
        return reward._prompt_names(batch)

    first, second, third = names(['1girl, red hair, Smile', 'smile,1girl,  red hair', '1girl, smile'])
    assert first == second != third
    assert names(['a', 'b'], prompt_ids=[11, 12]) == ['11', '12']


def test_minibatches_take_half_from_the_newest_rollout(folders):
    reward = make(folders, warmup_steps=0, head_batch_size=6, buffer_rollouts=3)
    prompts = prompts_of('trained', 2)
    for number in range(5):
        turn(reward, rollout(number, prompts))
    assert len(reward.buffer) == 3
    newest = reward._tokens(rollout(4, prompts).images[:1], [reward._prompt_names(rollout(4, prompts))[0]], 4)
    assert torch.equal(reward.buffer[-1]['images'][:1], newest)
    candidates = reward._candidates()
    assert len(candidates) == 24
    seen = set()
    for _ in range(40):
        chosen = reward._draw(candidates)
        assert len(chosen) == 6 and len({tuple(row) for row in chosen.tolist()}) == 6
        assert int((chosen[:, 0] == 2).sum()) == 3
        seen |= {tuple(row) for row in chosen.tolist()}
    assert len(seen) == 24
    # Too few old ones, then too few new ones: the others fill the minibatch.
    assert (reward._draw(torch.tensor([[0, 0]] + [[2, i] for i in range(8)]))[:, 0] == 2).sum() == 5
    assert (reward._draw(torch.tensor([[2, 0]] + [[0, i] for i in range(8)]))[:, 0] == 2).sum() == 1
    assert len(reward._draw(torch.tensor([[2, 0], [0, 1]]))) == 2


def test_images_without_a_picture_of_the_dataset_are_scored_and_not_trained_on(folders):
    reward = make(folders, warmup_steps=0)
    batch = rollout(0, prompts_of('trained', 3), real=[True, False, True])
    assert turn(reward, batch).isfinite().all()
    entry = reward.buffer[0]
    assert len(entry['images']) == 8 and len(entry['pictures']) == 2
    assert entry['pair'].tolist() == [0] * 4 + [1] * 4
    expected = reward._tokens([batch.real[2]], [batch.captions[8]], 0)[0]
    assert torch.equal(entry['pictures'][1], expected)
    # Nothing new to learn from: what is in the buffer still counts.
    turn(reward, rollout(1, ['a'], real=False))
    assert len(reward.buffer) == 1 and reward.steps == 8 and 'score_fake' not in reward.metrics()


def test_a_run_without_pictures_of_the_dataset_stops(folders, capsys):
    reward = make(folders)
    batch = rollout(0, ['a'], images=1, real=False)
    for _ in range(adversarial.PATIENCE - 1):
        turn(reward, batch)
    assert capsys.readouterr().out.count('picture of the dataset') == 1
    assert reward.metrics() == {'warmup': 1.0, 'head_steps': 0.0}
    with pytest.raises(RuntimeError, match='picture of the dataset'):
        turn(reward, batch)


def test_a_picture_of_another_size_is_an_error(folders):
    reward = make(folders)
    batch = rollout(0, ['a'])
    batch.real[0] = picture(1, bright=True, size=(48, 48))
    reward.score(batch)
    with pytest.raises(ValueError, match='by their size'):
        reward.learn(batch)


def test_features_that_are_not_finite_stay_out(folders, monkeypatch):
    reward = make(folders, warmup_steps=0)
    batch = rollout(0, prompts_of('trained', 3))
    batch.images[1][:] = 255
    batch.real[2][:] = 255
    features = reward._backbone_features

    def broken(pictures, sides):
        whole, patches = features(pictures, sides)
        whole[(pictures == 255).all(dim=(1, 2, 3))] = float('nan')
        return whole, patches

    monkeypatch.setattr(reward, '_backbone_features', broken)
    scores = turn(reward, batch)
    assert scores.isnan().tolist() == [False, True] + [False] * 10
    entry = reward.buffer[0]
    assert len(entry['images']) == 7 and len(entry['pictures']) == 2 and entry['pair'].tolist() == [0] * 3 + [1] * 4
    assert all(p.isfinite().all() for p in reward.head.parameters())


def test_a_step_with_a_bad_gradient_is_left_out(folders, monkeypatch):
    reward = make(folders, warmup_steps=8, head_steps=4)
    losses, calls = reward._pair_losses, []

    def broken(real, fake):
        calls.append(1)
        return losses(real, fake) * (float('inf') if len(calls) == 2 else 1)

    monkeypatch.setattr(reward, '_pair_losses', broken)
    turn(reward, rollout(0, prompts_of('trained', 2)))
    assert len(calls) == 4 and reward.steps == 3
    assert all(p.isfinite().all() for p in reward.head.parameters()) and math.isfinite(reward.metrics()['loss'])


def halves(number, prompts, split, real):
    """A rollout, and the same one dealt out to two replicas."""
    whole = rollout(number, prompts, images=3, real=real)
    return whole, [rollout(number, prompts[:split], images=3, real=real[:split]),
                   rollout(number, prompts[split:], images=3, real=real[split:])]


@pytest.mark.parametrize('keys', [{}, {'loss': 'logistic', 'r1': 0.01}, {'loss': 'pairwise', 'head_batch_size': 1}])
def test_two_replicas_make_the_same_head_as_one(folders, keys):
    prompts = prompts_of('trained', 5) + prompts_of('held', 1)
    # Uneven, with a replica whose prompts have no picture of the dataset in one rollout, and then no replica at all.
    plan = [(4, [True] * 6), (1, [True] * 6), (4, [True] * 4 + [False] * 2), (3, [False] * 6)]
    rollouts = [halves(number, prompts, split, real) for number, (split, real) in enumerate(plan)]
    settings = {'warmup_steps': 12, 'head_steps': 2, 'head_batch_size': 7, 'buffer_rollouts': 2, **keys}
    one = make(folders, **settings)
    scores_one = [turn(one, whole) for whole, _ in rollouts]
    world = World(2)

    def replica(context):
        # Another seed on the second one: the first one's counts.
        context.seed += context.rank
        reward = make(folders, context, **settings)
        scores = [turn(reward, parts[context.rank]) for _, parts in rollouts]
        return reward, scores, reward.metrics()

    first, second = world.run(replica)
    assert world.calls[0] == world.calls[1]
    for a, b, c in zip(one.head.parameters(), first[0].head.parameters(), second[0].head.parameters()):
        assert torch.equal(b, c)
        assert torch.allclose(a, b, atol=2e-5)
    for number, scores in enumerate(scores_one):
        assert torch.allclose(scores, torch.cat([first[1][number], second[1][number]]), atol=1e-3)
    assert first[2] == second[2] and first[2] == pytest.approx(one.metrics(), abs=1e-3)
    assert one.steps == first[0].steps == 16
    a, b = first[0].state_dict(), second[0].state_dict()
    assert a.keys() == b.keys() and a['released'] == b['released'] and torch.equal(a['generator'], b['generator'])
    for left, right in zip(a['buffer'], b['buffer'], strict=True):
        assert all(torch.equal(left[key], right[key]) for key in left)


def test_a_picture_one_replica_cannot_use_stops_all_of_them(folders):
    prompts = prompts_of('trained', 2)
    raised = {}

    def replica(context):
        reward = make(folders, context, warmup_steps=0)
        batch = rollout(0, prompts)
        if context.rank == 1:
            batch.real[0] = picture(1, bright=True, size=(48, 48))
        reward.score(batch)
        try:
            reward.learn(batch)
        except (ValueError, RuntimeError) as error:
            raised[context.rank] = error

    World(2).run(replica)
    assert isinstance(raised[1], ValueError) and 'by their size' in str(raised[1])
    assert 'another replica' in str(raised[0])


def test_a_resumed_run_goes_on_exactly(folders):
    prompts = prompts_of('trained', 4) + prompts_of('held', 1)
    settings = {'warmup_steps': 10, 'head_steps': 2, 'head_batch_size': 5, 'buffer_rollouts': 2}
    through = make(folders, **settings)
    # The first rollout is held out and has to be used after all.
    turn(through, rollout(0, prompts[-1:]))
    turn(through, rollout(1, prompts))
    file = io.BytesIO()
    torch.save(through.state_dict(), file)
    file.seek(0)
    # Another seed in the config must not change which prompts are held out.
    resumed = make(folders, RunContext(device=torch.device('cpu'), seed=99), **settings)
    resumed.load_state_dict(torch.load(file, weights_only=True))
    assert resumed.ready and resumed.metrics()['warmup'] == 0 and resumed.released
    for number in range(2, 5):
        batch = rollout(number, prompts)
        assert torch.equal(turn(through, batch), turn(resumed, batch))
        assert through.metrics() == resumed.metrics()
    for a, b in zip(through.head.parameters(), resumed.head.parameters()):
        assert torch.equal(a, b)


def test_a_state_does_not_change_after_it_was_taken(folders):
    reward = make(folders, warmup_steps=0)
    batch = rollout(0, prompts_of('trained', 2))
    turn(reward, batch)
    state = reward.state_dict()
    copied = {'head': state['head']['0.weight'].clone(), 'adam': state['optimizer']['state'][0]['exp_avg'].clone()}
    turn(reward, batch)
    other = make(folders, warmup_steps=0)
    other.load_state_dict(state)
    # The file of a checkpoint may be gone while the run goes on.
    kept = other.buffer[0]['images'].clone()
    assert other.buffer[0]['images'].data_ptr() != state['buffer'][0]['images'].data_ptr()
    assert torch.equal(kept, state['buffer'][0]['images'])
    turn(other, batch)
    assert torch.equal(state['head']['0.weight'], copied['head'])
    assert torch.equal(state['optimizer']['state'][0]['exp_avg'], copied['adam']) and len(state['buffer']) == 1


@pytest.mark.parametrize('keys, changed', [({'patches': 4}, 'patches'), ({'size': 84}, 'size'), ({'hidden': 16}, 'hidden')])
def test_a_head_of_other_features_is_not_loaded(folders, keys, changed, capsys):
    reward = make(folders, warmup_steps=4)
    turn(reward, rollout(0, prompts_of('trained', 2)))
    other = make(folders, warmup_steps=4, **keys)
    other.load_state_dict(reward.state_dict())
    out = capsys.readouterr().out
    assert f'Changed: {changed} (' in out and not other.ready and not other.buffer
    turn(other, rollout(0, prompts_of('trained', 2)))


def test_a_backbone_is_known_by_its_weights(folders, tmp_path):
    import transformers

    reward = make(folders, warmup_steps=4)
    turn(reward, rollout(0, prompts_of('trained', 2)))
    model = transformers.Dinov2Model.from_pretrained(folders['dinov2'])
    model.save_pretrained(tmp_path / 'moved')
    model.layernorm.weight.data += 0.1
    model.save_pretrained(tmp_path / 'other')
    for folder, fits in (('moved', True), ('other', False)):
        other = make(folders, warmup_steps=4, backbone=str(tmp_path / folder), dtype='bfloat16')
        other.load_state_dict(reward.state_dict())
        assert bool(other.steps) == fits


def test_a_new_learning_rate_counts_after_a_resume(folders):
    reward = make(folders, warmup_steps=0)
    turn(reward, rollout(0, prompts_of('trained', 1)))
    other = make(folders, warmup_steps=0, head_lr=5e-4)
    other.load_state_dict(reward.state_dict())
    assert other.optimizer.param_groups[0]['lr'] == 5e-4


def test_an_empty_replica_takes_part(folders):
    reward = make(folders, warmup_steps=0)
    empty = RolloutBatch(images=[], captions=[], groups=torch.zeros(0, dtype=torch.int64), references=[], real=[])
    assert turn(reward, empty).shape == (0,)
    assert reward.steps == 0


def test_the_head_learns_from_the_prompts_applies_to_names_only(folders):
    batch = rollout(0, ['a', 'b', 'c'])
    batch.references = [[picture(0)[0]] if group == 1 else [] for group in batch.groups.tolist()]
    reward = make(folders, applies_to='reference')
    scores = reward.score(batch)
    assert scores.isfinite().tolist() == [group == 1 for group in batch.groups.tolist()]
    images, pictures, pair, _ = reward._pairs(batch)
    assert (len(images), len(pictures), pair.tolist()) == (4, 1, [0] * 4)
    reward.learn(batch)
    # A replica without such a prompt has nothing to add.
    batch.references = [[] for _ in batch.images]
    assert reward.score(batch).isnan().all() and len(reward._pairs(batch)[0]) == 0
    reward.learn(batch)
