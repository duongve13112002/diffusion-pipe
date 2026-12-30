"""Captions encoded per batch during training, for a model whose text embeddings are otherwise
always cached (cache_text_embeddings = false on a model without encodes_text_on_the_fly).

The model's own text encoder functions -- the ones that fill the cache -- encode each batch's
captions in the training process, and their results go into the batch as the cache's rows would
have, so prepare_inputs sees the same keys, shapes and dtypes either way.

With pipeline parallelism only the first stage encodes; the others drop the encoders they were built with. A
PipelineDataLoader sends the last stage the label alone (relay = False). The rows of [rl] and [turbo] are worked
on by both, so there the encoded rows are sent.
"""

import itertools
import math
import statistics
from inspect import signature
from pathlib import Path

import torch
import torch.distributed as torch_dist
from torch import nn

from utils.batch_device import comfy_results_on
from utils.broken_media import read_or_find_broken
from utils.comfy_loader import resident_models
from utils.common import all_ok, warn_ignored
from utils.step_timing import HostEvent, phase

# Put into each sample by the dataset for TextEncodingOnTheFly, which takes them out of the batch
# again before it reaches the model.
IS_VIDEO_KEY = '_text_encoder_is_video'
CONTROL_FILE_KEY = '_text_encoder_control_file'
# Rows kept between eval passes (train.py evaluates the same batches once per timestep quantile), on the CPU, up to this
# many bytes.
EVAL_CACHE_BYTES = 2 << 30
# What the first stage sends the last when it could not encode, instead of the rows.
ERROR_KEY = '_text_encoder_error'
# What one forward of a text encoder may hold: captions, and tokens with the padding. CommonPipeline.text_batch_tokens
# lowers the second for a model whose encoder returns a lot per token.
MAX_CAPTIONS = 32
MAX_TOKENS = 8192
# What one more forward costs, in tokens, until ForwardCost has measured it.
FORWARD_TOKENS = 512


class ForwardCost:
    """What one more forward of a text encoder costs on this GPU, in tokens: from the times of its first forwards, which are a
    fixed part and one that grows with the tokens. Nothing waits for the GPU: a time is read once its forward is done.

    The cheapest groups of a batch are all of about one size, which tells the two parts not apart, so until it is measured the
    batches are cut in turn into groups for a dear forward and for a cheap one."""
    guesses = (FORWARD_TOKENS, 8 * FORWARD_TOKENS, FORWARD_TOKENS // 8)
    warmup = 2          # forwards that still load weights and choose kernels
    enough = 12
    give_up = 200       # forwards that were all of about one size

    def __init__(self):
        self.tokens = FORWARD_TOKENS
        self.measuring = True
        self.seen = 0
        self.rounds = -1
        self.pending, self.times = [], []

    def event(self):
        if not self.measuring:
            return None
        event = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else HostEvent()
        event.record()
        return event

    def ran(self, tokens, start):
        """A forward of so many tokens, padding included, that began at the event `start`."""
        if start is None:
            return
        self.seen += 1
        if self.seen > self.warmup:
            self.pending.append((tokens, start, self.event()))

    def update(self, max_tokens):
        if not self.measuring:
            return
        while self.pending and self.pending[0][2].query():
            tokens, start, end = self.pending.pop(0)
            self.times.append((tokens, start.elapsed_time(end)))
        sizes = [tokens for tokens, _ in self.times]
        if self.measuring and len(sizes) >= self.enough and max(sizes) >= 2 * min(sizes):
            # Medians: a forward that waited for something else does not count.
            slope = statistics.median((b - a) / (n - m) for (m, a), (n, b) in itertools.combinations(self.times, 2) if m != n)
            fixed = statistics.median(ms - slope * tokens for tokens, ms in self.times)
            tokens = min(max(fixed / slope, 16), max_tokens) if slope > 0 else max_tokens
            # A power of two, so that runs on the same GPU come to the same groups.
            self.tokens = 2 ** round(math.log2(tokens))
            self.measuring = False
        elif self.seen >= self.give_up:
            self.tokens, self.measuring = FORWARD_TOKENS, False
        else:
            self.rounds += 1
            self.tokens = self.guesses[self.rounds % len(self.guesses)]
        if not self.measuring:
            self.pending, self.times = [], []


def length_groups(lengths, max_rows, max_tokens, forward_tokens=FORWARD_TOKENS):
    """Splits captions of these token counts into the forwards that cost the least, each padded to its longest: lists of
    indices, the longest caption first. A caption longer than max_tokens goes alone. forward_tokens: what one more forward costs."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    # best[n]: the cost of the n longest captions and where their last group starts.
    best = [(0, 0)]
    for end in range(1, len(order) + 1):
        choices = []
        for start in range(end - 1, max(end - max_rows, 0) - 1, -1):
            padded = lengths[order[start]] * (end - start)
            if padded > max_tokens and end - start > 1:
                break
            choices.append((best[start][0] + forward_tokens + padded, start))
        best.append(min(choices))
    groups, end = [], len(order)
    while end:
        start = best[end][1]
        groups.append(order[start:end])
        end = start
    return groups[::-1]


def check_text_encoder_batch_size(config):
    size = config.get('text_encoder_batch_size', 1)
    if type(size) is not int or size < 1:
        raise ValueError(f'text_encoder_batch_size must be a whole number of 1 or more, got {size!r}')


def text_encoding_for(model, config):
    """A TextEncodingOnTheFly for a run whose captions are encoded where the batches are loaded, else None."""
    if encodes_text_in_loader(model):
        return TextEncodingOnTheFly(model, config.get('text_encoder_batch_size'))
    if 'text_encoder_batch_size' in config:
        cached = config['model'].get('cache_text_embeddings', True)
        warn_ignored('text_encoder_batch_size is ignored: ' + (
            'the text embeddings are cached ([model] cache_text_embeddings), where caching_batch_size applies.' if cached else
            'this model encodes the captions of a micro batch in its first layer, all together.'))
    return None


class CaptionGroups:
    """Runs a text encoder over captions of any number and length in groups (length_groups) of max_rows at most, None for
    as many as the tokens allow. A group the GPU has no room for is tried again in halves, and the groups after it stay as
    small."""

    def __init__(self, max_rows=None, max_tokens=MAX_TOKENS):
        self.max_rows = max_rows
        self.max_tokens = max_tokens
        self.cost = ForwardCost()

    def run(self, encode, lengths):
        """encode(indices) gives a row for each of these captions; the rows of all of them, in order."""
        rows = [None] * len(lengths)
        left = list(range(len(lengths)))
        self.cost.update(self.max_tokens)
        while left:
            for group in length_groups([lengths[i] for i in left], self.max_rows or len(left), self.max_tokens, self.cost.tokens):
                group = [left[i] for i in group]
                encoded = None
                started = self.cost.event()
                try:
                    encoded = encode(group)
                    self.cost.ran(len(group) * lengths[group[0]], started)
                except torch.OutOfMemoryError:
                    if len(group) == 1:
                        raise
                if encoded is None:
                    # Out of the except block: the traceback held the tensors of the failed forward.
                    self._halve(len(group), lengths[group[0]])
                    break
                for i, row in zip(group, encoded):
                    rows[i] = row
            left = [i for i in left if rows[i] is None]
        return rows

    def _halve(self, rows, longest):
        from utils.model_teacher import free_gpu_cache
        free_gpu_cache()
        self.max_tokens = rows * longest // 2
        print(f'WARNING: out of GPU memory encoding {rows} captions together. From here on a forward of the text encoder '
              f'gets {self.max_tokens} tokens at most.', flush=True)


def encodes_text_in_loader(model):
    """Whether this model's captions are encoded per batch by TextEncodingOnTheFly."""
    model_config = (getattr(model, 'config', None) or {}).get('model', {})
    if model_config.get('cache_text_embeddings', True) or getattr(model, 'encodes_text_on_the_fly', False):
        return False
    # Set by TextEncodingOnTheFly: once it holds the encoders, train.py takes them from the model (free_vae_and_te).
    return getattr(model, 'text_encoded_in_loader', False) or len(model.get_text_encoders()) > 0


def _row_to_cpu(value):
    # A copy, as the cache stores it: a row of a batched result would otherwise keep the whole
    # batch's memory alive, and the text encoder's device is the GPU.
    if torch.is_tensor(value):
        return value.to('cpu', copy=True)
    if isinstance(value, (list, tuple)):
        return [_row_to_cpu(x) for x in value]
    return value


def _row_own(value):
    # A copy where the value is, for a batch that is prepared there.
    if torch.is_tensor(value):
        return value.clone()
    if isinstance(value, (list, tuple)):
        return [_row_own(x) for x in value]
    return value


def label_rows(encoded):
    """What the last stage of the pipeline gets of a batch of encoded captions. Its loss reads the label, which no embedding
    goes into, but prepare_inputs wants them all: only their shapes are sent, and NaN is found in their place. Masks,
    tags and pooled embeddings go as they are."""
    def stand_in(value, dims):
        if torch.is_tensor(value):
            if value.is_floating_point() and value.dim() >= dims:
                return torch.full((), torch.nan, dtype=value.dtype).expand(value.shape)
            return value.to('cpu')
        return [stand_in(x, 2) for x in value] if isinstance(value, (list, tuple)) else value
    return {key: stand_in(value, 3) for key, value in encoded.items()}


def _nbytes(value):
    if torch.is_tensor(value):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        value = value.values()
    return sum(map(_nbytes, value)) if isinstance(value, (list, tuple, type({}.values()))) else 0


def _batched(features):
    # The rule utils/dataset.py's _collate applies to cached rows.
    if torch.is_tensor(features[0]):
        shape = features[0].shape
        if all(torch.is_tensor(f) and f.shape == shape for f in features):
            return torch.stack(features)
    return features


class TextEncodingOnTheFly:
    """Encodes the captions of a batch, which is a whole step's (micro batch x gradient_accumulation_steps), with every
    text encoder of the model.

    Captions of similar length go through an encoder together, up to text_encoder_batch_size of them (default
    MAX_CAPTIONS) and MAX_TOKENS tokens, and equal ones once. Each row is then split out and the rows batched as the
    cache's rows are: they equal the rows of captions encoded alone up to rounding, and exactly with
    text_encoder_batch_size = 1. The text encoders move to the GPU at the first batch and stay there.
    """

    def __init__(self, model, text_encoder_batch_size=None):
        self.model = model
        model.text_encoded_in_loader = True
        self.text_encoders = list(model.get_text_encoders())
        self.call_fns = [model.get_call_text_encoder_fn(text_encoder) for text_encoder in self.text_encoders]
        self.takes_control_file = [len(signature(fn).parameters) == 3 for fn in self.call_fns]
        # One for each encoder: what a forward costs is not the same for all.
        self.groups = [CaptionGroups(text_encoder_batch_size or MAX_CAPTIONS, getattr(model, 'text_batch_tokens', MAX_TOKENS))
                       for _ in self.text_encoders]
        self.loaded = False
        self.encoders_loaded = False
        # Whether the last stage has the empty caption's embeddings of the first.
        self.uncond_relayed = False
        self.eval_cache = {}
        self.eval_cache_bytes = 0
        # None: this process encodes and nobody else needs the rows. ('send', rank): it encodes and sends
        # each batch's rows to the last stage. ('recv', rank): it takes them from the first stage.
        self.relay = None

    def bind(self, engine):
        """Say which stage of the pipeline this process is; the data loader calls it once with its engine.

        The first stage encodes and sends its rows (label_rows) to the last, which has no encoder to run; a stage in
        between pulls no batch at all. Neither of those two keeps the text encoders it was built with."""
        self.relay = None
        if not getattr(engine, 'is_pipe_parallel', False):
            return
        grid = engine.grid
        if engine.is_first_stage():
            self.relay = ('send', grid.stage_to_global(engine.num_stages - 1))
            # Now rather than at the first batch: the last stage is already waiting for that batch's rows, and
            # a long read of the encoders (a big one from a network volume) would count against its timeout.
            error = None
            try:
                self._load_encoders()
            except Exception as e:  # noqa: BLE001
                error = e
            all_ok(error)
            return
        if engine.is_last_stage():
            self.relay = ('recv', grid.stage_to_global(0))
        all_ok(None)
        # The encoders were built with the model on every rank; this one never runs them.
        from utils.model_teacher import empty_weights
        empty_weights(self.text_encoders)
        self.text_encoders, self.call_fns, self.takes_control_file = [], [], []

    @staticmethod
    def _object_device():
        # Only NCCL moves objects through the GPU; gloo (and a CPU run) keep them on the host.
        if torch_dist.get_backend() == 'nccl' and torch.cuda.is_available():
            return torch.device('cuda', torch.cuda.current_device())
        return None

    def _send(self, value):
        with phase('other_gpus'):
            torch_dist.send_object_list([value], dst=self.relay[1], device=self._object_device())

    def _receive(self):
        received = [None]
        with phase('other_gpus'):
            torch_dist.recv_object_list(received, src=self.relay[1], device=self._object_device())
        return received[0]

    def _load_encoders(self):
        if self.encoders_loaded:
            return
        self.encoders_loaded = True
        from utils import fp8_training
        dtype = (getattr(self.model, 'model_config', None) or {}).get('dtype', torch.bfloat16)
        for i, text_encoder in enumerate(self.text_encoders):
            if isinstance(text_encoder, nn.Module):
                # eval: an encoder built from its config starts in train mode, with dropout on.
                text_encoder.to('cuda').eval()
            else:
                # A ComfyUI model behind a ModelWrapper; ComfyUI moves it to the GPU per call.
                text_encoder.load_model_if_needed()
            # [fp8_training] text_encoder = true: here, after the caching run is over, never before it.
            fp8_training.prepare_text_encoder(text_encoder, f'text_encoder_{i + 1}', dtype)

    def _load(self):
        self.loaded = True
        try:
            self._load_encoders()
            # The empty caption's embeddings, which caching leaves in model.uncond_dict for a model
            # that reads them (MiniMax H3 with cfg > 1). Encoded as caching encodes it.
            self.model.uncond_dict = self._encode([''], [False], None)[0]
        except Exception as e:  # noqa: BLE001
            self._send_error(e)
            raise

    def _received(self):
        received = self._receive()
        if ERROR_KEY in received:
            raise RuntimeError(f'The first pipeline stage could not encode the captions: {received[ERROR_KEY]}')
        return received

    def _send_error(self, error):
        # The last stage is waiting for these rows: tell it, so it fails now and not at its timeout.
        if self.relay is not None and self.relay[0] == 'send':
            self._send({ERROR_KEY: f'{type(error).__name__}: {error}'})

    def _encode_eval(self, *args):
        """_encode for an eval batch, which comes back at every timestep quantile."""
        key = repr(args)
        rows = self.eval_cache.get(key)
        if rows is None:
            rows = self._encode(*args)
            size = _nbytes(rows)
            if self.eval_cache_bytes + size <= EVAL_CACHE_BYTES:
                self.eval_cache[key] = rows
                self.eval_cache_bytes += size
        return rows

    @torch.no_grad()
    def __call__(self, batch, evaluating=False, device=None, relay=True):
        """device: the GPU the batch will be prepared on, where the rows then stay; None gives them on the CPU.
        relay=False: the last stage does not ask for these rows (it gets the label they were made into)."""
        if not relay:
            stages, self.relay = self.relay, None
            try:
                return self(batch, evaluating=evaluating, device=device)
            finally:
                self.relay = stages
        if not evaluating and self.eval_cache:
            self.eval_cache.clear()
            self.eval_cache_bytes = 0
        receives = self.relay is not None and self.relay[0] == 'recv'
        if not self.loaded and not receives:
            self._load()
        if self.relay is not None and not self.uncond_relayed:
            self.uncond_relayed = True
            if receives:
                self.model.uncond_dict = self._received()
            else:
                self._send(self.model.uncond_dict)
        captions = list(batch['caption'])
        is_video = list(batch.pop(IS_VIDEO_KEY))
        control_files = list(batch.pop(CONTROL_FILE_KEY))
        if all(control_file is None for control_file in control_files):
            # As caching passes it for a dataset without control images.
            control_files = None
        if receives:
            batch.update(self._received())
            return batch
        try:
            rows = (self._encode_eval(captions, is_video, control_files) if evaluating else
                    self._encode(captions, is_video, control_files, device))
        except Exception as e:  # noqa: BLE001
            self._send_error(e)
            raise
        encoded = {key: _batched([row[key] for row in rows]) for key in rows[0]}
        if self.relay is not None:
            self._send(label_rows(encoded))
        batch.update(encoded)
        return batch

    def _tokens(self, caption, control_file):
        """About how many tokens the caption is for the text encoders, its reference images included."""
        files = [control_file] if isinstance(control_file, (str, Path)) else control_file or ()
        pictures = len(files) * getattr(self.model, 'text_encoder_picture_tokens', 0) if any(self.takes_control_file) else 0
        # Template and a third of the bytes: prose has fewer tokens, JSON and Chinese about as many.
        return max(64 + len(caption.encode()) // 3, getattr(self.model, 'text_encoder_min_tokens', 0)) + pictures

    def _encode(self, captions, is_video, control_files, device=None):
        """One dict per caption, holding each text encoder's results for it. Equal captions share theirs."""
        keys = [repr(row) for row in zip(captions, is_video, control_files or [None] * len(captions))]
        first = {key: i for i, key in reversed(list(enumerate(keys)))}
        distinct = sorted(first.values())
        lengths = [self._tokens(captions[i], control_files and control_files[i]) for i in distinct]
        rows = {i: {} for i in distinct}
        copy_row = _row_to_cpu if device is None else _row_own
        # Caching runs with no autocast; the training step may have one active.
        with torch.autocast('cuda', enabled=False), resident_models(), comfy_results_on(device):
            for call_fn, takes_control_file, groups in zip(self.call_fns, self.takes_control_file, self.groups):
                def encode(group):
                    group = [distinct[i] for i in group]
                    args = [[captions[i] for i in group], [is_video[i] for i in group]]
                    files = []
                    if takes_control_file:
                        args.append(control_files and [control_files[i] for i in group])
                        files = [(None, str(file)) for row in args[2] or ()
                                 for file in ([row] if isinstance(row, (str, Path)) else row or ())]
                    result = read_or_find_broken(lambda: call_fn(*args), files)
                    return [{key: copy_row(value[n]) for key, value in result.items()} for n in range(len(group))]

                for i, encoded in zip(distinct, groups.run(encode, lengths)):
                    rows[i].update(encoded)
        return [rows[first[key]] for key in keys]


def free_text_encoder_off_first_stage(text_encoder, engine):
    """For a model whose first pipeline layer runs its text encoder: the other stages were built with the
    encoder too (the model loads it before the stages exist) and never run it, so its weights go from their
    memory. Only the weights: the tokenizer, which prepare_inputs of the first and last stage uses, stays.
    Returns whether anything was freed."""
    if text_encoder is None or not getattr(engine, 'is_pipe_parallel', False) or engine.is_first_stage():
        return False
    from utils.model_teacher import empty_weights, free_gpu_cache
    empty_weights([text_encoder])
    free_gpu_cache()
    return True
