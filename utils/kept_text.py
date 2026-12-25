"""The encoded captions of the models whose text encoder runs in the first pipeline layer (Wan, Iris, Cosmos-Predict2 /
Anima, HiDream's Llama), kept so that a frozen encoder does not run again on a caption it has just encoded.

What a forward is decides what it keeps and takes:
- one without gradients (a step or guidance branch of a preview or of an [rl] / [turbo] rollout, a noise level of an
  eval) keeps its captions for the forwards after it. [rl] and [turbo] then train on the same captions and take them too.
  The first training forward that brings another caption drops them all, and a new rollout drops what the last one did
  not use.
- the [teacher]'s forward (for_student) keeps its captions for the student's, which takes them. A caption's last use drops it.
- a training forward keeps nothing, and where nothing is kept it is not even looked up.

The rows are kept in (pinned) host memory, at most KEPT_BYTES, up to the last real token and without a graph. Every forward gets a
batch of its own. A row made in fp8 is not taken where the encoder runs in bf16, nor the other way round. They belong to the
encoder's module, so a [teacher] shares them with the student it shares the encoder with.
"""

import contextlib
from collections import Counter

import torch

from utils import fp8_training
from utils.step_timing import phase
from utils.zero_engine import is_partitioned

KEPT_BYTES = 2 << 30

_for_student = False


@contextlib.contextmanager
def for_student():
    """Wraps the [teacher]'s forwards over batches that the student trains on next."""
    global _for_student
    before, _for_student = _for_student, True
    try:
        yield
    finally:
        _for_student = before


def encode(encoder, ids, mask, run, zero_padded=True):
    """`run(ids, mask)`, the encoded captions [B, tokens, ...] of a frozen `encoder`, or the same rows from a forward
    before. Called in the layer's own grad mode, which tells a training forward from the others; the encoder never builds
    a graph. zero_padded: nothing reads the rows after a caption's last real token, so they are zeros in a kept one."""
    training = torch.is_grad_enabled()
    with phase('text_encoder'), torch.no_grad():
        ids, mask, plan = _find(encoder, ids, mask, zero_padded, training)
        encoded = None if ids is None else run(ids, mask)
        return encoded if plan is None else _fill(plan, encoded)


class _Row:
    def __init__(self, tensor, length, round):
        self.tensor = tensor
        self.length = length    # with the padding
        self.round = round      # the rollout that used it last
        self.uses = 0           # by the student, still to come


class _Kept:
    def __init__(self):
        self.free = {}              # rows of the forwards without gradients
        self.any_free = False       # there was one. Not bool(free): with ZeRO-3 all ranks must decide alike
        self.counted = {}           # rows of the teacher's
        self.teacher_forwards = 0   # whose student forward is still to come
        self.round = 0
        self.last_trained = False

    def nbytes(self):
        return sum(row.tensor.nbytes for rows in (self.free, self.counted) for row in rows.values())


class _Plan:
    def __init__(self, kept, keys, lengths, found, missing, keep_in, device):
        self.kept, self.keys, self.lengths = kept, keys, lengths
        self.found = found          # key: kept row
        self.missing = missing      # key: its place in the batch
        self.keep_in = keep_in      # the rows to add the new ones to, or None
        self.device = device


@torch.compiler.disable
def _find(encoder, ids, mask, zero_padded, training):
    """(ids, mask, plan): what the encoder has to run on, each caption that is not kept once (None, None where it does
    not have to), and what _fill makes the batch from (None: the encoder's output is the batch)."""
    kept = encoder.__dict__.setdefault('_kept_text', _Kept())
    teacher = _for_student
    fp8 = '_fp8_text_encoder' in encoder.__dict__
    if fp8 and fp8_training._disabled:
        if teacher:
            return ids, mask, None      # the student encodes in fp8 and cannot take them
        fp8 = False
    if training and not kept.any_free and not kept.teacher_forwards:
        kept.last_trained = True
        return ids, mask, None
    if not training and not teacher:
        if kept.last_trained:
            kept.round += 1
            kept.free = {key: row for key, row in kept.free.items() if row.round >= kept.round - 1}
        kept.any_free = True
    kept.last_trained = training

    taken = training and kept.teacher_forwards > 0
    rows = kept.counted if teacher or taken else kept.free
    host = torch.stack([ids, mask.to(ids.dtype)], dim=1).cpu().numpy()
    keys = [(row.tobytes(), fp8) for row in host]
    lengths = [int(row[1].nonzero()[0].max(initial=-1)) + 1 if zero_padded else None for row in host]
    first = {}
    for i, key in enumerate(keys):
        first.setdefault(key, i)
    found = {key: rows[key] for key in first if key in rows}
    missing = {key: i for key, i in first.items() if key not in rows}
    run = bool(missing)
    if is_partitioned(next(encoder.parameters())):
        # [zero] stage 3: every rank takes part in gathering the encoder's weights, so all run it where one has to.
        nothing_missing = torch.tensor(int(not run), device=ids.device)
        torch.distributed.all_reduce(nothing_missing, op=torch.distributed.ReduceOp.MIN)
        run = not nothing_missing.item()

    for row in found.values():
        row.round = kept.round
    if training and (taken or run):
        kept.free, kept.any_free = {}, False
    if taken:
        kept.teacher_forwards -= 1
        for key, n in Counter(keys).items():
            if key in found:
                found[key].uses -= n
        kept.counted = ({key: row for key, row in kept.counted.items() if row.uses > 0}
                        if kept.teacher_forwards else {})
    kept.teacher_forwards += teacher

    plan = _Plan(kept, keys, lengths, found, missing, None if training else rows, ids.device)
    if not run:
        return None, None, plan
    if len(missing) < len(keys):
        only = list(missing.values()) or [0]
        ids, mask = ids[only], mask[only]
    return ids, mask, plan


def _to_host(row):
    """Pinned: PyTorch hands out such memory again when a row is dropped. Ordinary memory is new for every row, which made
    keeping HiDream's 32 MiB per caption dearer than encoding it a second time."""
    if row.device.type != 'cuda':
        return row.to('cpu', copy=True)
    try:
        host = torch.empty(row.shape, dtype=row.dtype, pin_memory=True)
    except RuntimeError:    # this machine has no more memory that may be pinned
        host = torch.empty(row.shape, dtype=row.dtype)
    return host.copy_(row)


@torch.compiler.disable
def _fill(plan, encoded):
    """The batch, from the rows the encoder just gave and the kept ones."""
    kept, keep_in = plan.kept, plan.keep_in
    new = {key: encoded[i] for i, key in enumerate(plan.missing)}
    if keep_in is not None:
        # Ordinary tensors: one made in inference mode could not be used in a training forward.
        with torch.inference_mode(False), torch.no_grad():
            for key, i in plan.missing.items():
                row = new[key][:plan.lengths[i]]
                if kept.nbytes() + row.nbytes <= KEPT_BYTES:
                    keep_in[key] = _Row(_to_host(row), new[key].shape[0], kept.round)
        if keep_in is kept.counted:
            for key in plan.keys:
                if key in keep_in:
                    keep_in[key].uses += 1
    if len(new) == len(plan.keys):
        return encoded
    some = next(iter(plan.found.values()), None)
    length, sample = (encoded.shape[1], encoded[0]) if some is None else (some.length, some.tensor)
    rows = {**new, **{key: row.tensor.to(plan.device, non_blocking=row.tensor.is_pinned()) for key, row in plan.found.items()}}
    batch = torch.zeros((len(plan.keys), length, *sample.shape[1:]), dtype=sample.dtype, device=plan.device)
    for i, key in enumerate(plan.keys):
        batch[i, :rows[key].shape[0]] = rows[key]
    return batch
