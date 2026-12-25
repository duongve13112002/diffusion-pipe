"""utils/text_encoding.py: which captions go through a text encoder together, and what happens when they do not fit."""

import gc
import itertools
import random
import weakref

import pytest
import torch

from utils import text_encoding
from utils.text_encoding import FORWARD_TOKENS, CaptionGroups, length_groups


def cost(lengths, groups):
    return sum(FORWARD_TOKENS + len(group) * max(lengths[i] for i in group) for group in groups)


def cheapest(lengths, max_rows, max_tokens):
    """Over every way to cut the captions sorted by length."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    costs = []
    for cuts in itertools.product((False, True), repeat=len(order) - 1):
        groups = [[order[0]]]
        for i, cut in zip(order[1:], cuts):
            groups.append([i]) if cut else groups[-1].append(i)
        if all(len(g) == 1 or (len(g) <= max_rows and len(g) * lengths[g[0]] <= max_tokens) for g in groups):
            costs.append(cost(lengths, groups))
    return min(costs)


def test_the_groups_are_the_cheapest_within_the_limits():
    draw = random.Random(0)
    for _ in range(200):
        lengths = [draw.choice([draw.randint(1, 300), draw.randint(1, 9000)]) for _ in range(draw.randint(1, 9))]
        max_rows = draw.choice([1, 3, 32])
        groups = length_groups(lengths, max_rows, 8192)
        assert sorted(itertools.chain(*groups)) == list(range(len(lengths)))
        assert all(len(g) == 1 or (len(g) <= max_rows and len(g) * max(lengths[i] for i in g) <= 8192) for g in groups)
        assert cost(lengths, groups) == cheapest(lengths, max_rows, 8192)


def test_a_long_caption_does_not_pad_the_short_ones():
    assert length_groups([200] * 16, 32, 8192) == [list(range(16))]
    assert length_groups([50, 4096, 60], 32, 8192) == [[1], [2, 0]]
    assert length_groups([], 32, 8192) == []


class SmallEncoder:
    """Rows of the captions' own lengths; out of memory above `room` tokens, padding included."""

    def __init__(self, lengths, room):
        self.lengths, self.room = lengths, room
        self.groups, self.failed = [], []

    def __call__(self, group):
        activations = torch.zeros(len(group), max(self.lengths[i] for i in group))
        assert all(ref() is None for ref in self.failed), 'the failed forward still holds its memory'
        if activations.numel() > self.room:
            self.failed.append(weakref.ref(activations))
            raise torch.OutOfMemoryError('CUDA out of memory')
        self.groups.append(list(group))
        return [(i, self.lengths[i]) for i in group]


def test_a_group_that_does_not_fit_is_halved_and_the_later_ones_stay_small(capsys):
    lengths = [300, 310, 290, 305, 40, 45, 295, 301]
    encoder = SmallEncoder(lengths, 700)
    groups = CaptionGroups()
    # The collector must not be what frees the failed forward.
    gc.disable()
    try:
        for step in range(2):
            assert groups.run(encoder, lengths) == [(i, n) for i, n in enumerate(lengths)]
    finally:
        gc.enable()
    assert sorted(itertools.chain(*encoder.groups)) == sorted([*range(8)] * 2)
    # 8 captions, then 4, both in the first step only.
    assert len(encoder.failed) == 2 and capsys.readouterr().out.count('out of GPU memory') == 2
    assert max(map(len, encoder.groups)) >= 2


def test_a_caption_that_does_not_fit_alone_is_the_error():
    encoder = SmallEncoder([800, 900], 700)
    with pytest.raises(torch.OutOfMemoryError):
        CaptionGroups().run(encoder, [800, 900])
    assert len(encoder.failed) == 2


def test_the_number_of_captions_is_limited_only_when_asked():
    lengths = [10] * 100
    for limit, sizes in ((None, [100]), (32, [32, 32, 32, 4])):
        encoder = SmallEncoder(lengths, 8192)
        CaptionGroups(limit).run(encoder, lengths)
        assert sorted(map(len, encoder.groups), reverse=True) == sizes


class Clock:
    """A GPU whose forwards take `fixed` ms and `each` ms per token, told by events that are done `late` queries after their time."""

    def __init__(self, monkeypatch, fixed, each, late=0):
        self.now, self.fixed, self.each, self.made = 0.0, fixed, each, 0
        clock = self

        class Event:
            def __init__(self):
                clock.made += 1
                self.left = late

            def record(self):
                self.time = clock.now

            def query(self):
                self.left -= 1
                return self.left < 0

            def elapsed_time(self, end):
                assert end.left < 0, 'read before the GPU was done'
                return end.time - self.time
        monkeypatch.setattr(text_encoding, 'HostEvent', Event)
        self.forwards, self.slow = [], {}

    def run(self, groups, lengths):
        def encode(group):
            tokens = len(group) * max(lengths[i] for i in group)
            self.now += self.fixed + self.each * tokens + self.slow.pop(len(self.forwards), 0)
            self.forwards.append(len(group))
            return group
        self.forwards = []
        assert groups.run(encode, lengths) == list(range(len(lengths)))
        return self.forwards


MIXED = [20, 105, 33, 250, 47, 24, 180, 64, 40, 700, 28, 88, 150, 55, 75, 1500]


@pytest.mark.parametrize('late', [0, 3])
@pytest.mark.parametrize('fixed,each,tokens', [(100, 0.1, 1024), (3, 0.1, 32), (1000, 0.01, 8192), (0, 0.1, 16), (50, 0, 8192)])
def test_what_a_forward_costs_is_measured_on_the_gpu_it_runs_on(monkeypatch, fixed, each, tokens, late):
    clock, groups = Clock(monkeypatch, fixed, each, late), CaptionGroups(32)
    # The first forwards load the weights, a later one waited for something else.
    first = clock.run(groups, MIXED)
    clock.slow = {0: 5000, 2: 3000}
    for _ in range(40):
        clock.run(groups, MIXED)
    assert groups.cost.tokens == tokens and not groups.cost.measuring
    made, now = clock.made, clock.run(groups, MIXED)
    assert clock.made == made and groups.cost.times == groups.cost.pending == []     # nothing is timed any more
    assert (len(now) > len(first)) is (tokens < FORWARD_TOKENS) and (len(now) < len(first)) is (tokens > FORWARD_TOKENS)


def test_the_first_forwards_are_not_measured(monkeypatch):
    Clock(monkeypatch, 1, 1)
    cost = CaptionGroups(32).cost
    for tokens in range(1, 5):
        cost.ran(tokens, cost.event())
    assert [tokens for tokens, *_ in cost.pending] == [3, 4] and cost.warmup == 2


def test_groups_of_one_size_are_made_different_to_measure_them(monkeypatch):
    # Cut the cheapest way these captions give forwards of less than twice each other's tokens.
    lengths = [20, 105, 33, 250, 47, 24, 180, 64, 40, 215, 28, 88, 150, 55, 75, 125]
    clock, groups = Clock(monkeypatch, 3, 0.1), CaptionGroups(32)
    assert max(len(g) * lengths[g[0]] for g in length_groups(lengths, 32, 8192)) < 2 * min(
        len(g) * lengths[g[0]] for g in length_groups(lengths, 32, 8192))
    for _ in range(8):
        clock.run(groups, lengths)
    assert groups.cost.tokens == 32 and not groups.cost.measuring


def test_captions_of_one_length_measure_nothing_and_do_not_go_on_for_ever(monkeypatch):
    clock, groups = Clock(monkeypatch, 100, 0.1), CaptionGroups(32)
    for _ in range(groups.cost.give_up):
        assert groups.cost.measuring
        clock.run(groups, [100])
    clock.run(groups, [100])
    assert groups.cost.tokens == FORWARD_TOKENS and not groups.cost.measuring and groups.cost.times == []


def test_a_forward_that_did_not_fit_is_not_a_time():
    lengths = [300, 310, 290, 305, 40, 45, 295, 301]
    encoder, groups = SmallEncoder(lengths, 700), CaptionGroups()
    groups.run(encoder, lengths)
    assert groups.cost.seen == len(encoder.groups)
