"""models/beers_sequence.py: the token layouts, M-RoPE positions, attention masks and text-loss labels of the Beers
tasks, written against the rules of the Beers training code."""

import pytest
import torch

from models import beers_sequence as bs
from models.beers_modeling import BOI_ID, EOI_ID, IM_END_ID, IM_START_ID, IMG_PAD_ID, TIME_TOKEN_ID


class CharTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [1000 + ord(c) for c in text]


@pytest.fixture
def enc():
    return bs.Encoder(CharTokenizer())


def test_generation_layout(enc):
    seq = bs.generation(enc, 'cat', (4, 6), instruction='Make: ')
    block = seq.blocks[0]
    assert block.pads == 6 and seq.ids[block.boi:block.eoi + 1] == [BOI_ID, TIME_TOKEN_ID] + [IMG_PAD_ID] * 6 + [EOI_ID]
    assert seq.ids[0] == IM_START_ID and seq.ids[-1] == IM_END_ID
    assert not any(seq.trained)
    assert seq.ids[block.boi - 1:block.boi] == enc.nl[-1:]


def test_generation_cfg_drop_is_the_bare_image_block(enc):
    seq = bs.generation(enc, 'cat', (2, 2), cfg_drop=True)
    assert seq.ids == [BOI_ID, TIME_TOKEN_ID, IMG_PAD_ID, EOI_ID]


def test_image_sides_must_fill_merges(enc):
    with pytest.raises(ValueError, match='multiples of 32'):
        bs.generation(enc, 'x', (3, 4))


def test_positions_of_a_generation_sequence(enc):
    seq = bs.generation(enc, 'ab', (4, 6))
    pos = bs.position_ids(seq)
    block = seq.blocks[0]
    text_before = block.boi
    assert pos[:, :text_before].tolist() == [list(range(text_before))] * 3
    start = block.boi
    assert pos[0, start].item() == start and pos[0, start + 1].item() == start + 1
    pads = slice(block.pad_start, block.eoi)
    base = start + 2
    assert pos[0, pads].tolist() == [base] * 6
    assert pos[1, pads].tolist() == [base, base, base, base + 1, base + 1, base + 1]
    assert pos[2, pads].tolist() == [base, base + 1, base + 2] * 2
    # after the image the position moves by the longest side (3), then the end token
    assert pos[0, block.eoi].item() == base + 3
    assert pos[0, block.eoi + 1].item() == base + 4


def test_attention_mask_is_causal_with_bidirectional_pads(enc):
    seq = bs.generation(enc, 'ab', (4, 6))
    mask = bs.attention_mask(seq)
    block = seq.blocks[0]
    assert mask[block.pad_start, block.eoi - 1]
    assert not mask[block.boi, block.pad_start]
    assert not mask[block.eoi, block.eoi + 1]
    # a generation target stays visible to what follows it
    assert mask[-1, block.pad_start]


def test_editing_has_noisy_and_clean_copies_sharing_positions(enc):
    seq = bs.editing(enc, [('image', (4, 4)), ('text', 'red')], (4, 6))
    kinds = [b.kind for b in seq.blocks]
    assert kinds == [bs.REF, bs.NOISE, bs.CLEAN]
    noise, clean = seq.blocks[1], seq.blocks[2]
    assert clean.twin == 1 and noise.grid == clean.grid
    pos = bs.position_ids(seq)
    n = noise.eoi - noise.boi + 1
    assert torch.equal(pos[:, noise.boi:noise.eoi + 1], pos[:, clean.boi:clean.boi + n])
    # the clean copy does not advance the position: the closing token follows the noisy block's end
    assert pos[0, clean.eoi + 1].item() == pos[0, noise.eoi].item() + 1


def test_editing_mask_hides_the_noisy_target_from_later_tokens(enc):
    seq = bs.editing(enc, [('image', (4, 4)), ('text', 'red')], (4, 6))
    mask = bs.attention_mask(seq)
    noise, clean = seq.blocks[1], seq.blocks[2]
    assert not mask[clean.boi:, noise.boi:noise.eoi + 1].any()
    assert mask[noise.pad_start, noise.eoi - 1]
    assert mask[clean.pad_start, seq.blocks[0].pad_start]
    assert mask[clean.eoi + 1, clean.pad_start]
    assert mask[noise.pad_start, seq.blocks[0].pad_start]


def test_editing_cfg_drop_keeps_only_images(enc):
    seq = bs.editing(enc, [('image', (2, 2)), ('text', 'red')], (2, 2), cfg_drop=True)
    assert [b.kind for b in seq.blocks] == [bs.REF, bs.NOISE, bs.CLEAN]
    assert IM_START_ID not in seq.ids


def test_conversation_trains_the_answer_and_its_end(enc):
    seq = bs.conversation(enc, [('image', (2, 2), False), ('text', 'what', False), ('text', 'cat', True)])
    labels = bs.ce_labels(seq)
    answer = enc.encode('cat')
    assert labels[labels != -100].tolist() == answer + [IM_END_ID]
    first = (labels != -100).nonzero()[0].item()
    assert seq.ids[first + 1:first + 4] == answer
    assert seq.blocks[0].kind == bs.UND
    assert seq.ids[:len(enc.header('user'))] == enc.header('user')


def test_conversation_is_cut_to_max_length(enc):
    seq = bs.conversation(enc, [('text', 'q' * 20, False), ('text', 'a' * 200, True)], max_length=64)
    assert len(seq) <= 64
    assert seq.ids[-1] == IM_END_ID and seq.trained[-1]


def test_text_chunks_end_in_a_trained_end_token(enc):
    chunks = bs.text_chunks(enc, 'x' * 25, 10)
    assert [len(c) for c in chunks] == [10, 10, 8]
    assert all(c.ids[-1] == IM_END_ID and all(c.trained) for c in chunks)


def test_ce_labels_predict_the_next_trained_token(enc):
    seq = bs.text_chunks(enc, 'ab', 8)[0]
    labels = bs.ce_labels(seq)
    assert labels.tolist() == [seq.ids[1], seq.ids[2], -100]


def test_resolve_instruction():
    assert bs.resolve_instruction(False) == '' and bs.resolve_instruction(None) == ''
    assert bs.resolve_instruction('Go: ') == 'Go: '
    assert bs.resolve_instruction(True) in bs.GEN_INSTRUCTION_PROMPTS


def test_plain_qwen_layout_has_no_time_token_and_causal_pads(enc):
    seq = bs.conversation(enc, [('image', (4, 4), False), ('text', 'hi', False), ('text', 'yo', True)], time=False)
    block = seq.blocks[0]
    assert block.time is False and block.pad_start == block.boi + 1
    assert seq.ids[block.boi:block.eoi + 1] == [BOI_ID] + [IMG_PAD_ID] * 4 + [EOI_ID]
    assert TIME_TOKEN_ID not in seq.ids
    mask = bs.attention_mask(seq)
    assert torch.equal(mask, torch.tril(torch.ones(len(seq), len(seq), dtype=torch.bool)))
    pos = bs.position_ids(seq)
    assert pos[0, block.boi].item() == block.boi
    assert pos[0, block.pad_start].item() == block.boi + 1
    assert pos[1, block.pad_start + 2].item() == block.boi + 1 + 1 and pos[2, block.pad_start + 1].item() == block.boi + 2


def test_understanding_images_with_a_time_token_see_each_other(enc):
    seq = bs.conversation(enc, [('image', (4, 4), False), ('text', 'q', False), ('text', 'a', True)], time=True)
    block = seq.blocks[0]
    mask = bs.attention_mask(seq)
    assert mask[block.pad_start, block.eoi - 1] and not mask[block.pad_start, block.eoi]


def test_conversation_trains_only_the_answer_and_its_end(enc):
    seq = bs.conversation(enc, [('text', 'ask', False), ('text', 'reply', True)])
    labels = bs.ce_labels(seq)
    trained = [i for i, t in enumerate(seq.trained) if t]
    assert [seq.ids[i] for i in trained] == [1000 + ord(c) for c in 'reply'] + [IM_END_ID]
    assert (labels != -100).sum().item() == len(trained)
    assert all(labels[i - 1].item() == seq.ids[i] for i in trained)


def test_a_sampling_edit_has_no_clean_copy_and_nothing_to_hide(enc):
    seq = bs.editing(enc, [('image', (2, 2)), ('text', 'x')], (4, 4), clean_copy=False)
    assert [b.kind for b in seq.blocks] == [bs.REF, bs.NOISE] and seq.ids[-1] == EOI_ID
    mask = bs.attention_mask(seq)
    noise = seq.blocks[1]
    assert mask[noise.eoi, noise.boi]
    pos = bs.position_ids(seq)
    assert pos.shape == (3, len(seq))


def test_a_conversation_is_cut_at_max_length(enc):
    seq = bs.conversation(enc, [('text', 'a' * 50, False), ('text', 'b' * 50, True)], max_length=20)
    assert len(seq) <= 20 and seq.ids[-1] == IM_END_ID
