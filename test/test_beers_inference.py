"""tools/beers_inference.py on a tiny random checkpoint: text to image, editing and text answers, with an adapter, and the
command line."""

import sys

import pytest
import torch
from PIL import Image

from models import beers
from test import beers_fixtures as fx
from test.test_beers_pipeline import single_process  # noqa: F401

from tools import beers_inference as inference


@pytest.fixture
def ckpt(tmp_path, monkeypatch):
    fx.write_checkpoint(tmp_path / 'ckpt')
    monkeypatch.setattr('transformers.AutoTokenizer', fx.FakeTokenizer, raising=False)
    return tmp_path / 'ckpt'


def runner(path, **kwargs):
    return inference.Runner(path, device='cpu', dtype=torch.float32, **kwargs)


def test_text_to_image_is_reproducible_and_seeded(ckpt):
    r = runner(ckpt)
    a = r.generate_image('a red fox', width=64, height=96, seed=3, steps=3)
    b = r.generate_image('a red fox', width=64, height=96, seed=3, steps=3)
    c = r.generate_image('a red fox', width=64, height=96, seed=4, steps=3)
    assert a.size == (64, 96) and a.mode == 'RGB'
    assert list(a.getdata()) == list(b.getdata()) and list(a.getdata()) != list(c.getdata())


def test_cfg_one_skips_the_unconditional_pass_and_ssg_runs(ckpt):
    r = runner(ckpt)
    plain = r.generate_image('x', width=64, height=64, steps=2, cfg=1.0)
    guided = r.generate_image('x', width=64, height=64, steps=2, cfg=4.0)
    ssg = r.generate_image('x', width=64, height=64, steps=2, cfg=1.0, ssg=2.0)
    assert list(plain.getdata()) != list(guided.getdata()) and list(plain.getdata()) != list(ssg.getdata())


def test_editing_with_references(ckpt, tmp_path):
    r = runner(ckpt)
    Image.new('RGB', (96, 64), (200, 10, 10)).save(tmp_path / 'ref.png')
    out = r.generate_image('make it blue', [tmp_path / 'ref.png'], steps=2)
    assert out.size == (96, 64)
    twice = r.generate_image('<image> and <image>', [tmp_path / 'ref.png', Image.new('RGB', (64, 64))], width=64,
                             height=64, steps=2, image_cfg=1.5)
    assert twice.size == (64, 64)


def test_the_sides_must_be_multiples_of_32(ckpt):
    with pytest.raises(ValueError, match='multiples of 32'):
        runner(ckpt).generate_image('x', width=70, height=64, steps=1)


def test_text_answers_are_greedy_and_stop_at_the_budget(ckpt):
    r = runner(ckpt)
    first = r.answer('hello', max_new_tokens=5)
    assert first == r.answer('hello', max_new_tokens=5) and len(first) <= 5
    with_image = r.answer('what is it', [Image.new('RGB', (64, 64))], max_new_tokens=3)
    assert isinstance(with_image, str)
    sampled = r.answer('hello', max_new_tokens=4, temperature=1.0, top_p=0.9, seed=1)
    assert sampled == r.answer('hello', max_new_tokens=4, temperature=1.0, top_p=0.9, seed=1)


def test_answer_matches_the_full_forward(ckpt):
    """The first greedy token is the argmax of the output projection at the last prompt position."""
    r = runner(ckpt)
    from models import beers_data as bd
    item = bd.prompt_item(r.encoder, 'hello', [], time=True)
    out, final = r._run([item])
    logits = final.norm(out[0])[0, -1] @ r.lm_head.T
    first = r.answer('hello', max_new_tokens=1)
    token = int(logits.argmax())
    assert first == (r.tokenizer.decode([token]) if token != inference.bm.IM_END_ID else '')


def test_the_layout_of_understanding_images_follows_the_checkpoint_name(tmp_path, monkeypatch):
    fx.write_checkpoint(tmp_path / 'Beers-SFT')
    fx.write_checkpoint(tmp_path / 'Beers-CPT')
    monkeypatch.setattr('transformers.AutoTokenizer', fx.FakeTokenizer, raising=False)
    assert runner(tmp_path / 'Beers-SFT').und_time_token is False
    assert runner(tmp_path / 'Beers-CPT').und_time_token is True
    assert runner(tmp_path / 'Beers-SFT', und_time_token=True).und_time_token is True


def test_an_adapter_is_merged_with_its_heads(ckpt, tmp_path, monkeypatch):
    path = ckpt
    pipe = fx.make_pipeline(path, monkeypatch)
    adapter = {'type': 'lora', 'rank': 4, 'alpha': 4, 'dropout': 0.0, 'dtype': torch.float32}
    pipe.config['adapter'] = adapter
    pipe.configure_adapter(dict(adapter))
    with torch.no_grad():
        for p in pipe.transformer.parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p) * 0.1)
    save = tmp_path / 'adapter'
    save.mkdir()
    state = {p.original_name.replace('.default', '').replace('.modules_to_save', ''): p.detach().clone()
             for p in pipe.transformer.parameters() if p.requires_grad}
    pipe.save_adapter(save, state)
    base = runner(path).generate_image('x', width=64, height=64, steps=2)
    merged = runner(path, adapter=save).generate_image('x', width=64, height=64, steps=2)
    assert list(base.getdata()) != list(merged.getdata())


def test_the_command_line(ckpt, tmp_path, monkeypatch, capsys):
    prompts = tmp_path / 'prompts.txt'
    prompts.write_text('a fox\n\nan owl\n')
    out = tmp_path / 'out'
    inference.main(['t2i', '--model', str(ckpt), '--prompts-file', str(prompts), '--output', str(out), '--width', '64',
                    '--height', '64', '--steps', '2', '--num-images', '2', '--device', 'cpu', '--dtype', 'fp32'])
    assert sorted(p.name for p in out.glob('*.png')) == ['0000_s0.png', '0000_s1.png', '0001_s0.png', '0001_s1.png']
    Image.new('RGB', (64, 64)).save(tmp_path / 'in.png')
    inference.main(['chat', '--model', str(ckpt), '--prompt', 'what?', '--image', str(tmp_path / 'in.png'),
                    '--output', str(out), '--max-new-tokens', '2', '--device', 'cpu', '--dtype', 'fp32'])
    assert (out / 'answers_rank0.txt').read_text().startswith('[0] what?')
    with pytest.raises(SystemExit):
        inference.main(['edit', '--model', str(ckpt), '--prompt', 'x', '--output', str(out), '--device', 'cpu'])


def test_each_process_takes_every_world_size_th_prompt(ckpt, tmp_path, monkeypatch):
    monkeypatch.setenv('WORLD_SIZE', '2')
    monkeypatch.setenv('RANK', '1')
    out = tmp_path / 'out'
    inference.main(['t2i', '--model', str(ckpt), '--prompt', 'a', '--prompt', 'b', '--prompt', 'c', '--output', str(out),
                    '--width', '32', '--height', '32', '--steps', '1', '--device', 'cpu', '--dtype', 'fp32'])
    assert [p.name for p in out.glob('*.png')] == ['0001_s0.png']


def test_an_edit_runs_the_image_only_branch_and_a_text_to_image_does_not(ckpt, monkeypatch):
    r = runner(ckpt)
    seen = []
    real = inference.beers_sampling.sample

    def spy(*args, **kwargs):
        seen.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(inference.beers_sampling, 'sample', spy)
    r.generate_image('x', width=32, height=32, steps=1)
    r.generate_image('x', [Image.new('RGB', (32, 32))], steps=1)
    assert seen[0]['image_only_fn'] is None and seen[1]['image_only_fn'] is not None
