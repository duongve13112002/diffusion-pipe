"""The [rl] rewards tags, http/hpsv3 and custom, and tools/reward_server.py, which the http reward talks to."""

import base64
import csv
import importlib.util
import io
import json
import math
import os
import socket
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import utils.rl.rewards.http as http_module  # noqa: E402
from utils.rl.rewards import reward_class  # noqa: E402
from utils.rl.rewards.base import COMMON_DEFAULTS, RolloutBatch, RunContext, fill_table  # noqa: E402
from utils.rl.rewards.custom import CustomReward  # noqa: E402
from utils.rl.rewards.endpoints import EndpointError, EndpointRefused  # noqa: E402
from utils.rl.rewards.http import HTTPReward, encode_image, spread_frames  # noqa: E402
from utils.rl.rewards.tags import SURE, TagReward, caption_tags, evidence, read_vocabulary, square  # noqa: E402

spec = importlib.util.spec_from_file_location('reward_server', REPO / 'tools' / 'reward_server.py')
reward_server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reward_server)

CONTEXT = RunContext(device=torch.device('cpu'))


def picture(value, height=16, width=16, frames=1):
    return torch.full((frames, height, width, 3), value, dtype=torch.uint8)


def make_batch(images, captions=None, references=None):
    count = len(images)
    return RolloutBatch(images=images, captions=captions or [f'caption {i}' for i in range(count)],
                        groups=torch.zeros(count, dtype=torch.long),
                        references=references or [[] for _ in images], real=[None])


def table(cls, **values):
    return fill_table('test', values, cls.defaults)


def test_names_lead_to_these_classes():
    assert reward_class('hpsv3') is HTTPReward and reward_class('http') is HTTPReward
    assert reward_class('tags') is TagReward and reward_class('custom') is CustomReward


@pytest.mark.parametrize('frames, count, expected', [(1, 4, [0]), (3, 4, [0, 1, 2]), (81, 1, [40]), (9, 3, [1, 4, 7]),
                                                     (81, 4, [10, 30, 50, 70])])
def test_spread_frames(frames, count, expected):
    assert spread_frames(frames, count) == expected


# The server side.

class FakeReward:
    """The mean brightness of the picture, in tenths, with a few ways to fail."""

    def __init__(self):
        self.seen, self.sizes = [], []

    def score(self, items):
        self.sizes.append(len(items))
        self.seen += items
        if any('explode' in item['prompt'] for item in items):
            raise RuntimeError('cannot judge this one')
        return [None if 'nothing' in item['prompt'] else np.asarray(item['image']).mean() / 10 for item in items]


@pytest.fixture
def serve():
    servers = []

    def start(reward=None, name='hpsv3', batch_size=8):
        server = reward_server.Server(('127.0.0.1', 0), name)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        server.reward = reward or FakeReward()
        server.scorer = reward_server.Scorer(server.reward, batch_size)
        server.url = f'http://127.0.0.1:{server.server_port}'
        servers.append(server)
        return server

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def http_reward(urls, key='http', **values):
    values = {'endpoints': urls, 'timeout': 10, 'max_retries': 0, 'wait_minutes': 0, **values}
    return HTTPReward(table(HTTPReward, **values), key)


def test_http_scores_in_order_over_several_requests_and_servers(serve):
    one, two = serve(), serve()
    reward = http_reward([one.url, two.url], batch_size=3)
    reward.prepare(CONTEXT)
    scores = reward.score(make_batch([picture(10 * i) for i in range(20)]))
    assert scores.dtype == torch.float32
    assert scores.tolist() == [float(i) for i in range(20)]
    prompts = [item['prompt'] for server in (one, two) for item in server.reward.seen]
    assert sorted(prompts) == sorted(f'caption {i}' for i in range(20))
    assert one.reward.seen and two.reward.seen
    assert max(one.reward.sizes + two.reward.sizes) == 3
    metrics = reward.metrics()
    assert metrics['failed'] == 0 and metrics['seconds'] > 0


def test_http_sends_references_frames_and_small_pictures(serve):
    server = serve()
    reward = http_reward([server.url], max_side=64, frames=2)
    reward.prepare(CONTEXT)
    video = torch.stack([torch.full((128, 256, 3), 10 * f, dtype=torch.uint8) for f in range(8)])
    references = [[torch.full((32, 16, 3), 7, dtype=torch.uint8), torch.full((8, 8, 3), 9, dtype=torch.uint8)], []]
    reward.score(make_batch([video, picture(50, 24, 40)], references=references))
    first, second = sorted(server.reward.seen, key=lambda item: item['prompt'])
    assert first['image'].size == (64, 32) and np.asarray(first['image'])[0, 0, 0] == 40
    assert [np.asarray(frame)[0, 0, 0] for frame in first['frames']] == [20, 60]
    assert [frame.size for frame in first['frames']] == [(64, 32)] * 2
    assert [(r.size, np.asarray(r)[0, 0, 0]) for r in first['references']] == [((16, 32), 7), ((8, 8), 9)]
    assert second['image'].size == (40, 24) and second['frames'] == [] and second['references'] == []


def test_pictures_reach_the_server_unchanged():
    pixels = torch.randint(0, 256, (20, 30, 3), dtype=torch.uint8)
    assert np.array_equal(np.asarray(reward_server.decode_picture(encode_image(pixels, 64))), pixels.numpy())
    assert np.array_equal(np.asarray(reward_server.decode_picture('data:image/png;base64,' + encode_image(pixels, 64))),
                          pixels.numpy())


def test_a_failed_item_is_nan_and_spares_its_neighbours(serve, capsys):
    server = serve()
    reward = http_reward([server.url], max_failure_ratio=0.5)
    reward.prepare(CONTEXT)
    scores = reward.score(make_batch([picture(10)] * 5, ['a', 'explode', 'b', 'nothing', 'c']))
    assert scores.isnan().tolist() == [False, True, False, True, False]
    assert scores[[0, 2, 4]].tolist() == [1, 1, 1]
    assert reward.metrics()['failed'] == pytest.approx(0.4)
    out = capsys.readouterr().out
    assert '2 of 5' in out and 'cannot judge this one' in out and 'gave no number' in out


def test_too_many_failures_stop_the_run(serve):
    server = serve()
    reward = http_reward([server.url], max_failure_ratio=0.2)
    reward.prepare(CONTEXT)
    # One failure alone, however large a share it is, does not.
    assert reward.score(make_batch([picture(10)], ['explode'])).isnan().all()
    for _ in range(3):
        reward.score(make_batch([picture(10)] * 4))
    # 3 of 17 over the last rollouts, though it is half of this one.
    reward.score(make_batch([picture(10)] * 4, ['explode', 'explode', 'b', 'c']))
    with pytest.raises(RuntimeError, match='max_failure_ratio = 0.2.*cannot judge'):
        reward.score(make_batch([picture(10)] * 4, ['explode'] * 4))


def test_applies_to_leaves_the_others_unasked(serve):
    server = serve()
    images, references = [picture(10), picture(20)], [[], [picture(1)[0]]]
    for applies_to, expected in (('reference', [None, 2]), ('no_reference', [1, None]), ('all', [1, 2])):
        reward = http_reward([server.url], applies_to=applies_to)
        reward.prepare(CONTEXT)
        scores = reward.score(make_batch(images, references=references)).tolist()
        assert [None if math.isnan(s) else s for s in scores] == expected
        assert reward.metrics()['failed'] == 0
    assert len(server.reward.seen) == 4


def test_a_refusal_and_a_wrong_answer_raise(serve, monkeypatch):
    server = serve()
    reward = http_reward([server.url])
    reward.prepare(CONTEXT)

    def answer(status, body):
        def do_post(self):
            self.rfile.read(int(self.headers['Content-Length']))
            self.answer(status, body)
        monkeypatch.setattr(server.RequestHandlerClass, 'do_POST', do_post)

    answer(422, {'error': 'no such thing'})
    with pytest.raises(EndpointRefused, match='no such thing'):
        reward.score(make_batch([picture(1)]))
    for body, message in (({'scores': []}, 'one entry per item'), ({'scores': [{'score': 'good'}]}, 'number or null'),
                          ([1], 'one entry per item')):
        answer(200, body)
        with pytest.raises(ValueError, match=message):
            reward.score(make_batch([picture(1)]))


def test_a_dead_server_gives_nan_then_stops(serve):
    server = serve()
    reward = http_reward([server.url])
    reward.prepare(CONTEXT)
    server.shutdown()
    server.server_close()
    reward.pool.close()
    assert reward.score(make_batch([picture(1)])).isnan().all()
    with pytest.raises(RuntimeError, match='max_failure_ratio'):
        reward.score(make_batch([picture(1)] * 2))


def test_an_outage_is_waited_out(serve, monkeypatch):
    server = serve()
    reward = http_reward([server.url], wait_minutes=1)
    reward.prepare(CONTEXT)
    monkeypatch.setattr('utils.rl.rewards.endpoints.PROBE_EVERY', 0.05)
    scorer, server.scorer = server.scorer, None
    threading.Timer(0.5, lambda: setattr(server, 'scorer', scorer)).start()
    assert reward.score(make_batch([picture(30)])).tolist() == [3.0]
    assert reward.metrics()['failed'] == 0


def test_prepare_waits_for_a_loading_server(serve, monkeypatch, capsys):
    monkeypatch.setattr('utils.rl.rewards.endpoints.PROBE_EVERY', 0.05)
    server = serve()
    scorer, server.scorer = server.scorer, None
    with pytest.raises(EndpointError, match='reward_server.py'):
        http_reward([server.url]).prepare(CONTEXT)
    threading.Timer(0.4, lambda: setattr(server, 'scorer', scorer)).start()
    http_reward([server.url], wait_minutes=1).prepare(CONTEXT)
    assert capsys.readouterr().out.count('waiting up to 1 minutes') == 1


def test_prepare_does_not_wait_for_another_kind_of_server(serve, monkeypatch):
    server = serve()
    monkeypatch.setattr(server.RequestHandlerClass, 'do_GET', lambda self: self.answer(404, {'error': 'not here'}))
    with pytest.raises(EndpointError, match='not here'):
        http_reward([server.url], wait_minutes=5).prepare(CONTEXT)
    monkeypatch.setattr(server.RequestHandlerClass, 'do_GET', lambda self: self.answer(200, {'name': 'x', 'ready': False}))
    with pytest.raises(EndpointError, match='not ready yet'):
        http_reward([server.url]).prepare(CONTEXT)


def test_prepare_tells_different_rewards_apart(serve):
    hps, edit = serve(name='hpsv3'), serve(name='editscore')
    with pytest.raises(ValueError, match='same reward'):
        http_reward([hps.url, edit.url]).prepare(CONTEXT)
    with pytest.raises(ValueError, match='says it is \'editscore\''):
        http_reward([edit.url], key='hpsv3').prepare(CONTEXT)
    http_reward([hps.url], key='hpsv3').prepare(CONTEXT)
    http_reward([edit.url]).prepare(CONTEXT)


def test_a_late_server_of_another_reward_is_found_out(serve):
    server = serve(name='hpsv3')
    reward = http_reward([server.url])
    reward.prepare(CONTEXT)
    server.name = 'editscore'
    with pytest.raises(ValueError, match="'editscore', the others 'hpsv3'"):
        reward.score(make_batch([picture(1)]))


def test_http_names_and_floor():
    reward = http_reward('http://127.0.0.1:1', name='taste')
    assert reward.name == 'taste' and reward.std_floor == 0.1
    assert http_reward(['http://127.0.0.1:1'], key='hpsv3').name == 'hpsv3'


@pytest.mark.parametrize('values, message', [
    ({'endpoints': []}, 'endpoints'), ({'endpoints': 5}, 'endpoints'), ({'endpoints': ['127.0.0.1:9000']}, 'endpoint'),
    ({'batch_size': 0}, 'batch_size'), ({'batch_size': 2.5}, 'batch_size'), ({'max_side': 8}, 'max_side'),
    ({'frames': 0}, 'frames'), ({'timeout': 0}, 'timeout'), ({'timeout': '9'}, 'timeout'),
    ({'max_retries': -1}, 'max_retries'),
    ({'max_concurrent': 0}, 'max_concurrent'), ({'max_failure_ratio': 1.5}, 'max_failure_ratio'),
    ({'wait_minutes': -1}, 'wait_minutes'), ({'name': 3}, 'name'), ({'weight': -1}, 'weight'),
    ({'max_failure_ratio': float('nan')}, 'max_failure_ratio')])
def test_http_refuses_what_makes_no_sense(values, message):
    with pytest.raises(ValueError, match=message):
        HTTPReward(table(HTTPReward, **{'endpoints': ['http://127.0.0.1:1'], **values}), 'http')


def ask(server, path, body=None):
    import httpx
    with httpx.Client(trust_env=False, timeout=10) as client:
        answer = client.get(server.url + path) if body is None else client.post(server.url + path, content=body)
    return answer.status_code, answer.json()


def test_server_answers(serve):
    server = serve(batch_size=2)
    assert ask(server, '/health') == (200, {'name': 'hpsv3', 'ready': True})
    assert ask(server, '/other')[0] == 404 and ask(server, '/other', '{}')[0] == 404
    assert ask(server, '/score', 'not json')[0] == 400 and ask(server, '/score', '{}')[0] == 400
    assert ask(server, '/score', '{"items": 3}')[0] == 400
    good = {'prompt': 'x', 'image': encode_image(picture(20)[0], 64)}
    items = [good, {'prompt': 'x', 'image': 'AAAA'}, {'prompt': 'no image'}, good, good]
    status, answer = ask(server, '/score', json.dumps({'items': items}))
    assert status == 200 and [entry['score'] for entry in answer['scores']] == [2.0, None, None, 2.0, 2.0]
    assert 'cannot be read' in answer['scores'][1]['error']
    assert server.reward.sizes == [2, 1]
    with socket.create_connection(server.server_address, timeout=10) as connection:
        connection.sendall(b'POST /score HTTP/1.1\r\nHost: x\r\n\r\n')
        assert connection.recv(100).startswith(b'HTTP/1.1 411 ')
    server.scorer = None
    assert ask(server, '/health') == (503, {'name': 'hpsv3', 'ready': False})
    assert ask(server, '/score', '{"items": []}')[0] == 503


def picture_item(prompt='p', references=0, frames=(), size=(8, 8), value=10):
    def flat(v, s=size):
        return Image.new('RGB', s, (v, v, v))
    return {'prompt': prompt, 'image': flat(value), 'references': [flat(200 + i, (16, 16)) for i in range(references)],
            'frames': [flat(v) for v in frames]}


@pytest.mark.parametrize('pictures_first', [True, False])
def test_hpsv3_backend(monkeypatch, pictures_first):
    """Works with the argument order of either release, takes the mean and not the spread, averages a video's frames."""
    class Inferencer:
        def __init__(self, config_path=None, checkpoint_path=None, device='cuda'):
            assert (config_path, checkpoint_path, device) == (None, None, 'cuda:1')

        def judge(self, prompts, image_paths):
            assert len(prompts) == len(image_paths) and all(isinstance(prompt, str) for prompt in prompts)
            assert not torch.is_grad_enabled()
            return torch.tensor([[np.asarray(image).mean() + len(prompt), 99]
                                 for prompt, image in zip(prompts, image_paths)])

        if pictures_first:
            def reward(self, image_paths, prompts):
                return self.judge(prompts, image_paths)
        else:
            def reward(self, prompts, image_paths):
                return self.judge(prompts, image_paths)

    monkeypatch.setitem(sys.modules, 'hpsv3', types.SimpleNamespace(HPSv3RewardInferencer=Inferencer))
    backend = reward_server.HPSv3(reward_server.parse_args(['--backend', 'hpsv3', '--device', 'cuda:1']))
    items = [picture_item('a', value=10), picture_item('abc', frames=(10, 20, 60)), picture_item('ab', value=50)]
    assert backend.score(items) == pytest.approx([11, 33, 52])


def test_editreward_backend(monkeypatch):
    made = {}

    class Inferencer:
        def __init__(self, **kwargs):
            made.update(kwargs)

        def reward(self, prompts, image_src, image_paths):
            assert not torch.is_grad_enabled()
            return torch.tensor([[np.asarray(src).mean() - np.asarray(new).mean(), 99]
                                 for src, new in zip(image_src, image_paths)])

    monkeypatch.setitem(sys.modules, 'EditReward', types.SimpleNamespace(EditRewardInferencer=Inferencer))
    monkeypatch.setitem(sys.modules, 'huggingface_hub', types.SimpleNamespace(snapshot_download=lambda repo: f'/hub/{repo}'))
    backend = reward_server.EditReward(reward_server.parse_args(['--backend', 'editreward']))
    assert made['config_path'] == 'config/EditReward-MiMo-VL-7B-SFT-2508.yaml'
    assert made['checkpoint_path'] == '/hub/TIGER-Lab/EditReward-MiMo-VL-7B-SFT-2508'
    # Only the first of several references is the source.
    results = reward_server.Scorer(backend, 8)._batch([picture_item(references=2), picture_item(references=0)])
    assert results[0] == {'score': 190.0}
    assert results[1]['score'] is None and 'reference' in results[1]['error']
    with pytest.raises(SystemExit, match='--config'):
        reward_server.EditReward(reward_server.parse_args(['--backend', 'editreward', '--checkpoint', 'someone/other']))


def test_editscore_backend_leaves_guesses_out(monkeypatch):
    class Judge:
        def __init__(self, **kwargs):
            self.kwargs, self.seed, self.calls = kwargs, 42, []

        def evaluate(self, pictures, instruction):
            self.calls.append((self.seed, pictures[0].size, pictures[1].size))
            answers = {42: (8.0, 'fine', 'fine'), 43: (1.0, 'fine', 'guess_if_cannot_parse | ?'), 44: (6.0, 'fine', 'fine'),
                       45: (12.5, 'fine', 'fine')}
            if instruction == 'unreadable':
                return {'overall': 5.0, 'SC_reasoning': 'guess_if_cannot_parse | ?', 'PQ_reasoning': ''}
            overall, first, second = answers[self.seed]
            return {'overall': overall, 'SC_reasoning': first, 'PQ_reasoning': second}

    monkeypatch.setitem(sys.modules, 'editscore', types.SimpleNamespace(EditScore=Judge))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '4,5')
    backend = reward_server.EditScore(reward_server.parse_args(
        ['--backend', 'editscore', '--passes', '4', '--device', 'cuda:1']))
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '5'
    assert backend.model.kwargs['num_pass'] == 1 and backend.model.kwargs['max_model_len'] == 4096
    # The random score and the one over the maximum are left out.
    assert backend.score([picture_item('edit', references=1)]) == [7.0]
    assert backend.model.calls == [(seed, (16, 16), (16, 16)) for seed in (42, 43, 44, 45)]
    backend.model.calls.clear()
    backend.score([picture_item('edit', references=1, size=(8, 24))])
    assert backend.model.calls[0][2] == (8, 24)
    with pytest.raises(reward_server.NoScore, match='no readable answer'):
        backend.score([picture_item('unreadable', references=1)])


REWARD_FILE = '''
from __future__ import annotations

import dataclasses

import numpy as np
import torch


def brightness(images, captions, references, scale=1.0):
    return [None if caption == 'skip' else float(image.mean()) * scale + 1000 * len(refs) + 10000 * (image.ndim == 4)
            for image, caption, refs in zip(images, captions, references)]


@dataclasses.dataclass
class Counter:
    start: int = 0

    def __call__(self, images, captions, references):
        self.start += 1
        return np.full(len(images), self.start)


class NotCallable:
    pass


def short(images, captions, references):
    return [1.0]


def words(images, captions, references):
    return ['good'] * len(images)


def needs_no_grad(images, captions, references):
    return [-1.5 - torch.is_grad_enabled()] * len(images)


def infinite(images, captions, references):
    return [float('inf')] * len(images)
'''


@pytest.fixture
def reward_file(tmp_path):
    path = tmp_path / 'my_reward.py'
    path.write_text(REWARD_FILE)
    return path


def custom(function, **options):
    reward = CustomReward(table(CustomReward, function=function, options=options), 'custom')
    reward.prepare(CONTEXT)
    return reward


def test_custom_function(reward_file):
    reward = custom(f'{reward_file}:brightness', scale=2.0)
    batch = make_batch([picture(10), picture(20), picture(3, frames=4)], ['a', 'skip', 'c'], [[picture(0)[0]], [], []])
    scores = reward.score(batch)
    assert scores.dtype == torch.float32
    assert scores[0] == 1020 and scores[1].isnan() and scores[2] == 10006
    assert reward.metrics()['failed'] == pytest.approx(1 / 3)
    reward.applies_to = 'reference'
    assert reward.score(batch).isnan().tolist() == [False, True, True] and reward.metrics()['failed'] == 0


def test_custom_class_is_made_once(reward_file):
    reward = custom(f'{reward_file}:Counter', start=5)
    batch = make_batch([picture(0)] * 2)
    assert reward.score(batch).tolist() == [6, 6] and reward.score(batch).tolist() == [7, 7]


def test_custom_from_a_package(reward_file, monkeypatch):
    monkeypatch.syspath_prepend(reward_file.parent)
    assert custom('my_reward:Counter').score(make_batch([picture(0)] * 3)).tolist() == [1, 1, 1]
    sys.modules.pop('my_reward')


def test_custom_mistakes_are_named(reward_file):
    for spec in ('', 'name', '/nowhere/file.py:score', f'{reward_file}:', 5):
        with pytest.raises(ValueError, match='function'):
            CustomReward(table(CustomReward, function=spec), 'custom')
    with pytest.raises(ValueError, match='name must be'):
        CustomReward(table(CustomReward, function='a:b', name=1), 'custom')
    assert CustomReward(table(CustomReward, function='a:b', name='mine'), 'custom').name == 'mine'
    assert CustomReward(table(CustomReward, function='a:b'), 'custom2').name == 'custom2'
    with pytest.raises(ValueError, match='options'):
        CustomReward(table(CustomReward, function='a:b', options=[1]), 'custom')
    with pytest.raises(ValueError, match='captions'):
        CustomReward(table(CustomReward, function='a:b', options={'captions': 1}), 'custom')
    with pytest.raises(ValueError, match='no function or class'):
        custom(f'{reward_file}:missing')
    with pytest.raises(ValueError, match='does not take'):
        custom(f'{reward_file}:brightness', size=3)
    with pytest.raises(ValueError, match='does not take'):
        custom(f'{reward_file}:Counter', size=3)
    with pytest.raises(ValueError, match='without __call__'):
        custom(f'{reward_file}:NotCallable')
    batch = make_batch([picture(0)] * 2)
    with pytest.raises(ValueError, match='one number per image'):
        custom(f'{reward_file}:short').score(batch)
    with pytest.raises(ValueError, match='number or None'):
        custom(f'{reward_file}:words').score(batch)
    assert custom(f'{reward_file}:needs_no_grad').score(batch).tolist() == [-1.5, -1.5]
    assert custom(f'{reward_file}:infinite').score(batch).isnan().all()


def test_the_server_takes_the_same_function(reward_file, monkeypatch, capsys):
    """main() end to end: --backend custom, asked by the http reward."""
    servers = []

    class Recorded(reward_server.Server):
        def __init__(self, *args):
            super().__init__(*args)
            servers.append(self)

    monkeypatch.setattr(reward_server, 'Server', Recorded)
    thread = threading.Thread(target=reward_server.main, daemon=True, args=(
        ['--backend', 'custom', '--port', '0', '--function', f'{reward_file}:brightness', '--options', '{"scale": 2}',
         '--name', 'mine'],))
    thread.start()
    while not servers:
        thread.join(0.01)
    reward = http_reward([f'http://127.0.0.1:{servers[0].server_port}'], wait_minutes=1, max_failure_ratio=1)
    reward.prepare(CONTEXT)
    scores = reward.score(make_batch([picture(10), picture(20), picture(3, frames=2)], ['a', 'skip', 'c'],
                                     [[picture(0)[0]], [], []]))
    assert scores[0] == 1020 and scores[1].isnan() and scores[2] == 10006
    servers[0].shutdown()
    thread.join(5)
    assert not thread.is_alive()
    servers[0].server_close()
    out = capsys.readouterr().out
    assert out.count('is ready on') == 1 and 'mine is ready on http://127.0.0.1:' in out


def test_a_missing_package_is_named(monkeypatch):
    for name, package in (('hpsv3', 'hpsv3'), ('editreward', 'EditReward'), ('editscore', 'editscore')):
        monkeypatch.setitem(sys.modules, package, None)
        monkeypatch.setitem(sys.modules, 'huggingface_hub', types.SimpleNamespace(snapshot_download=lambda repo: repo))
        with pytest.raises(SystemExit, match='environment of its own.*pip install'):
            reward_server.main(['--backend', name, '--port', '0'])


def test_try_out():
    class Reward(FakeReward):
        def score(self, items):
            assert all(item['references'] for item in items)
            return [-float(np.asarray(item['image']).std()) for item in items]

    assert 'WARNING' not in reward_server.try_out(reward_server.Scorer(Reward(), 8))

    class Broken(FakeReward):
        def score(self, items):
            raise RuntimeError('wrong transformers')

    with pytest.raises(SystemExit, match='wrong transformers'):
        reward_server.try_out(reward_server.Scorer(Broken(), 8))


# The tagger. Its tag list is a small one with the hard cases of the real one.

TAGS = [('general', 9), ('sensitive', 9), ('1girl', 0), ('solo', 0), ('long_hair', 0), ('hat', 0), ('smile', 0), (':d', 0),
        (':3', 0), ('>:)', 0), ('^_^', 0), ('\\m/', 0), ("jack-o'-lantern", 0), ('bow_(weapon)', 0), ('watermark', 0),
        ('artist_name', 0), ('twitter_username', 0), ('sample_watermark', 0), ('...', 0), ('x', 0),
        ('artoria_pendragon_(fate)', 4), ('2b_(nier:automata)', 4), ('hatsune_miku', 4), ('name_tag', 0)]
NUMBER = {name: i for i, (name, _) in enumerate(TAGS)}


@pytest.fixture
def tag_file(tmp_path):
    path = tmp_path / 'selected_tags.csv'
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['tag_id', 'name', 'category', 'count'])
        writer.writerows([i, name, category, 100] for i, (name, category) in enumerate(TAGS))
    return path


@pytest.mark.parametrize('caption, expected', [
    ('1girl, solo, long hair', ['1girl', 'solo', 'long_hair']),
    ('1girl,solo,long_hair', ['1girl', 'solo', 'long_hair']),
    ('1Girl,  Long   Hair ,solo, solo', ['1girl', 'long_hair', 'solo']),
    ('Special: 1girl, solo', ['1girl', 'solo']),
    ('Characters: hatsune miku\nTags: 1girl, hat\n\nA girl smiles.', ['hatsune_miku', '1girl', 'hat']),
    ('artoria pendragon \\(fate\\), solo', ['artoria_pendragon_(fate)', 'solo']),
    ('artoria pendragon (fate), solo', ['artoria_pendragon_(fate)', 'solo']),
    ('(artoria pendragon \\(fate\\):1.2), solo', ['artoria_pendragon_(fate)', 'solo']),
    ('(artoria pendragon (fate):1.2), solo', ['artoria_pendragon_(fate)', 'solo']),
    ('2b (nier:automata), (2b_(nier:automata):0.8)', ['2b_(nier:automata)']),
    ('(long hair:1.2), ((smile)), [hat], {solo}, 1girl:.9', ['long_hair', 'smile', 'hat', 'solo', '1girl']),
    ('(long hair, smile:1.2), solo', ['long_hair', 'smile', 'solo']),
    ('[hat], solo', ['hat', 'solo']),
    (':d, :3, >:), ^_^, \\m/, ...', [':d', ':3', '>:)', '^_^', '\\m/', '...']),
    ('(:3:1.3), (>:):1.1)', [':3', '>:)']),
    ('jack-o\u2019-lantern, bow (weapon)', ["jack-o'-lantern", 'bow_(weapon)']),
    ('1girl, she says: hat, solo', ['1girl', 'solo']),
    ('1girl\uff0csolo\u3001hat', ['1girl', 'solo', 'hat']),
    ('1girl, solo BREAK hat, smile.', ['1girl', 'solo', 'hat', 'smile']),
    # Not in the tagger's list, ratings, quality, and what is stamped on pictures.
    ('masterpiece, best quality, general, sensitive, watermark, artist name, twitter username, sample watermark, hat',
     ['hat']),
    ('name tag, tag', ['name_tag']),
    # Sentences name no tags, not even with the words in them.
    ('A girl with long hair wears a hat and has a big smile on her face. She is solo.', []),
    ('{"tags": ["1girl", "long hair"], "elements": [{"desc": "a hat", "box": [0, 1]}, {"tags": "smile, solo"}]}',
     ['1girl', 'long_hair', 'smile', 'solo']),
    ('["1girl", "hat"]', ['1girl', 'hat']),
    ('{"prompt": "1girl, solo", "negative_prompt": "hat, smile", "negativePrompt": "long hair"}', ['1girl', 'solo']),
    ('1girl, solo\nNegative prompt: hat, smile\nSteps: 20, hat', ['1girl', 'solo']),
    ('{"tags": {"1girl": 0.99, "hat": 0.4}}', ['1girl', 'hat']),
    ('', []),
])
def test_caption_tags(tag_file, caption, expected):
    _, vocabulary, _ = read_vocabulary(tag_file)
    assert [TAGS[i][0] for i in caption_tags(caption, vocabulary)] == expected


def test_vocabulary(tag_file):
    names, vocabulary, drawn = read_vocabulary(tag_file)
    assert names == [name for name, _ in TAGS]
    assert vocabulary['long_hair'] == NUMBER['long_hair'] and 'general' not in vocabulary and 'watermark' not in vocabulary
    # A watermark the caption does not name is something extra; a rating is not.
    assert NUMBER['watermark'] in drawn and NUMBER['general'] not in drawn and len(drawn) == len(TAGS) - 2


def test_square_pads_with_white_and_keeps_the_middle():
    pixels = torch.zeros((10, 20, 3), dtype=torch.uint8)
    pixels[..., 0] = 200
    out = square(pixels, 20)
    assert out.shape == (20, 20, 3)
    assert (out[:5] == 255).all() and (out[15:] == 255).all() and (out[5:15] == [200, 0, 0]).all()
    assert square(pixels, 8).shape == (8, 8, 3)
    tall = square(pixels.transpose(0, 1), 20)
    assert (tall[:, :5] == 255).all() and (tall[:, 5:15] == [200, 0, 0]).all()


def test_evidence_is_bounded():
    values = evidence(torch.tensor([-30.0, -SURE, 0.0, 2.0, SURE, 30.0]))
    assert values.tolist() == [0, 0, 0.5, 0.75, 1, 1]


class FakeTagger(torch.nn.Module):
    """Its log-odds are written in the picture: tag k is seen when the k-th value of the blue channel's first row is over
    the middle, which only works when the picture arrives in blue, green, red and in the right range."""

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(8.0))
        self.num_classes = len(TAGS)
        self.pretrained_cfg = {'input_size': [3, 32, 32], 'mean': [0.5] * 3, 'std': [0.5] * 3}
        self.batches = []

    def forward(self, x):
        assert x.shape[1:] == (3, 32, 32) and x.abs().max() <= 1.01 and x.dtype == self.scale.dtype
        assert not self.training and not torch.is_grad_enabled()
        self.batches.append(len(x))
        return x[:, 0, 0, :len(TAGS)] * self.scale


def painted(log_odds, frames=1):
    """A picture FakeTagger gives these log-odds for; -8 for the other tags."""
    image = torch.zeros((frames, 32, 32, 3), dtype=torch.uint8)
    for name, value in log_odds.items():
        image[:, 0, NUMBER[name], 2] = round((value / 8 + 1) / 2 * 255)
    return image


@pytest.fixture
def tagger(tag_file, monkeypatch):
    folder = tag_file.parent
    (folder / 'config.json').write_text('{}')
    (folder / 'model.safetensors').write_text('')
    model, calls = FakeTagger(), []

    def create_model(name, pretrained=False):
        calls.append((name, pretrained))
        return model.train()

    monkeypatch.setitem(sys.modules, 'timm', types.SimpleNamespace(create_model=create_model, __version__='1.0.32'))

    def make(**values):
        reward = TagReward(table(TagReward, path=str(folder), **values), 'tags')
        reward.prepare(CONTEXT)
        assert calls[-1] == (f'local-dir:{folder}', True)
        return reward

    make.model, make.folder = model, folder
    return make


def test_tag_scores(tagger):
    reward = tagger(batch_size=2)
    images = [painted({'1girl': 7, 'hat': 7}), painted({'1girl': 7}), painted({}),
              painted({'1girl': 2, 'hat': -2, 'solo': 7})]
    scores = reward.score(make_batch(images, ['1girl, hat'] * 4))
    assert scores.dtype == torch.float32
    assert scores.tolist() == pytest.approx([1, 0.5, 0, 0.5], abs=0.01)
    assert tagger.model.batches == [2, 2]
    metrics = reward.metrics()
    assert metrics['scored'] == 1 and metrics['tags_per_caption'] == 2
    assert metrics['tags_found'] == pytest.approx((1 + 0.5 + 0 + 0.5) / 4)
    assert metrics['extra_tags'] == pytest.approx((1 / 3) / 4, abs=0.01)
    assert not any(p.requires_grad for p in tagger.model.parameters())


def test_tags_of_red_pictures_are_not_read_from_blue(tagger):
    reward = tagger()
    image = painted({'1girl': 7, 'hat': 7}).flip(-1)
    assert reward.score(make_batch([image], ['1girl, hat'])).item() == pytest.approx(0, abs=0.01)


def test_captions_without_enough_tags_are_nan(tagger, capsys):
    reward = tagger()
    image = painted({'1girl': 7, 'hat': 7})
    captions = ['A girl in a hat.', '1girl', '1girl, hat', '']
    assert reward.score(make_batch([image] * 4, captions)).isnan().tolist() == [True, True, False, True]
    assert reward.metrics()['scored'] == 0.25
    reward.score(make_batch([image], ['none']))
    assert reward.metrics() == {'scored': 0}
    assert capsys.readouterr().out.count('only 1 of 4 images') == 1
    assert tagger(min_tags=1).score(make_batch([image], ['1girl'])).item() == pytest.approx(1)
    assert tagger(applies_to='reference').score(make_batch([image], ['1girl, hat'])).isnan().all()


def test_extra_tags_cost_only_when_asked(tagger):
    clean, busy = painted({'1girl': 7, 'hat': 7}), painted({'1girl': 7, 'hat': 7, 'smile': 7, 'watermark': 7, 'general': 7})
    batch = make_batch([clean, busy], ['1girl, hat'] * 2)
    assert tagger().score(batch).tolist() == pytest.approx([1, 1], abs=0.01)
    # Two unnamed tags next to two named ones: a share of one half. The rating is none of them.
    assert tagger(extra_tags_penalty=0.4).score(batch).tolist() == pytest.approx([1, 0.8], abs=0.01)
    # Under the confidence limit nothing is extra.
    unsure = painted({'1girl': 7, 'hat': 7, 'smile': -0.1})
    assert tagger(extra_tags_penalty=0.4).score(make_batch([unsure], ['1girl, hat'])).item() == pytest.approx(1, abs=0.001)


def test_tags_of_a_video_are_averaged_over_its_frames(tagger):
    video = painted({}, frames=9)
    video[4] = painted({'1girl': 7, 'hat': 7})[0]
    batch = make_batch([video], ['1girl, hat'])
    assert tagger(frames=1).score(batch).item() == pytest.approx(1, abs=0.01)
    assert tagger(frames=3).score(batch).item() == pytest.approx(1 / 3, abs=0.01)


def test_tags_mistakes_are_named(tagger, monkeypatch, tmp_path):
    for values in ({'path': '/nowhere'}, {'path': ''}, {'min_tags': 0}, {'batch_size': 0}, {'dtype': 'int8'}, {'frames': 0},
                   {'extra_tags_penalty': -0.1}):
        with pytest.raises(ValueError, match=next(iter(values))):
            TagReward(table(TagReward, **values), 'tags')
    TagReward(table(TagReward), 'tags')
    tagger.model.num_classes = 5
    with pytest.raises(ValueError, match='selected_tags.csv'):
        tagger()
    (tagger.folder / 'config.json').unlink()
    with pytest.raises(ValueError, match='has no config.json'):
        tagger()
    monkeypatch.setitem(sys.modules, 'timm', None)
    with pytest.raises(ImportError, match='pip install -U timm'):
        tagger()


def test_an_old_timm_is_named(tagger, monkeypatch):
    def create_model(name, pretrained=False):
        raise RuntimeError(f'Unknown model ({name})')

    monkeypatch.setitem(sys.modules, 'timm', types.SimpleNamespace(create_model=create_model, __version__='1.0.9'))
    with pytest.raises(ImportError, match='1.0.16.*1.0.9'):
        tagger()


def test_a_tagger_from_the_hub_is_downloaded_without_its_other_formats(tagger, monkeypatch):
    asked = {}

    def snapshot_download(repo, allow_patterns=None):
        asked.update(repo=repo, files=allow_patterns)
        return str(tagger.folder)

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, 'snapshot_download', snapshot_download)
    TagReward(table(TagReward), 'tags').prepare(CONTEXT)
    assert asked == {'repo': 'SmilingWolf/wd-eva02-large-tagger-v3',
                     'files': ['config.json', 'model.safetensors', 'selected_tags.csv']}


def test_a_real_timm_model_loads(tag_file):
    """With the timm package: a small random network in the layout of the wd taggers."""
    timm = pytest.importorskip('timm')
    from safetensors.torch import save_file
    folder = tag_file.parent
    args = {'img_size': 32, 'class_token': False, 'global_pool': 'avg', 'fc_norm': False, 'act_layer': 'gelu_tanh',
            'depth': 1}
    (folder / 'config.json').write_text(json.dumps({
        'architecture': 'vit_tiny_patch16_224', 'num_classes': len(TAGS), 'model_args': args,
        'pretrained_cfg': {'input_size': [3, 32, 32], 'mean': [0.5] * 3, 'std': [0.5] * 3, 'num_classes': len(TAGS)}}))
    network = timm.create_model('vit_tiny_patch16_224', num_classes=len(TAGS), **args).eval()
    save_file(network.state_dict(), folder / 'model.safetensors')
    reward = TagReward(table(TagReward, path=str(folder)), 'tags')
    reward.prepare(CONTEXT)
    image = torch.randint(0, 256, (1, 32, 32, 3), dtype=torch.uint8)
    with torch.no_grad():
        expected = network(image[0].flip(-1).permute(2, 0, 1)[None] / 127.5 - 1)
    assert torch.allclose(reward._logits([image[0]]), expected, atol=1e-5)


def test_every_default_is_a_known_key():
    for cls in (TagReward, HTTPReward, CustomReward):
        assert not set(cls.defaults) & set(COMMON_DEFAULTS)
        assert cls.defaults['std_floor'] == cls.std_floor


def test_server_needs_nothing_of_the_repository():
    source = (REPO / 'tools' / 'reward_server.py').read_text()
    assert 'from utils' not in source and 'import utils' not in source


def test_decode_refuses_garbage():
    with pytest.raises(Exception):
        reward_server.decode_picture('!!!')
    buffer = io.BytesIO()
    Image.new('RGBA', (4, 4), (1, 2, 3, 255)).save(buffer, 'PNG')
    assert reward_server.decode_picture(base64.b64encode(buffer.getvalue()).decode()).mode == 'RGB'


def test_references_are_encoded_once_per_prompt(serve, monkeypatch):
    server = serve()
    reward = http_reward([server.url], batch_size=2)
    reward.prepare(CONTEXT)
    encoded, encode = [], http_module.encode_image
    monkeypatch.setattr(http_module, 'encode_image', lambda pixels, side: encoded.append(1) or encode(pixels, side))
    shared = [torch.full((8, 8, 3), 9, dtype=torch.uint8), torch.full((8, 8, 3), 5, dtype=torch.uint8)]
    assert reward.score(make_batch([picture(i) for i in range(6)], references=[shared] * 6)).isfinite().all()
    assert len(encoded) == 6 + 2


def test_a_late_server_of_another_reward_gets_no_work(serve, capsys):
    good, late = serve(), serve(name='other')
    scorer, late.scorer = late.scorer, None
    reward = http_reward([good.url, late.url], batch_size=1)
    reward.prepare(CONTEXT)
    late.scorer = scorer
    reward.pool.cooldown = 0
    reward.pool._rests_until[late.url] = 0
    assert reward.score(make_batch([picture(10)] * 12)).tolist() == [1.0] * 12
    assert "it serves 'other', the others 'hpsv3'" in capsys.readouterr().out and not late.reward.seen


def test_a_server_drops_the_request_of_a_client_that_has_gone(serve):
    class Slow(FakeReward):
        def score(self, items):
            time.sleep(0.3)
            return super().score(items)

    server = serve(Slow())
    impatient = http_reward([server.url], timeout=0.1, batch_size=1, max_concurrent=4, max_failure_ratio=1)
    impatient.pool.wait_until_alive = lambda *a: None
    impatient.prepare(CONTEXT)
    impatient.score(make_batch([picture(1)] * 4))
    impatient.pool.close()
    patient = http_reward([server.url], timeout=30)
    patient.prepare(CONTEXT)
    started = time.monotonic()
    assert patient.score(make_batch([picture(20)])).tolist() == [2.0]
    # The one under way, then ours: not the three behind it.
    assert time.monotonic() - started < 1.1 and len(server.reward.seen) <= 2


def test_a_custom_function_cannot_change_the_pictures_of_the_others(tmp_path):
    (tmp_path / 'mine.py').write_text('def f(images, captions, references):\n    for i, r in zip(images, references):\n'
                                      '        i[...] = 0\n        r[0][...] = 0\n    return [1.0] * len(images)\n')
    reward = custom(f'{tmp_path}/mine.py:f')
    reward.prepare(CONTEXT)
    batch = make_batch([picture(9)], references=[[torch.full((8, 8, 3), 9, dtype=torch.uint8)]])
    assert reward.score(batch).tolist() == [1.0]
    assert (batch.images[0] == 9).all() and (batch.references[0][0] == 9).all()


@pytest.mark.parametrize('kind', ['candor', 'adversarial', 'vlm', 'tags', 'http', 'custom'])
@pytest.mark.parametrize('values, message', [
    ({'weight': '2'}, "weight must be a number, got '2'"), ({'weight': True}, 'weight must be a number'),
    ({'weight': [2]}, 'weight must be a number'), ({'std_floor': 'x'}, 'std_floor must be')])
def test_every_reward_checks_what_all_of_them_have(kind, values, message):
    cls = reward_class(kind)
    needed = {'vlm': {'path': 'x'}, 'http': {'endpoints': ['http://a']}, 'custom': {'function': 'a:b'}}.get(kind, {})
    assert cls(fill_table(kind, {**needed, 'std_floor': 0.5}, cls.defaults), kind).std_floor == 0.5
    with pytest.raises(ValueError, match=f'{kind}.*{message}'):
        cls(fill_table(kind, {**needed, **values}, cls.defaults), kind)
