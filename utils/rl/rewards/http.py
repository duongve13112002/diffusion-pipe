"""Rewards computed by a server of its own: HPSv3 ([rl.hpsv3]) and anything else that speaks the same small protocol
([[rl.http]]). The packages of such models pin versions that do not go with this repository's, so they live in their own
Python environment; tools/reward_server.py serves the known ones and your own function.

    GET  /health -> {"name": "hpsv3", "ready": true}
    POST /score  {"items": [{"prompt": "...", "image": "<base64 PNG>", "references": ["<base64 PNG>", ...],
                             "frames": ["<base64 PNG>", ...]}]}
              -> {"scores": [{"score": 3.2}, {"score": null, "error": "why"}]}

One score per item, in the order of the items. "frames" is only there for a video, whose "image" is its middle frame."""

import base64
import collections
import io
import math
import threading
import time

import numpy as np
import torch
from PIL import Image

from utils.rl.rewards.base import Reward
from utils.rl.rewards.endpoints import EndpointError, EndpointPool, EndpointRefused

# The share of failed images is judged over this many rollouts, so that one hiccup in a small rollout does not stop a run.
FAILURE_WINDOW = 5
WAIT_BETWEEN_CHECKS = 5.0


def spread_frames(frames, count):
    """The numbers of `count` frames spread evenly over a video of `frames`: the middles of `count` equal parts (one: the
    middle frame). All of them when there are no more."""
    count = min(count, frames)
    return [int((i + 0.5) * frames / count) for i in range(count)]


def wanted(reward, batch):
    """The numbers of the images `applies_to` lets a reward score."""
    if reward.applies_to == 'all':
        return list(range(len(batch)))
    return [i for i, references in enumerate(batch.references) if bool(references) == (reward.applies_to == 'reference')]


def whole_number(name, key, value, least):
    if isinstance(value, bool) or not isinstance(value, int) or value < least:
        raise ValueError(f'{name}: {key} must be a whole number of at least {least}, got {value!r}')
    return value


def number_between(name, key, value, least, most=math.inf):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not least <= value <= most:
        limits = f'of at least {least:g}' if most == math.inf else f'from {least:g} to {most:g}'
        raise ValueError(f'{name}: {key} must be a number {limits}, got {value!r}')
    return float(value)


def encode_image(pixels, max_side):
    """A uint8 [H, W, 3] picture as base64 PNG, made smaller when its longer side is over max_side."""
    image = Image.fromarray(np.asarray(pixels))
    longest = max(image.size)
    if longest > max_side:
        image = image.resize([max(1, round(side * max_side / longest)) for side in image.size], Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    # The fastest level: the servers are near, and higher ones take several times as long to save a tenth of the size.
    image.save(buffer, 'PNG', compress_level=1)
    return base64.b64encode(buffer.getvalue()).decode('ascii')


class HTTPReward(Reward):
    """Asks one or more copies of a reward server. An image the server could not score is NaN."""

    defaults = {
        'name': '',
        'endpoints': [],
        'batch_size': 8,
        'max_side': 1024,
        'frames': 4,
        'timeout': 120,
        'max_retries': 4,
        'max_concurrent': 8,
        'max_failure_ratio': 0.1,
        'wait_minutes': 10,
        'std_floor': 0.1,
    }
    std_floor = 0.1

    def __init__(self, table, name):
        table = {**self.defaults, **table}
        if not isinstance(table['name'], str):
            raise ValueError(f'{name}: name must be a text, got {table["name"]!r}')
        self.kind = name
        super().__init__(table, table['name'] or name)
        name = self.name
        endpoints = table['endpoints']
        endpoints = [endpoints] if isinstance(endpoints, str) else endpoints
        if not isinstance(endpoints, (list, tuple)) or not endpoints:
            raise ValueError(f'{name}: endpoints must list the address of at least one reward server, for example '
                             f'["http://127.0.0.1:9000"] (tools/reward_server.py starts one), got {table["endpoints"]!r}')
        self.batch_size = whole_number(name, 'batch_size', table['batch_size'], 1)
        self.max_side = whole_number(name, 'max_side', table['max_side'], 64)
        self.frames = whole_number(name, 'frames', table['frames'], 1)
        whole_number(name, 'max_retries', table['max_retries'], 0)
        whole_number(name, 'max_concurrent', table['max_concurrent'], 1)
        if number_between(name, 'timeout', table['timeout'], 0) == 0:
            raise ValueError(f'{name}: timeout must be more than 0 seconds')
        self.max_failure_ratio = number_between(name, 'max_failure_ratio', table['max_failure_ratio'], 0, 1)
        self.wait_seconds = 60 * number_between(name, 'wait_minutes', table['wait_minutes'], 0)
        # Checks the addresses and opens no connection yet.
        self.pool = EndpointPool(endpoints, name, timeout=table['timeout'], max_retries=table['max_retries'],
                                 max_concurrent=table['max_concurrent'])
        self.recent = collections.deque(maxlen=FAILURE_WINDOW)
        self.last = {}

    def prepare(self, context):
        super().prepare(context)
        deadline = time.monotonic() + self.wait_seconds
        said = self.refused = False
        while True:
            try:
                served = self.pool.check(self._health)
                break
            except EndpointError as e:
                # An address that answers but knows no /health does not get better by waiting.
                if self.refused or time.monotonic() >= deadline:
                    raise EndpointError(
                        f'{e}\nStart the reward server first (in its own Python environment: python tools/reward_server.py '
                        '--backend hpsv3|editreward|editscore|custom --port 9000), check that this machine reaches it '
                        '(curl <endpoint>/health), or raise wait_minutes if it is still loading.') from None
                if not said:
                    said = True
                    print(f'{self.name}: waiting up to {self.wait_seconds / 60:g} minutes for a reward server: {e}',
                          flush=True)
                time.sleep(min(WAIT_BETWEEN_CHECKS, max(0.05, deadline - time.monotonic())))
        names = sorted(set(served.values()))
        if len(names) > 1:
            raise ValueError(f'{self.name}: endpoints share the images of a prompt among them, so all of them have to '
                             f'serve the same reward, but they say they are {served}. Give each reward an [[rl.http]] table '
                             'of its own.')
        if self.kind == 'hpsv3' and names != ['hpsv3']:
            raise ValueError(f'[rl.hpsv3]: the server at {", ".join(served)} says it is {names[0]!r}, not hpsv3. Start it '
                             'with --backend hpsv3, or use an [[rl.http]] table for another reward.')
        self.served = names[0]

    def _health(self, url):
        try:
            answer = self.pool.get(url, '/health')
        except EndpointRefused:
            self.refused = True
            raise
        if not isinstance(answer, dict) or answer.get('ready') is False:
            raise EndpointError(f'{self.name}: {url} is not ready yet: {str(answer)[:200]}')
        return str(answer.get('name', ''))

    def _item(self, batch, i, references):
        video = batch.images[i]
        item = {'prompt': batch.captions[i], 'image': encode_image(video[len(video) // 2], self.max_side)}
        if batch.references[i]:
            item['references'] = [references(picture) for picture in batch.references[i]]
        if len(video) > 1:
            item['frames'] = [encode_image(video[f], self.max_side) for f in spread_frames(len(video), self.frames)]
        return item

    def _post(self, payload):
        while True:
            outages = self.pool.outages
            try:
                return self.pool.post('/score', payload)
            except EndpointRefused:
                raise
            except EndpointError:
                # Returns at once when a server is well, and then it was this request that it could not deal with.
                self.pool.wait_until_alive(self._health, self.wait_seconds)
                if self.pool.outages == outages:
                    raise

    def score(self, batch):
        started = time.monotonic()
        indices = wanted(self, batch)
        chunks = [indices[start:start + self.batch_size] for start in range(0, len(indices), self.batch_size)]
        encoded, lock = {}, threading.Lock()

        def reference(picture):
            # The images of a prompt share its references: each is encoded once.
            with lock:
                if id(picture) not in encoded:
                    encoded[id(picture)] = encode_image(picture, self.max_side)
                return encoded[id(picture)]

        def ask(chunk):
            answer = self._post({'items': [self._item(batch, i, reference) for i in chunk]})
            entries = answer.get('scores') if isinstance(answer, dict) else None
            if not isinstance(entries, list) or len(entries) != len(chunk):
                raise ValueError(f'{self.name}: the server has to answer {{"scores": [...]}} with one entry per item '
                                 f'({len(chunk)}), got {str(answer)[:200]}')
            # A server that was still loading when the run started has not been asked who it is.
            if answer.get('name', self.served) != self.served:
                raise ValueError(f'{self.name}: one endpoint serves {answer["name"]!r}, the others {self.served!r}')
            return [self._read(entry) for entry in entries]

        scores = torch.full((len(batch),), float('nan'))
        reasons = []
        for chunk, result in zip(chunks, self.pool.map(ask, chunks)):
            failed = isinstance(result, Exception)
            if failed and (isinstance(result, EndpointRefused) or not isinstance(result, EndpointError)):
                raise result
            if failed:
                reasons += [str(result)] * len(chunk)
                continue
            for i, (value, reason) in zip(chunk, result):
                scores[i] = value
                if not math.isfinite(value):
                    reasons.append(reason)
        self.last = {'seconds': time.monotonic() - started}
        if indices:
            self.last['failed'] = len(reasons) / len(indices)
            self._judge_failures(len(reasons), len(indices), reasons)
        return scores

    def _read(self, entry):
        """(score, NaN when there is none; why there is none)."""
        value = entry.get('score') if isinstance(entry, dict) else entry
        if value is None:
            return float('nan'), str((entry or {}).get('error') or 'the server gave no score and no reason')[:300]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f'{self.name}: a score has to be a number or null, got {str(value)[:100]!r}')
        value = float(value)
        return (value, '') if math.isfinite(value) else (float('nan'), f'the server gave the score {value}')

    def _judge_failures(self, failed, asked, reasons):
        self.recent.append((failed, asked))
        if not failed:
            return
        why = '; '.join(list(dict.fromkeys(reasons))[:3])
        all_failed, all_asked = (sum(column) for column in zip(*self.recent))
        # A single failure never stops a run, however small its rollouts.
        if all_failed > 1 and all_failed > self.max_failure_ratio * all_asked:
            raise RuntimeError(f'{self.name}: {all_failed} of the last {all_asked} images got no score, more than '
                               f'max_failure_ratio = {self.max_failure_ratio:g} allows: {why}')
        print(f'WARNING: {self.name}: {failed} of {asked} images got no score and are left out for this reward: {why}',
              flush=True)

    def metrics(self):
        return dict(self.last)
