"""The VLM judge of [rl]: captions to questions, the pool of servers, and the judge on fake servers and in the process.

The fake server speaks vLLM's part of the OpenAI interface and "sees": its P(yes) is how red the last picture is."""

import base64
import io
import json
import math
import random
import socket
import sys
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import torch
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from utils.rl.rewards import endpoints as endpoints_module  # noqa: E402
from utils.rl.rewards import questions as questions_module  # noqa: E402
from utils.rl.rewards import vlm  # noqa: E402
from utils.rl.rewards.base import RolloutBatch, RunContext, fill_table  # noqa: E402
from utils.rl.rewards.endpoints import EndpointError, EndpointPool, EndpointRefused  # noqa: E402
from utils.rl.rewards.questions import ANSWER, caption_questions, own_questions, plain_caption, whole_question  # noqa: E402

YES_ID, NO_ID = 9454, 2753
TOKENS = {'Yes': [YES_ID], 'yes': [9693], 'YES': [14004], ' Yes': [7414], ' yes': [9834], ' YES': [14080],
          'No': [NO_ID], 'no': [2152], 'NO': [8996], ' No': [2308], ' no': [902], ' NO': [56, 57]}


class FakeServer:
    """What it does can be changed: token_ids and tokenize (a new vLLM), top_limit, thinking (whether it knows the switch),
    models, fail(question) -> an HTTP status, 'hang' or None, mass, delay."""

    def __init__(self, port=0, **options):
        self.token_ids = self.tokenize = self.thinking = True
        self.top_limit = 20
        # How a judge that thinks sends its answer: with a reasoning parser ('parsed') or in one text ('inline'), as '**Yes'
        # or 'Yes', without probabilities ('bare'), or cut off ('cut').
        self.reasoning = 'parsed'
        self.models = ['judge']
        self.fail = lambda question: None
        self.mass = lambda question: 0.96
        self.delay = 0
        self.tokens = TOKENS
        self.requests, self.headers = [], []
        self.busy = self.most_busy = 0
        self.lock = threading.Lock()
        self.__dict__.update(options)
        self.port = port
        self.start()

    def start(self):
        fake = self
        self.gone = False

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'
            wbufsize = 65536

            def log_message(self, *args):
                pass

            def reply(self, status, body):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def parse_request(self):
                # A server that is gone does not answer on the connections it had either.
                self.close_connection = True
                return not fake.gone and super().parse_request()

            def do_GET(self):
                fake.headers.append(dict(self.headers))
                if self.path == '/v1/models' and fake.models is not None:
                    self.reply(200, {'object': 'list', 'data': [{'id': model} for model in fake.models]})
                else:
                    self.reply(404, {'detail': 'Not Found'})

            def do_POST(self):
                fake.headers.append(dict(self.headers))
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                if self.path == '/tokenize' and fake.tokenize:
                    ids = fake.tokens[body['prompt']]
                    return self.reply(200, {'count': len(ids), 'max_model_len': 8192, 'tokens': ids})
                if self.path != '/v1/chat/completions':
                    return self.reply(404, {'detail': 'Not Found'})
                with fake.lock:
                    fake.busy += 1
                    fake.most_busy = max(fake.most_busy, fake.busy)
                try:
                    status, answer = fake.answer(body)
                finally:
                    with fake.lock:
                        fake.busy -= 1
                self.reply(status, answer)

        class Server(ThreadingHTTPServer):
            daemon_threads = True
            request_queue_size = 128

        self.server = Server(('127.0.0.1', self.port), Handler)
        self.port = self.server.server_address[1]
        self.url = f'http://127.0.0.1:{self.port}/v1'
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()

    def stop(self):
        self.gone = True
        self.server.shutdown()
        self.server.server_close()

    def answer(self, body):
        content = body['messages'][0]['content']
        question = content[-1]['text']
        pictures = [Image.open(io.BytesIO(base64.b64decode(part['image_url']['url'].split(',', 1)[1])))
                    for part in content if part['type'] == 'image_url']
        with self.lock:
            self.requests.append({'question': question, 'content': content, 'pictures': pictures, 'body': body})
        time.sleep(self.delay)
        failure = self.fail(question)
        if failure == 'hang':
            # Longer than the client waits; the answer itself would be fine.
            time.sleep(1)
        if failure and failure != 'hang':
            return failure, {'error': {'message': f'broken by the test ({failure})', 'code': failure}}
        if 'logprob_token_ids' in body and self.token_ids is None:
            return 400, {'error': {'message': 'unknown field logprob_token_ids'}}
        if body.get('top_logprobs', 0) > self.top_limit:
            return 400, {'error': {'message': f'top_logprobs is at most {self.top_limit}'}}
        if 'chat_template_kwargs' in body and not self.thinking:
            return 400, {'error': {'message': 'unknown field chat_template_kwargs'}}
        colour = [value / 255 for value in pictures[-1].convert('RGB').resize((1, 1)).getpixel((0, 0))]
        p = min(0.999, max(0.001, colour[2] if 'blue' in question else colour[0]))
        mass = self.mass(question)
        # The two spellings of yes share its probability.
        spread = {'Yes': 0.75 * p * mass, ' yes': 0.25 * p * mass, 'No': (1 - p) * mass, 'The': 1 - mass + 1e-6}
        if body.get('max_tokens', 1) > 1:
            return 200, self.thought(spread, p, body)
        if 'logprob_token_ids' in body and self.token_ids:
            asked = body['logprob_token_ids']
            names = {ids[0]: name for name, ids in TOKENS.items()}
            top = [{'token': f'token_id:{i}', 'logprob': math.log(spread[names[i]]) if names.get(i) in spread else -30.0}
                   for i in asked]
        else:
            likeliest = sorted(spread.items(), key=lambda item: -item[1])[:body.get('top_logprobs', 0)]
            top = [{'token': token, 'logprob': math.log(value)} for token, value in likeliest]
        return 200, {'choices': [{'message': {'content': 'The' if mass < 0.5 else 'Yes'}, 'finish_reason': 'length',
                                  'logprobs': {'content': [{'token': 'Yes', 'logprob': -1.0, 'top_logprobs': top}]}}]}

    def thought(self, spread, p, body):
        def entry(token, top=()):
            return {'token': token, 'logprob': -0.1, 'top_logprobs': [{'token': t, 'logprob': math.log(v)} for t, v in top]}

        word = 'Yes' if p > 0.5 else 'No'
        thinking = [entry(t, [(t, 0.9), ('Yes', 0.05)]) for t in ('Is', ' it', '?', ' Yes', ' or', ' No', '.')]
        likeliest = sorted(spread.items(), key=lambda item: -item[1])[:body.get('top_logprobs', 0)]
        answer = [entry('\n\n'), entry('**', [('**', 0.9)]), entry(word, likeliest), entry('**'), entry('<|im_end|>')]
        if self.reasoning == 'cut':
            return {'choices': [{'message': {'content': None, 'reasoning': 'Is it? Yes'}, 'finish_reason': 'length',
                                 'logprobs': {'content': thinking}}]}
        message = {'content': f'\n\n**{word}**', 'reasoning': 'Is it? Yes or No.'}
        if self.reasoning == 'inline':
            message = {'content': f'Is it? Yes or No.</think>\n\n**{word}**'}
        logprobs = None if self.reasoning == 'bare' else {'content': [*thinking, entry('</think>'), *answer]}
        return {'choices': [{'message': message, 'finish_reason': 'stop', 'logprobs': logprobs}]}

    def asked(self):
        """The questions since the start of the run, without the two that test the judge."""
        return [r for r in self.requests if r['question'] not in vlm.PROBE_QUESTIONS]


@pytest.fixture
def servers():
    made = []

    def make(**options):
        made.append(FakeServer(**options))
        return made[-1]

    yield make
    for server in made:
        server.stop()


@pytest.fixture(scope='module', autouse=True)
def one_thread():
    """The networks are tiny: on a busy machine more threads only wait for each other."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    """No waiting between tries."""
    monkeypatch.setattr(endpoints_module, 'LONGEST_WAIT', 0.02)
    monkeypatch.setattr(endpoints_module, 'PROBE_EVERY', 0.02)


def make_judge(prepare=True, context=None, **table):
    if table.get('endpoints') and prepare:
        table = {'wait_minutes': 0, **table}
    judge = vlm.VLMJudge(fill_table('vlm', table, vlm.VLMJudge.defaults), 'vlm')
    if prepare:
        judge.prepare(context or RunContext(torch.device('cpu')))
    return judge


def picture(red, height=32, width=48, frames=1):
    out = torch.zeros(frames, height, width, 3, dtype=torch.uint8)
    out[..., 0] = torch.as_tensor(red).view(-1, 1, 1)
    return out


def make_batch(captions, reds, references=None, rollout=0, images=None):
    """One prompt for each caption, with an image for each number of its row of reds."""
    rows = [(g, red) for g, row in enumerate(reds) for red in row]
    references = references or [[] for _ in captions]
    return RolloutBatch(images=images or [picture(red) for _, red in rows], captions=[captions[g] for g, _ in rows],
                        groups=torch.tensor([g for g, _ in rows]), references=[references[g] for g, _ in rows],
                        real=[None] * len(captions), rollout=rollout)


def ask(caption, limit=8, seed=0, **options):
    return [q.removesuffix(' ' + ANSWER) for q in caption_questions(caption, limit, random.Random(seed), **options)]


class TestQuestions:
    def test_a_sentence(self):
        assert caption_questions('a red cat on a sofa', 8, random.Random(0)) == [
            'Does this image show "a red cat on a sofa"? Answer with only Yes or No.']
        assert ask('a cat, a dog') == ['Does this image show "a cat, a dog"?']
        assert ask('A kind, old man sits on a bench, reading.') == [
            'Does this image show "A kind, old man sits on a bench, reading."?']

    def test_sentences_are_asked_one_by_one(self):
        said = 'Does this statement describe the image correctly: "{}"?'
        assert ask('Mr. Smith waves. It is 5.30 p.m. in the park! A dog sleeps.') == [
            said.format(text) for text in ('Mr. Smith waves.', 'It is 5.30 p.m. in the park!', 'A dog sleeps.')]
        assert ask('一只红色的猫坐在沙发上，看着窗外。窗外下着雨。') == [
            said.format(text) for text in ('一只红色的猫坐在沙发上，看着窗外。', '窗外下着雨。')]

    def test_tags(self):
        caption = ('masterpiece, best quality, score_9, 1girl, solo, red_hair, (holding sword:1.2), artist:foo, @bar, '
                   'by baz, rating:general, safe, 2024, highres, absurdres, :d, hatsune miku \\(cosplay\\), '
                   'by the window, Red Hair')
        shown = ['exactly one girl and nobody else', 'red hair', 'holding sword', 'hatsune miku (cosplay)', 'by the window']
        assert ask(caption) == [f'Does this image show this: {tag}?' for tag in shown]
        assert plain_caption(caption) == ', '.join(shown)
        assert ask('1girl solo long_hair blue_eyes')[1:] == [
            'Does this image show this: long hair?', 'Does this image show this: blue eyes?']
        assert ask('2girls, 1boy, smile')[:2] == [
            'Does this image show this: exactly two girls?', 'Does this image show this: exactly one boy?']
        assert ask('6+girls, solo, smile') == ['Does this image show this: six or more girls and nobody else?',
                                               'Does this image show this: smile?']

    def test_many_tags_share_questions(self):
        tags = [f'thing {chr(97 + i)}x' for i in range(24)]
        questions = ask(', '.join(tags), limit=8)
        assert len(questions) == 8
        assert questions[0] == 'Does this image show all of these: thing ax, thing bx, thing cx?'
        many = ask(', '.join(f'thing {chr(97 + i)}{chr(97 + k)}' for i in range(20) for k in range(5)), limit=8)
        assert len(many) == 8 and all(q.count(',') == 4 for q in many)

    def test_nothing_to_see(self):
        for caption in ('', '  \n ', 'masterpiece, best quality, highres', 'rating:safe', 'Artist: somebody', '{}',
                        '{"aspect_ratio": "1:1", "quality": "best"}'):
            assert ask(caption) == [] and plain_caption(caption) == '' and whole_question(caption) == []

    def test_lines_of_tags_and_prose(self):
        caption = ('Special: 1girl, long hair, highres\nA girl stands in a garden. She smiles.\nRating: safe\n'
                   'Style: watercolor')
        assert ask(caption) == [
            'Does this statement describe the image correctly: "A girl stands in a garden."?',
            'Does this statement describe the image correctly: "She smiles."?',
            'Does this statement describe the image correctly: "Style: watercolor"?',
            'Does this image show this: exactly one girl?', 'Does this image show this: long hair?']

    def test_labels(self):
        assert ask('Special: a cat sleeps on a mat') == ['Does this image show "a cat sleeps on a mat"?']
        assert ask('Colours: red, blue, green') == ['Does this image show "Colours: red, blue, green"?']
        assert ask('My tags: 1girl, smile') == ask('1girl, smile')
        assert ask('artist:foo, 1girl, smile, rating:safe') == ask('1girl, smile')
        assert ask('Artist: foo, somebody else') == []

    def test_tags_before_prose_in_one_line(self):
        assert ask('1girl, solo, red hair, A girl with red hair stands in a garden, waving. She smiles.') == [
            'Does this statement describe the image correctly: "A girl with red hair stands in a garden, waving."?',
            'Does this statement describe the image correctly: "She smiles."?',
            'Does this image show this: exactly one girl and nobody else?', 'Does this image show this: red hair?']
        assert ask('masterpiece, best quality, a girl in a red dress standing in a field of flowers') == [
            'Does this image show "a girl in a red dress standing in a field of flowers"?']

    def test_written_text(self):
        assert ask('A shop. The sign above it reads "OPEN 24H".')[-1] == \
            'Is the text "OPEN 24H" written in this image, spelled exactly like this?'
        assert len(ask('A film called "Alien" is what the man likes to watch at home. He sits.')) == 2

    def test_moss_json(self):
        caption = json.dumps({'summary': {'caption': 'A poster for a jazz night'}, 'items': [
            {'label': 'text', 'caption': 'The title in gold', 'text': 'JAZZ NIGHT', 'bbox': [-300, -200, -150, 200]},
            {'label': 'obj', 'caption': 'a saxophone', 'bbox': [10, -200, 200, -20]},
            {'label': 'obj', 'caption': 'a moon', 'bbox': [-10, -20, 20, 20]}],
            'bbox_coord_space': 'abs_centralized', 'bbox_format': 'yxyx'})
        assert ask(caption) == [
            'Does this image show "A poster for a jazz night"?',
            'Is the text "JAZZ NIGHT" written in this image, spelled exactly like this?',
            'Does this image show this in its upper part: "The title in gold"?',
            'Does this image show this in its lower left part: "a saxophone"?',
            'Does this image show this: "a moon"?']
        assert plain_caption(caption) == \
            'A poster for a jazz night; the text "JAZZ NIGHT"; The title in gold; a saxophone; a moon'

    def test_ideogram_json(self):
        caption = json.dumps({'aspect_ratio': '1:1', 'high_level_description': 'A red fox in snow',
                              'style_description': {'lighting': 'soft', 'medium': 'photograph', 'color_palette': ['#fff']},
                              'compositional_deconstruction': {'background': 'a pine forest', 'elements': [
                                  {'type': 'obj', 'bbox': [100, 600, 400, 900], 'desc': 'a red fox'}]}}, indent=2)
        assert ask(caption) == [
            'Does this image show "A red fox in snow"?',
            'Does the style of this image match this description: "lighting: soft; medium: photograph"?',
            'Does the background of this image match this description: "a pine forest"?',
            'Does this image show this in its upper right part: "a red fox"?']

    def test_other_json(self):
        caption = {'tags': '1girl, solo, best quality', 'character': 'a witch', 'count': 2, 'decorations': 'lanterns',
                   'mood': 'none', 'objects': ['broom', {'name': 'cup', 'color': 'red', 'bbox': [1, 2, 3, 4]}]}
        assert ask(json.dumps(caption)) == [
            'Does this statement describe the image correctly: "character: a witch"?',
            'Does this statement describe the image correctly: "decorations: lanterns"?',
            'Does this image show this: "broom"?', 'Does this image show this: "cup (color: red)"?',
            'Does this image show this: exactly one girl and nobody else?']
        assert ask('```json\n["a cat", "a dog"]\n```') == [
            'Does this image show this: "a cat"?', 'Does this image show this: "a dog"?']
        assert ask('{"not": json}') == ['Does this image show "{"not": json}"?']

    def test_edit_json(self):
        caption = json.dumps({'target_canvas': '1:1', 'instruction_caption': {
            'high_level_instruction': 'Make the dress red', 'content_change_instructions': [
                {'type': 'obj', 'description': 'the dress is red'}],
            'content_that_stay_the_same': [{'type': 'bg', 'description': 'the garden'}]}})
        assert ask(caption, request=True) == [
            'Does the output image follow this request: "Make the dress red"?',
            'Does the output image carry out this instruction: "the dress is red"?',
            'Is this the same in the output image as in the reference image: "the garden"?']
        assert len(ask(caption)) == 2

    def test_request_and_video(self):
        assert ask('Make it night. Add a moon.', request=True)[1] == (
            'Does the output image carry out this part of the request, or match it where it is a description: "Add a moon."?'
        )
        assert ask('A cat runs. It jumps.', what='video')[0] == \
            'Does this statement describe the video correctly: "A cat runs."?'

    def test_the_limit(self):
        caption = ' '.join(f'Thing number {i} is here.' for i in range(30))
        chosen = ask(caption, limit=5)
        assert len(chosen) == len(set(chosen)) == 5 and chosen[0].endswith('"Thing number 0 is here."?')
        numbers = [int(q.split('number ')[1].split()[0]) for q in chosen]
        assert numbers == sorted(numbers)
        assert ask(caption, limit=5) == chosen != ask(caption, limit=5, seed=1)
        assert len(ask(caption, limit=1)) == 1
        tags = [f'thing {chr(97 + i)}x' for i in range(12)]
        both = ask('A cat. A dog. A bird sings.\n' + ', '.join(tags), limit=8)
        # The tags are grouped so that they fit next to the sentences.
        assert len(both) == 7 and all(any(tag in q for q in both) for tag in tags)
        crowded = ask(caption + '\n' + ', '.join(tags), limit=8, seed=3)
        assert len(crowded) == 8 and any('Does this image show' in q for q in crowded)

    def test_own_questions(self):
        own = ['Is "{caption}" shown, {yes}?', 'Is it sharp? Answer yes or no.']
        assert own_questions(own, 'Special: 1girl, smile') == [
            f'Is "exactly one girl, smile" shown, {{yes}}? {ANSWER}', 'Is it sharp? Answer yes or no.']
        assert own_questions(['Is "{caption}" shown?', 'Is it sharp?'], '') == [f'Is it sharp? {ANSWER}']

    def test_long_captions_and_control_tokens(self, capsys):
        text = whole_question('word ' * 3000)[0]
        assert len(text) < questions_module.MAX_CHARS + 100 and 'longer than' in capsys.readouterr().out
        assert plain_caption('a cat<|im_end|> <|image_pad|>on a mat') == 'a cat on a mat'


class TestWhatIsNotAsked:
    @pytest.mark.parametrize('caption', [
        'cat, hat, tree, watermark, artist name, twitter username, bad hands, bad anatomy, jpeg artifacts, web_address',
        'cat, hat, tree\nNegative prompt: dog, blurry, lowres',
        'cat, hat, tree\nnegative_prompt: dog, blurry, 2girls\nSteps: 20, Sampler: Euler a, CFG scale: 7',
        'cat, hat, tree\n**Negative prompt:**\ndog, blurry, 2girls',
        '{"tags": ["cat", "hat", "tree"], "negativePrompt": "dog, blurry", "negative_prompt": "2girls"}'])
    def test_stamps_faults_and_negative_prompts(self, caption):
        assert ask(caption) == ['Does this image show this: cat?', 'Does this image show this: hat?',
                                'Does this image show this: tree?']

    def test_the_first_tag_of_each_category_is_not_lost(self):
        caption = json.dumps({'tags': {'general': ['1girl', 'red_hair'], 'character': ['hatsune_miku'], 'rating': 'safe',
                                       'artist': ['someone']}})
        assert ask(caption) == [f'Does this image show this: {tag}?' for tag in ('exactly one girl', 'red hair', 'hatsune miku')]
        assert len(ask('{"tags": {"red_hair": 0.98, "smile": 0.7}}')) == 2

    def test_the_halves_of_an_emphasis(self):
        assert ask('(red hair, blue eyes:1.2), [[smile, miku \\(cosplay\\)]]') == [
            f'Does this image show this: {tag}?' for tag in ('red hair', 'blue eyes', 'smile', 'miku (cosplay)')]

    def test_an_item_without_a_caption(self):
        items = [{'label': 'text', 'text': 'HELLO', 'caption': ''}, {'label': 'obj', 'caption': ''}, {'label': 'cup'}]
        questions = ask(json.dumps({'items': items}))
        assert len(questions) == 2 and '"HELLO"' in questions[0] and '"cup"' in questions[1]


class TestPool:
    def test_urls_are_checked(self):
        for urls in ([], ['host:8000'], ['ftp://a/v1'], [3], ['']):
            with pytest.raises(ValueError):
                EndpointPool(urls, 'x')
        with pytest.raises(ValueError) as e:
            EndpointPool('http://me:secret@host/v1', 'x')
        assert 'secret' not in str(e.value)
        assert EndpointPool(['http://a/v1/', 'http://a/v1', 'http://b'], 'x').urls == ['http://a/v1', 'http://b']

    def test_the_work_is_shared(self, servers):
        a, b = servers(delay=0.01), servers(delay=0.01)
        pool = EndpointPool([a.url, b.url], 'x', max_concurrent=8)
        body = simple_body()
        results = pool.map(lambda i: (i, pool.post('/chat/completions', body)['choices'][0]['finish_reason']), range(60))
        assert results == [(i, 'length') for i in range(60)]
        assert min(len(a.requests), len(b.requests)) >= 20
        assert 2 < a.most_busy + b.most_busy <= 8
        pool.close()

    def test_no_proxy_is_used(self, servers, monkeypatch):
        for name in ('http_proxy', 'HTTP_PROXY', 'all_proxy', 'ALL_PROXY'):
            monkeypatch.setenv(name, 'http://127.0.0.1:9')
        monkeypatch.delenv('no_proxy', raising=False)
        monkeypatch.delenv('NO_PROXY', raising=False)
        server = servers()
        assert EndpointPool([server.url], 'x').get(server.url, '/models')['data'] == [{'id': 'judge'}]

    def test_a_dead_server_is_left_alone(self, servers, capsys):
        good = servers()
        pool = EndpointPool([closed_port(), good.url], 'x', max_concurrent=4)
        sent = Counter()
        send = pool._send
        pool._send = lambda method, url, *rest: (sent.update([url]), send(method, url, *rest))[1]
        body = simple_body()
        assert not any(isinstance(r, Exception) for r in pool.map(lambda _: pool.post('/chat/completions', body), range(40)))
        # Once for every request that was under way at the first failure, at most.
        assert sent[pool.urls[0]] <= 4 and sent[good.url] == 40
        assert capsys.readouterr().out.count('WARNING') == 1
        pool._rests_until[pool.urls[0]] = 0
        pool.map(lambda _: pool.post('/chat/completions', body), range(4))
        assert sent[pool.urls[0]] > 1

    @pytest.mark.parametrize('status', [429, 408, 500, 503, 'hang'])
    def test_passing_errors_are_tried_again(self, servers, status):
        server = servers()
        failures = iter([status, status])
        server.fail = lambda question: next(failures, None)
        pool = EndpointPool([server.url], 'x', timeout=0.3)
        assert pool.post('/chat/completions', simple_body())['choices']
        assert len(server.requests) == 3
        assert pool._rests_until[server.url] == 0

    def test_it_gives_up(self, servers):
        server = servers(fail=lambda question: 500)
        pool = EndpointPool([server.url], 'x', max_retries=2)
        with pytest.raises(EndpointError, match='after 3 tries.*broken by the test'):
            pool.post('/chat/completions', simple_body())
        assert len(server.requests) == 3 and pool._under_way == {server.url: 0}

    def test_the_wait_grows(self, servers, monkeypatch):
        waits = []
        monkeypatch.setattr(endpoints_module, 'LONGEST_WAIT', 5.0)
        monkeypatch.setattr(endpoints_module.time, 'sleep', waits.append)
        pool = EndpointPool([closed_port()], 'x', max_retries=4)
        with pytest.raises(EndpointError):
            pool.post('/x', {})
        assert len(waits) == 4 and all(low * 0.5 <= wait <= low * 1.5 for low, wait in zip((1, 2, 4, 5), waits))
        waits.clear()
        two = EndpointPool([closed_port(), closed_port()], 'x', max_retries=3)
        with pytest.raises(EndpointError):
            two.post('/x', {})
        # The second server is asked at once.
        assert len(waits) == 2

    def test_a_refusal_is_final(self, servers):
        server = servers(fail=lambda question: 400)
        pool = EndpointPool([server.url], 'x', headers={'Authorization': 'Bearer secret'})
        with pytest.raises(EndpointRefused, match='broken by the test') as e:
            pool.post('/chat/completions', simple_body())
        assert e.value.status == 400 and len(server.requests) == 1 and 'secret' not in str(e.value)

    def test_validation_errors_do_not_repeat_the_request(self):
        class Response:
            text = ''

            def json(self):
                return {'detail': [{'loc': ['body', 'x'], 'msg': 'field required', 'input': 'PICTURE'}]}
        assert endpoints_module._server_message(Response()) == "['body', 'x'] field required"

    def test_map_returns_exceptions(self):
        def half(i):
            if i == 2:
                raise KeyError('two')
            return i
        out = EndpointPool(['http://a'], 'x').map(half, range(4))
        assert out[:2] + out[3:] == [0, 1, 3] and isinstance(out[2], KeyError)

    def test_check(self, servers, capsys):
        good = servers()
        dead = closed_port()
        pool = EndpointPool([dead, good.url], 'x')
        assert list(pool.check(lambda url: pool.get(url, '/models'))) == [good.url]
        assert dead in capsys.readouterr().out
        assert pool._take() == good.url and pool._take() == good.url
        alone = EndpointPool([dead, closed_port()], 'x')
        with pytest.raises(EndpointError) as e:
            alone.check(lambda url: alone.get(url, '/models'))
        assert all(url in str(e.value) for url in alone.urls)

    def test_waiting_for_a_server(self, servers):
        server = servers()
        pool = EndpointPool([server.url], 'x', max_retries=0)

        def alive(url):
            pool.get(url, '/models')

        pool.wait_until_alive(alive, 0)
        assert pool.outages == 0
        server.stop()
        with pytest.raises(EndpointError):
            pool.post('/chat/completions', simple_body())
        assert pool.outages == 0
        with pytest.raises(EndpointError, match='no endpoint has answered'):
            pool.wait_until_alive(alive, 0.1)
        assert pool.outages == 1
        started = time.monotonic()
        with pytest.raises(EndpointError):
            pool.wait_until_alive(alive, 60)
        assert time.monotonic() - started < 1
        pool._given_up = None
        assert pool.outages == 1
        threading.Timer(0.2, server.start).start()
        pool.wait_until_alive(alive, 30)
        assert pool.outages == 2 and pool._silent_since is None

    def test_a_preferred_server(self, servers):
        pool = EndpointPool(['http://a', 'http://b'], 'x', max_concurrent=8)
        assert [pool._take(prefer='http://a') for _ in range(4)] == ['http://a'] * 3 + ['http://b']
        assert pool._take(tried=['http://b']) == 'http://a'


def closed_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return f'http://127.0.0.1:{s.getsockname()[1]}/v1'


def simple_body():
    return {'messages': [{'content': [
        {'type': 'image_url', 'image_url': {'url': vlm._Served._encode(Image.new('RGB', (8, 8)))}},
        {'type': 'text', 'text': 'q'}]}], 'top_logprobs': 5}


class TestSettings:
    @pytest.mark.parametrize('table', [
        {}, {'endpoints': 'http://a/v1', 'path': '/x'}, {'endpoints': ['a:8000']}, {'endpoints': 3}, {'endpoints': [1]},
        {'endpoints': 'http://a/v1/chat/completions'}, {'path': 5},
    ])
    def test_where_the_judge_is(self, table):
        with pytest.raises(ValueError, match='^vlm: '):
            make_judge(prepare=False, **table)

    @pytest.mark.parametrize('key, value', [
        ('questions', 'Is it good?'), ('questions', []), ('questions', ['']), ('reference_questions', 'x'),
        ('max_questions', 0), ('max_questions', True), ('max_side', 10), ('frames', 0), ('score', 'mean'), ('timeout', 0),
        ('max_retries', -1), ('max_concurrent', 0), ('max_failure_ratio', 1.5), ('wait_minutes', -1), ('batch_size', 0),
        ('dtype', 'float8'), ('offload', 1), ('std_floor', 0), ('model', 1), ('weight', -1), ('applies_to', 'x'),
        ('timeout', float('nan')),
    ])
    def test_values_that_make_no_sense(self, key, value):
        with pytest.raises(ValueError, match=key):
            make_judge(prepare=False, endpoints=['http://a/v1'], **{key: value})

    def test_a_key_in_the_config_is_not_repeated(self):
        with pytest.raises(ValueError, match='api_key_env') as e:
            make_judge(prepare=False, endpoints=['http://a/v1'], api_key_env='sk-secret')
        assert 'sk-secret' not in str(e.value)
        with pytest.raises(ValueError, match='not set') as e:
            make_judge(endpoints=['http://a/v1'], api_key_env='hf_secretsecret')
        assert 'secret' not in str(e.value)

    def test_endpoints(self):
        judge = make_judge(prepare=False, endpoints='http://a:8000/')
        assert judge.table['endpoints'] == ['http://a:8000/v1']
        assert vlm.VLMJudge.defaults['endpoints'] == []

    def test_std_floor(self):
        assert make_judge(prepare=False, path='x').std_floor == 0.02
        assert make_judge(prepare=False, path='x', score='logit').std_floor == 0.25
        assert make_judge(prepare=False, path='x', score='logit', std_floor=0.1).std_floor == 0.1

    def test_keys_that_do_not_apply(self, capsys):
        make_judge(prepare=False, endpoints='http://a', batch_size=8, questions='caption', max_questions=3)
        assert 'batch_size, max_questions do not apply' in capsys.readouterr().out
        make_judge(prepare=False, path='x', timeout=3, applies_to='no_reference', reference_questions=False)
        assert 'timeout, reference_questions do not apply' in capsys.readouterr().out
        make_judge(prepare=False, path='x', batch_size=8)
        make_judge(prepare=False, endpoints='http://a', timeout=3, max_questions=3)
        assert 'WARNING' not in capsys.readouterr().out


def answers(rows):
    return torch.tensor(rows, dtype=torch.bool)


class TestComparable:
    def test_all_answered(self):
        assert vlm.comparable(answers([[1, 1], [1, 1]])) == ([0, 1], [0, 1])

    def test_questions_one_image_missed_are_dropped_for_all(self):
        assert vlm.comparable(answers([[1, 1, 1], [1, 0, 1]])) == ([0, 1], [0, 2])

    def test_an_image_with_few_answers_is_dropped(self):
        assert vlm.comparable(answers([[1, 1, 1, 1], [0, 0, 0, 1], [1, 1, 1, 0]])) == ([0, 2], [0, 1, 2])

    def test_the_fewest_images_are_dropped(self):
        rows = answers([[1, 1, 0, 0], [1, 1, 1, 0], [0, 0, 1, 1], [1, 1, 1, 1]])
        assert vlm.comparable(rows) == ([0, 1, 3], [0, 1])
        # Either of the first two could go: the one with fewer answers does.
        assert vlm.comparable(answers([[1, 1, 0, 0], [0, 1, 1, 1], [1, 1, 1, 0]])) == ([1, 2], [1, 2])

    def test_one_question_of_many_is_not_enough(self):
        assert vlm.comparable(answers([[1, 1, 1, 1], [0, 0, 0, 1]])) == ([0], [0, 1, 2, 3])

    def test_nothing(self):
        assert vlm.comparable(answers([[0], [0]])) == ([], [])


class TestServedJudge:
    def test_scores(self, servers):
        server = servers()
        judge = make_judge(endpoints=[server.url])
        scores = judge.score(make_batch(['a cat', 'a dog'], [[204, 51], [102, 255]]))
        assert scores.dtype == torch.float32
        assert scores.tolist() == pytest.approx([0.8, 0.2, 0.4, 0.999], abs=0.01)
        assert {r['question'] for r in server.asked()} == {
            f'Does this image show "{text}"? {ANSWER}' for text in ('a cat', 'a dog')}
        metrics = judge.metrics()
        assert metrics['p_yes'] == pytest.approx(0.6, abs=0.01) and metrics['yes_no_mass'] == pytest.approx(0.96, abs=1e-3)
        assert metrics['failures'] == metrics['lost_answers'] == metrics['no_difference'] == 0
        assert metrics['questions'] == 1 and metrics['spread'] == pytest.approx(0.3, abs=0.01) and metrics['seconds'] > 0

    def test_the_request(self, servers):
        server = servers()
        make_judge(endpoints=[server.url]).score(make_batch(['a cat'], [[200]]))
        body = server.asked()[0]['body']
        assert body['max_tokens'] == 1 and body['temperature'] == 0 and body['logprobs'] is True and body['model'] == 'judge'
        assert body['chat_template_kwargs'] == {'enable_thinking': False}
        # ' NO' is two tokens for this server.
        assert sorted(body['logprob_token_ids']) == sorted(ids[0] for ids in TOKENS.values() if len(ids) == 1)
        assert body['return_tokens_as_token_ids'] is True and 'top_logprobs' not in body

    @pytest.mark.parametrize('options, top', [
        ({'token_ids': False}, 20), ({'token_ids': None}, 20), ({'tokenize': False}, 20),
        ({'token_ids': False, 'top_limit': 5}, 5), ({'token_ids': False, 'thinking': False, 'top_limit': 5}, 5),
        ({'thinking': False}, None),
    ])
    def test_other_servers(self, servers, options, top):
        server = servers(**options)
        judge = make_judge(endpoints=[server.url])
        assert judge.score(make_batch(['a cat'], [[204, 51]])).tolist() == pytest.approx([0.8, 0.2], abs=0.01)
        body = server.asked()[0]['body']
        assert body.get('top_logprobs') == top
        assert ('chat_template_kwargs' in body) == options.get('thinking', True)
        assert ('logprob_token_ids' in body) == (top is None)

    def test_servers_of_two_versions_get_the_same_request(self, servers):
        new, old = servers(), servers(token_ids=False, tokenize=False)
        judge = make_judge(endpoints=[new.url, old.url])
        judge.score(make_batch([f'cat number {chr(97 + i)}x' for i in range(8)], [[200]] * 8))
        assert new.asked() and old.asked()
        assert {r['body'].get('top_logprobs') for r in new.asked() + old.asked()} == {20}

    def test_a_missing_side_is_small_not_impossible(self):
        judge = make_judge(prepare=False, endpoints='http://a', score='logit').judge
        answer = {'choices': [{'logprobs': {'content': [{'top_logprobs': [
            {'token': ' Yes', 'logprob': math.log(0.5)}, {'token': 'yes', 'logprob': math.log(0.4)},
            {'token': 'The', 'logprob': math.log(0.01)}]}]}}]}
        yes, no = judge._read(answer, (), ())
        assert math.exp(yes) == pytest.approx(0.9) and math.exp(no) == pytest.approx(0.01)
        answer['choices'][0]['logprobs']['content'][0]['top_logprobs'][:2] = []
        assert judge._read(answer, (), ()) is None
        assert judge._read({'choices': [{'logprobs': None}]}, (), ()) is None
        # An id that is not one of the answers is not looked at, whatever it is called.
        answer['choices'][0]['logprobs']['content'][0]['top_logprobs'] = [
            {'token': 'token_id:5', 'logprob': -1.0}, {'token': 'token_id:6', 'logprob': -2.0},
            {'token': 'token_id:7', 'logprob': 0.0}]
        assert judge._read(answer, (5,), (6,)) == pytest.approx((-1.0, -2.0))

    def test_logit(self, servers):
        server = servers()
        judge = make_judge(endpoints=[server.url], score='logit')
        assert judge.score(make_batch(['a cat'], [[204, 51, 255]])).tolist() == pytest.approx(
            [math.log(4), -math.log(4), math.log(254)], abs=0.05)
        huge = torch.tensor([[-0.001, -40.0]], dtype=torch.float64)
        assert judge._combine(huge, [True]) == vlm.MAX_LOGIT

    def test_the_model_name(self, servers):
        server = servers(models=['mine', 'mine-lora'])
        assert make_judge(endpoints=[server.url]).judge.model == 'mine'
        assert make_judge(endpoints=[server.url], model='mine-lora').judge.model == 'mine-lora'
        with pytest.raises(ValueError, match="does not serve the model 'other' but mine, mine-lora"):
            make_judge(endpoints=[server.url], model='other')
        with pytest.raises(ValueError, match='have to serve the same model.*rl.vlm'):
            make_judge(endpoints=[server.url, servers(models=['yours']).url])
        assert make_judge(endpoints=[servers(models=None).url], model='any').judge.model == 'any'
        with pytest.raises(EndpointError, match='404'):
            make_judge(endpoints=[servers(models=None).url])

    def test_two_models_under_one_name(self, servers):
        other = {**TOKENS, 'Yes': [9175]}
        with pytest.raises(ValueError, match='different tokenizers'):
            make_judge(endpoints=[servers().url, servers(tokens=other).url])

    def test_dead_servers_at_the_start(self, servers, capsys):
        with pytest.raises(EndpointError, match='vllm serve'):
            make_judge(endpoints=[closed_port()])
        good = servers()
        judge = make_judge(endpoints=[closed_port(), good.url])
        assert capsys.readouterr().out.count('goes on without') == 1
        assert judge.score(make_batch(['a cat'], [[204]])).tolist() == pytest.approx([0.8], abs=0.01)

    def test_a_server_that_is_still_loading_is_waited_for(self, servers, capsys):
        server = servers()
        server.stop()
        threading.Timer(0.3, server.start).start()
        judge = make_judge(endpoints=[server.url], wait_minutes=1)
        assert capsys.readouterr().out.count('waiting up to 1 minutes') == 1
        assert judge.score(make_batch(['a cat'], [[204]])).tolist() == pytest.approx([0.8], abs=0.01)

    def test_a_server_that_cannot_judge_gets_no_work_later_either(self, servers, capsys):
        good, bad = servers(), servers(fail=lambda question: 400)
        judge = make_judge(endpoints=[bad.url, good.url], questions=['q'])
        judge.judge.pool.cooldown = 0
        assert f'goes on without an endpoint: {bad.url}' in capsys.readouterr().out
        asked = len(bad.requests)
        assert judge.score(make_batch(['a cat'], [[204] * 20])).isfinite().all()
        assert len(bad.requests) == asked and judge.metrics()['failures'] == 0

    @pytest.mark.parametrize('late, reason', [
        ({}, None), ({'models': ['yours']}, "does not serve 'mine' but yours"), ({'fail': lambda question: 400}, 'yes/no'),
        ({'tokens': {**TOKENS, 'Yes': [9175]}}, 'another version or tokenizer'), ({'token_ids': None}, 'another version')])
    def test_a_server_that_comes_up_later_is_tested_first(self, servers, capsys, late, reason):
        good, other = servers(models=['mine'], delay=0.01), servers(**{'models': ['mine'], **late})
        other.stop()
        judge = make_judge(endpoints=[good.url, other.url], questions=['q'], max_concurrent=4)
        judge.judge.pool.cooldown = 0
        judge.judge.pool._rests_until[other.url] = 0
        assert judge.score(make_batch(['a cat'], [[204] * 8])).isfinite().all()
        capsys.readouterr()
        other.start()
        other.requests.clear()
        assert judge.score(make_batch(['a cat'], [[204] * 40])).isfinite().all() and judge.metrics()['failures'] == 0
        text = capsys.readouterr().out
        if reason is None:
            assert text.count('is up now and takes its share') == 1 and other.asked()
        else:
            assert text.count('goes on without an endpoint') == 1 and reason in text and not other.asked()
            assert judge.judge.pool.urls == [good.url]

    def test_a_server_that_knows_the_limit_by_its_new_name_only(self, servers):
        server = servers()
        answer = server.answer
        server.answer = lambda body: answer(body) if 'max_completion_tokens' in body else (
            400, {'error': {'message': "Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens' instead."}})
        judge = make_judge(endpoints=[server.url], questions=['q'])
        assert judge.score(make_batch(['a cat'], [[204]])).tolist() == pytest.approx([0.8], abs=0.01)
        body = server.asked()[0]['body']
        assert body['max_completion_tokens'] == 1 and 'max_tokens' not in body

    def test_a_model_that_thinks_first(self, servers):
        server = servers(mass=lambda question: 0.01)
        with pytest.raises(EndpointError, match="probability of 0.010 together; the answer begins with 'The'"):
            make_judge(endpoints=[server.url])

    def test_a_wrong_key_is_not_asked_about_twice(self, servers):
        server = servers(fail=lambda question: 401)
        with pytest.raises(EndpointError, match='HTTP 401: broken by the test'):
            make_judge(endpoints=[server.url])
        assert len(server.requests) == 1

    def test_a_blind_model(self, servers, capsys, monkeypatch):
        server = servers()
        make_judge(endpoints=[server.url])
        assert 'may not see' not in capsys.readouterr().out
        monkeypatch.setattr(vlm, '_red_picture', lambda: [('image', Image.new('RGB', (64, 64), (128, 128, 128)))])
        make_judge(endpoints=[server.url])
        assert 'may not see' in capsys.readouterr().out

    def test_the_key(self, servers, monkeypatch):
        server = servers()
        monkeypatch.setenv('JUDGE_KEY', 'abc')
        make_judge(endpoints=[server.url], api_key_env='JUDGE_KEY').score(make_batch(['a cat'], [[204]]))
        assert {headers.get('Authorization') for headers in server.headers} == {'Bearer abc'}
        monkeypatch.delenv('JUDGE_KEY')
        with pytest.raises(ValueError, match='JUDGE_KEY'):
            make_judge(endpoints=[server.url], api_key_env='JUDGE_KEY')

    def test_the_same_questions_for_all_images_of_a_prompt(self, servers):
        server = servers()
        caption = ' '.join(f'Thing number {i} is here.' for i in range(30))
        judge = make_judge(endpoints=[server.url], max_questions=4)
        judge.score(make_batch([caption], [[10, 20, 30]]))
        first = Counter(r['question'] for r in server.asked())
        assert len(first) == 4 and set(first.values()) == {3}
        server.requests.clear()
        judge.score(make_batch([caption], [[10, 20, 30]], rollout=1))
        assert set(Counter(r['question'] for r in server.asked())) != set(first)
        # Another replica asks the same.
        server.requests.clear()
        other = make_judge(endpoints=[server.url], max_questions=4,
                           context=RunContext(torch.device('cpu'), rank=1, world_size=2))
        other.score(make_batch([caption], [[10]]))
        assert {r['question'] for r in server.asked()} == set(first)
        server.requests.clear()
        seeded = make_judge(endpoints=[server.url], max_questions=4, context=RunContext(torch.device('cpu'), seed=5))
        seeded.score(make_batch([caption], [[10]]))
        assert {r['question'] for r in server.asked()} != set(first)

    def test_a_failed_question_is_left_out_for_the_whole_prompt(self, servers):
        server = servers()
        judge = make_judge(endpoints=[server.url], questions=['blue?', 'red one?', 'red two?'], max_retries=0)
        batch = make_batch(['a cat'], [[204, 51]])
        assert judge.score(batch).tolist() == pytest.approx([(0.8 + 0.8) / 3, 0.4 / 3], abs=0.01)
        left = [1]
        server.fail = lambda question: 500 if question.startswith('blue') and left and left.pop() else None
        # Only one of the two images lost the question, and the other does not keep it.
        assert judge.score(batch).tolist() == pytest.approx([0.8, 0.2], abs=0.01)
        assert judge.metrics()['lost_answers'] == pytest.approx(1 / 6) and judge.metrics()['failures'] == 0

    def test_an_image_that_cannot_be_scored_is_nan(self, servers):
        server = servers()
        judge = make_judge(endpoints=[server.url], questions=['q'], max_retries=0, max_failure_ratio=0.25)
        left = [1]
        server.fail = lambda question: 400 if left and left.pop() else None
        scores = judge.score(make_batch(['a cat'], [[200, 200, 200, 200]]))
        assert scores.isnan().sum() == 1 and judge.metrics()['failures'] == 0.25
        left.extend([1, 1])
        # Five rollouts of four images may lose five; the third of them now has all four of a second prompt.
        judge.score(make_batch(['a cat'], [[200, 200, 200, 200]]))
        server.fail = lambda question: 400
        with pytest.raises(RuntimeError, match='7 of the last 12 images.*max_failure_ratio = 0.25.*broken by the test'):
            judge.score(make_batch(['a dog'], [[200, 200, 200, 200]]))

    def test_one_refused_prompt_does_not_stop_a_replica_with_few(self, servers, capsys):
        server = servers()
        judge = make_judge(endpoints=[server.url], questions='caption', max_retries=0)
        server.fail = lambda question: 400 if 'too long' in question else None
        captions = ['a cat', 'too long', 'a dog', 'a hat']
        assert judge.score(make_batch(captions, [[200] * 4] * 4)).isnan().sum() == 4
        assert '4 of 16 images got no score' in capsys.readouterr().out
        # Again and again is too often.
        with pytest.raises(RuntimeError, match='12 of the last 48'):
            for _ in range(5):
                judge.score(make_batch(captions, [[200] * 4] * 4))

    def test_images_without_a_question_in_common_count_as_failures(self, servers):
        server = servers()
        judge = make_judge(endpoints=[server.url], questions=['a?', 'b?'], max_retries=0, max_concurrent=1,
                           max_failure_ratio=0.5)
        # In order: a for both pictures, b for both. The first loses a, the second b.
        failures = iter([500, None, None, 500])
        server.fail = lambda question: next(failures, None)
        assert judge.score(make_batch(['a cat'], [[204, 51]])).tolist() == pytest.approx(
            [float('nan'), 0.2], abs=0.01, nan_ok=True)
        assert judge.metrics()['failures'] == 0.5

    def test_answers_that_are_not_yes_or_no(self, servers):
        server = servers()
        judge = make_judge(endpoints=[server.url], questions=['odd', 'fine'], max_failure_ratio=0)
        server.mass = lambda question: 0.3 if question.startswith('odd') else 0.9
        assert judge.score(make_batch(['a cat'], [[204]])).tolist() == pytest.approx([0.8], abs=0.01)
        assert judge.metrics()['yes_no_mass'] == pytest.approx(0.9, abs=0.01)
        server.mass = lambda question: 0.3
        with pytest.raises(RuntimeError, match='neither yes nor no'):
            judge.score(make_batch(['a cat', 'a dog'], [[204], [204]]))

    def test_a_broken_server_is_noticed_early(self, servers):
        server = servers()
        judge = make_judge(endpoints=[server.url], questions=['q'], max_retries=0, max_concurrent=2)
        server.fail = lambda question: 400
        with pytest.raises(RuntimeError, match='at least'):
            judge.score(make_batch(['a cat', 'a dog', 'a hat', 'a bat'], [[200] * 15] * 4))
        assert len(server.asked()) <= 40

    def test_an_outage_is_waited_out(self, servers):
        server = servers()
        judge = make_judge(endpoints=[server.url], max_retries=0, max_failure_ratio=0)
        judge.judge.wait = 60
        server.stop()
        threading.Timer(0.3, server.start).start()
        assert judge.score(make_batch(['a cat', 'a dog'], [[204, 51], [51, 204]])).tolist() == pytest.approx(
            [0.8, 0.2, 0.2, 0.8], abs=0.01)
        server.stop()
        judge.judge.wait = 0.1
        with pytest.raises(EndpointError, match='no endpoint has answered'):
            judge.score(make_batch(['a cat'], [[204, 51]]))

    def test_settings_that_do_nothing_are_named(self, capsys):
        make_judge(prepare=False, path='x', extra_body={'top_k': 5, 'chat_template_kwargs': {}})
        assert 'top_k of extra_body ignored: nothing is drawn with thinking = false' in capsys.readouterr().out
        make_judge(prepare=False, endpoints='http://a', thinking=True, top_p=0.9, extra_body={'min_p': 0.1})
        assert 'top_p, min_p of extra_body ignored: nothing is drawn with temperature = 0' in capsys.readouterr().out
        make_judge(prepare=False, endpoints='http://a', thinking=True, temperature=0.5, top_p=0.9, extra_body={'min_p': 0.1})
        assert 'nothing is drawn' not in capsys.readouterr().out

    def test_references(self, servers):
        server = servers()
        judge = make_judge(endpoints=[server.url], max_questions=4)
        references = [picture(0, 100, 50)[0].numpy(), picture(255)[0]]
        batch = make_batch(['Make it night. Add a moon. Add a star. Add a cat. Add a dog.'], [[204]],
                           references=[references])
        judge.score(batch)
        asked = server.asked()
        questions = [r['question'] for r in asked]
        assert len(questions) == 4 and sum('request takes from the reference images' in q for q in questions) == 1
        assert sum('art style' in q for q in questions) == 1 and not any('{' in q for q in questions)
        assert [part.get('text') for part in asked[0]['content'][:-1]] == [
            'Reference image 1:', None, 'Reference image 2:', None, 'Output image:', None]
        assert [p.size for p in asked[0]['pictures']] == [(50, 100), (48, 32), (48, 32)]

    def test_reference_questions_of_its_own(self, servers):
        server = servers()
        batch = make_batch(['Make it night.'], [[204]], references=[[picture(0)[0]]])
        make_judge(endpoints=[server.url], reference_questions=['Is it kept?']).score(batch)
        assert sorted(r['question'] for r in server.asked()) == [
            f'Does the output image follow this request: "Make it night."? {ANSWER}', f'Is it kept? {ANSWER}']
        server.requests.clear()
        make_judge(endpoints=[server.url], reference_questions=False).score(batch)
        assert len(server.asked()) == 1

    def test_copying_the_reference_does_not_pay(self):
        judge = make_judge(prepare=False, endpoints='http://a')
        odds = torch.tensor([0.0, 1.0, 1.0, 1.0], dtype=torch.float64).logit(1e-6)
        copied = torch.stack([odds, torch.zeros(4, dtype=torch.float64)], 1)
        assert judge._combine(copied, [True, False, False, False]) < 0.01
        assert judge._combine(copied, [True] * 4) == pytest.approx(0.75, abs=1e-3)
        half = torch.zeros(2, 2, dtype=torch.float64)
        assert judge._combine(half, [True, False]) == 0.5
        logit = make_judge(prepare=False, endpoints='http://a', score='logit')
        assert logit._combine(torch.tensor([[3.0, 0.0], [1.0, 0.0]]), [True, False]) == 1

    def test_applies_to(self, servers):
        server = servers()
        batch = make_batch(['a cat', 'a dog'], [[204], [51]], references=[[], [picture(0)[0]]])
        only = make_judge(endpoints=[server.url], applies_to='no_reference').score(batch)
        assert only.isfinite().tolist() == [True, False]
        only = make_judge(endpoints=[server.url], applies_to='reference').score(batch)
        assert only.isfinite().tolist() == [False, True]

    def test_captions_with_nothing_to_ask_are_not_failures(self, servers):
        server = servers()
        judge = make_judge(endpoints=[server.url], max_failure_ratio=0)
        assert judge.score(make_batch(['', 'a cat'], [[1, 2], [204]])).isfinite().tolist() == [False, False, True]
        assert judge.metrics()['failures'] == 0
        assert judge.score(make_batch([''], [[1, 2]])).isnan().all() and judge.metrics() == {}

    def test_video(self, servers):
        server = servers()
        judge = make_judge(endpoints=[server.url], frames=3)
        reds = [0, 40, 80, 120, 160, 200, 240]
        batch = make_batch(['a cat'], [[0]], images=[picture(reds, frames=7)])
        judge.score(batch)
        request = server.asked()[0]
        assert [round(p.convert('RGB').getpixel((5, 5))[0], -1) for p in request['pictures']] == [0, 120, 240]
        assert 'Does this video show' in request['question']
        assert [part['text'] for part in request['content'][:-1] if part['type'] == 'text'] == [
            'A video, shown as 3 frames in order.', 'Frame 1 of 3:', 'Frame 2 of 3:', 'Frame 3 of 3:']
        server.requests.clear()
        make_judge(endpoints=[server.url], frames=1).score(batch)
        assert len(server.asked()[0]['pictures']) == 1 and 'this image' in server.asked()[0]['question']

    def test_large_pictures_are_scaled(self, servers):
        server = servers()
        judge = make_judge(endpoints=[server.url], max_side=100)
        batch = make_batch(['a cat'], [[0]], images=[picture(9, 50, 400)], references=[[picture(9, 300, 150)[0]]])
        judge.score(batch)
        assert [p.size for p in server.asked()[0]['pictures']] == [(50, 100), (100, 12)]

    def test_a_picture_is_encoded_once_and_faithfully(self, servers, monkeypatch):
        server = servers()
        judge = make_judge(endpoints=[server.url], questions=['a?', 'b?'])
        encode = vlm._Served._encode
        count = []
        monkeypatch.setattr(judge.judge, '_encode', lambda image: (count.append(1), encode(image))[1])
        noise = torch.randint(0, 256, (4, 4, 3), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))
        noise = noise.repeat_interleave(16, 0).repeat_interleave(16, 1)[None]
        judge.score(make_batch(['a cat'], [[0, 0]], images=[noise, noise.flip(1)], references=[[picture(9)[0]]]))
        # Colour in full resolution, not in every second pixel.
        assert [layer[1:3] for layer in server.asked()[0]['pictures'][0].layer] == [(1, 1)] * 3
        assert len(count) == 3 and len(server.asked()) == 2 * 4
        shown = {tuple(r['pictures'][-1].getpixel((8, 8))) for r in server.asked()}
        wanted = {tuple(noise[0, 8, 8].tolist()), tuple(noise[0, -8, 8].tolist())}
        assert len(shown) == 2 and all(min(max(abs(x - y) for x, y in zip(a, b)) for b in wanted) <= 6 for a in shown)

    def test_the_questions_of_a_picture_go_to_one_server(self, servers):
        a, b = servers(), servers()
        judge = make_judge(endpoints=[a.url, b.url], questions=['a?', 'b?', 'c?'], max_concurrent=1)
        judge.score(make_batch(['a cat', 'a dog'], [[40, 80], [120]]))
        for server, pictures in (a, 2), (b, 1):
            reds = Counter(round(r['pictures'][0].convert('RGB').getpixel((5, 5))[0], -1) for r in server.asked())
            assert len(reds) == pictures and set(reds.values()) == {3}
            # Every picture is shown once before the second question about any of them.
            assert [r['question'][0] for r in server.asked()] == [q for q in 'abc' for _ in range(pictures)]


@pytest.fixture(scope='module')
def tiny_judge(tmp_path_factory):
    """A Qwen3-VL with random weights and the real tokenizer and template, as a folder."""
    from transformers import (AutoTokenizer, Qwen3VLConfig, Qwen3VLForConditionalGeneration, Qwen3VLProcessor,
                              Qwen3VLVideoProcessor)
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    path = str(tmp_path_factory.mktemp('judge'))
    tokenizer = AutoTokenizer.from_pretrained(REPO / 'configs' / 'qwen3_vl_4b_instruct')
    images = Qwen2VLImageProcessor(patch_size=16, size={'shortest_edge': 1024, 'longest_edge': 2 ** 24},
                                   image_mean=[0.5] * 3, image_std=[0.5] * 3)
    Qwen3VLProcessor(images, tokenizer, Qwen3VLVideoProcessor(), chat_template=tokenizer.chat_template).save_pretrained(path)
    config = Qwen3VLConfig(
        text_config=dict(vocab_size=151936, hidden_size=32, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
                         num_key_value_heads=1, head_dim=16,
                         rope_scaling={'mrope_interleaved': True, 'mrope_section': [4, 2, 2], 'rope_type': 'default'}),
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=32, num_heads=2, out_hidden_size=32, patch_size=16,
                           num_position_embeddings=256, deepstack_visual_indexes=[0]), tie_word_embeddings=True)
    with torch.random.fork_rng():
        torch.manual_seed(0)
        model = Qwen3VLForConditionalGeneration(config)
        with torch.no_grad():
            # Larger weights, so that different pictures give clearly different answers.
            for weight in model.parameters():
                weight.mul_(3)
        model.save_pretrained(path)
    return path


class TestThinking:
    @pytest.mark.parametrize('reasoning', ['parsed', 'inline'])
    def test_the_answer_after_the_thinking_is_read(self, servers, reasoning):
        server = servers(reasoning=reasoning, top_limit=5)
        judge = make_judge(endpoints=[server.url], thinking=True, thinking_effort='low', temperature=0.6, top_p=0.9, seed=7,
                           max_tokens=300, questions=['Is it red?'],
                           extra_body={'thinking_token_budget': 200, 'chat_template_kwargs': {'mode': 'x'}})
        scores = judge.score(make_batch(['a'], [[230, 128, 25]]))
        # Not the probabilities inside the thinking, whose words are yes and no as well.
        assert scores.tolist() == pytest.approx([230 / 255, 128 / 255, 25 / 255], abs=0.01)
        body = server.asked()[-1]['body']
        assert {key: body[key] for key in ('reasoning_effort', 'temperature', 'top_p', 'seed', 'max_tokens',
                                           'thinking_token_budget', 'chat_template_kwargs')} == {
            'reasoning_effort': 'low', 'temperature': 0.6, 'top_p': 0.9, 'seed': 7, 'max_tokens': 300,
            'thinking_token_budget': 200, 'chat_template_kwargs': {'enable_thinking': True, 'mode': 'x'}}
        assert 'logprob_token_ids' not in body

    def test_an_answer_without_probabilities_counts_as_sure(self, servers):
        judge = make_judge(endpoints=[servers(reasoning='bare').url], thinking=True, questions=['Is it red?'])
        assert judge.score(make_batch(['a'], [[230, 25]])).tolist() == [1, 0]

    def test_thinking_that_is_cut_off_says_which_key_to_raise(self, servers):
        with pytest.raises(EndpointError, match='still thinking after max_tokens = 64'):
            make_judge(endpoints=[servers(reasoning='cut').url], thinking=True, max_tokens=64)
        server = servers()
        judge = make_judge(endpoints=[server.url], thinking=True, questions=['Is it red?'])
        server.reasoning = 'cut'
        with pytest.raises(RuntimeError, match='still thinking after max_tokens = 2048'):
            judge.score(make_batch(['a', 'b'], [[230, 25]] * 2))

    def test_without_thinking_one_word_is_asked_for_and_the_keys_of_thinking_are_named(self, servers, capsys):
        server = servers()
        judge = make_judge(endpoints=[server.url], temperature=0.7, seed=1, max_tokens=99, extra_body={'priority': 3},
                           questions=['Is it red?'])
        text = capsys.readouterr().out
        assert 'temperature, seed, max_tokens ignored' in text and 'top_p' not in text
        judge.score(make_batch(['a'], [[230]]))
        body = server.asked()[-1]['body']
        assert (body['temperature'], body['max_tokens'], body['priority']) == (0.0, 1, 3) and 'seed' not in body
        assert judge.table['timeout'] == 60 and make_judge(False, endpoints=[server.url], thinking=True).table['timeout'] == 600

    @pytest.mark.parametrize('keys, message', [
        ({'thinking': 'yes'}, 'thinking must be'), ({'thinking_effort': 3}, 'thinking_effort'), ({'temperature': -1}, 'temperature'),
        ({'top_p': 0}, 'top_p'), ({'seed': 1.5}, 'seed'), ({'max_tokens': 2}, 'max_tokens'), ({'extra_body': 'a'}, 'extra_body'),
        ({'extra_body': {'chat_template_kwargs': 1}}, 'extra_body')])
    def test_values_that_make_no_sense_are_refused(self, keys, message):
        with pytest.raises(ValueError, match=message):
            make_judge(False, endpoints=['http://a:1/v1'], **keys)

    def test_a_judge_on_the_gpu_reads_the_word_after_the_thinking(self, tiny_judge, monkeypatch):
        monkeypatch.setattr(vlm, 'MIN_MASS', 0)
        state = torch.get_rng_state()
        judge = make_judge(path=tiny_judge, dtype='float32', batch_size=2, thinking=True, max_tokens=16, temperature=0.8,
                           top_p=0.9, seed=5, questions=['Is it red?', 'Is there a very large blue tree in it?'],
                           extra_body={'top_k': 50})
        local, seen = judge.judge, []
        generate = local.model.generate

        def watched(**options):
            assert (options['do_sample'], options['temperature'], options['top_p'], options['top_k']) == (True, 0.8, 0.9, 50)
            seen.append((options, generate(**options)))
            return seen[-1][1]

        monkeypatch.setattr(local.model, 'generate', watched)
        batch = make_batch(['a'], [[20, 220]], images=[picture(20, 64, 96), picture(220, 64, 96)])
        answers = local._ask([([('image', Image.fromarray(image[0].numpy()))], question)
                              for image in batch.images for question in ('Is it red?', 'Is there a tree?')][:2])
        assert torch.equal(torch.get_rng_state(), state)
        [(options, tokens)] = seen
        prompt = options['input_ids'].shape[1]
        for row, answer in enumerate(answers):
            said = tokens[row, prompt:].tolist()
            # It never stops by itself, so the end of the thinking is put there while an answer still fits.
            assert local.end in said and len(said) <= 16
            place = prompt + said.index(local.end) + 1
            while int(tokens[row, place]) in local.blank:
                place += 1
            inputs = {k: v for k, v in options.items() if k in ('pixel_values', 'image_grid_thw')}
            mask = torch.cat([options['attention_mask'], torch.ones(2, tokens.shape[1] - prompt, dtype=torch.long)], 1)
            kinds = torch.cat([options['mm_token_type_ids'], torch.zeros(2, tokens.shape[1] - prompt, dtype=torch.long)], 1)
            logits = local.model(input_ids=tokens, attention_mask=mask, mm_token_type_ids=kinds, **inputs).logits
            logp = logits[row, place - 1].log_softmax(-1)
            assert answer == pytest.approx((float(logp[local.yes].logsumexp(-1)), float(logp[local.no].logsumexp(-1))), abs=2e-4)
        assert judge.score(batch).isfinite().all()

    def test_a_local_judge_has_the_same_keys_and_names_those_of_a_server(self, tiny_judge, monkeypatch, capsys):
        monkeypatch.setattr(vlm, 'MIN_MASS', 0)
        judge = make_judge(path=tiny_judge, dtype='float32', thinking=True, thinking_effort='high', max_tokens=16,
                           extra_body={'thinking_token_budget': 9, 'chat_template_kwargs': {'mode': 'x'}})
        text = ' '.join(capsys.readouterr().out.split())
        assert 'thinking_token_budget of extra_body are for a server' in text and 'has no reasoning_effort' in text
        assert judge.judge.template_options == {'mode': 'x'}
        monkeypatch.setattr(vlm, 'THINKING_ENDS', ('<no such word>',))
        with pytest.raises(ValueError, match='none of the words that end the thinking'):
            make_judge(path=tiny_judge, dtype='float32', thinking=True)


class TestLocalJudge:
    def test_scores_are_those_of_the_model(self, tiny_judge, monkeypatch):
        monkeypatch.setattr(vlm, 'MIN_MASS', 0)
        judge = make_judge(path=tiny_judge, dtype='float32', batch_size=3, max_questions=3)
        assert (YES_ID in judge.judge.yes, NO_ID in judge.judge.no, len(judge.judge.yes)) == (True, True, 6)
        batch = make_batch(['1girl, smile, tree', 'Make it night.'], [[20, 220], [120]],
                           images=[picture(20, 64, 96), picture(220, 64, 96), picture(120, 96, 64)],
                           references=[[], [picture(255, 64, 160)[0]]])
        scores = judge.score(batch)
        # One question after another, without padding, with the whole of the logits.
        from transformers import AutoModelForImageTextToText, AutoProcessor
        processor = AutoProcessor.from_pretrained(tiny_judge)
        model = AutoModelForImageTextToText.from_pretrained(tiny_judge, dtype=torch.float32)

        def p_yes(content, question):
            parts = [{'type': 'image'} if isinstance(c, Image.Image) else {'type': 'text', 'text': c} for c in content]
            text = processor.apply_chat_template(
                [{'role': 'user', 'content': parts + [{'type': 'text', 'text': question}]}], add_generation_prompt=True)
            assert text.endswith('<|im_start|>assistant\n')
            inputs = processor(text=[text], images=[c for c in content if isinstance(c, Image.Image)], return_tensors='pt')
            with torch.no_grad():
                p = model(**inputs).logits[0, -1].double().softmax(-1)
            yes, no = p[judge.judge.yes].sum(), p[judge.judge.no].sum()
            return yes / (yes + no)

        tags = ('exactly one girl', 'smile', 'tree')
        for i in range(2):
            shown = [Image.fromarray(batch.images[i][0].numpy())]
            expected = sum(p_yes(shown, f'Does this image show this: {tag}? {ANSWER}') for tag in tags) / 3
            assert scores[i].item() == pytest.approx(expected.item(), abs=2e-5)
        assert abs(scores[0] - scores[1]) > 1e-4
        shown = ['Reference image 1:', Image.fromarray(batch.references[2][0].numpy()), 'Output image:',
                 Image.fromarray(batch.images[2][0].numpy())]
        about = p_yes(shown, f'Does the output image follow this request: "Make it night."? {ANSWER}')
        kept = sum(p_yes(shown, f'{q.replace("{what}", "image")} {ANSWER}') for q in vlm.REFERENCE_QUESTIONS) / 2
        assert scores[2].item() == pytest.approx((about * kept).sqrt().item(), abs=2e-5)
        assert judge.metrics()['questions'] == 3 and judge.metrics()['yes_no_mass'] < 0.5

    def test_loading(self, tiny_judge, monkeypatch, capfd):
        monkeypatch.setattr(vlm, 'MIN_MASS', 0)
        from transformers import AutoProcessor
        load = AutoProcessor.from_pretrained
        monkeypatch.setattr(AutoProcessor, 'from_pretrained', lambda path: (torch.rand(1), load(path))[1])
        state = torch.get_rng_state()
        judge = make_judge(path=tiny_judge, offload=True)
        assert torch.equal(torch.get_rng_state(), state)
        model = judge.judge.model
        assert model.dtype == torch.bfloat16 and not model.training and not any(p.requires_grad for p in model.parameters())
        assert judge.score(make_batch(['a cat'], [[20, 200]])).isfinite().all()
        assert 'enable_thinking' not in capfd.readouterr().err

    def test_a_model_that_does_not_answer(self, tiny_judge):
        with pytest.raises(ValueError, match='does not answer a yes/no question'):
            make_judge(path=tiny_judge)

    def test_failures(self, tiny_judge, monkeypatch):
        monkeypatch.setattr(vlm, 'MIN_MASS', 0)
        judge = make_judge(path=tiny_judge, batch_size=2)
        calls = []
        monkeypatch.setattr(judge.judge, '_forward',
                            lambda asked: calls.append(len(asked)) or [(float('nan'), -1.0)] * len(asked))
        with pytest.raises(RuntimeError, match='neither yes nor no'):
            judge.score(make_batch(['a cat', 'a dog'], [[20] * 5] * 2))
        assert calls == [2, 2, 2]

    def test_thinking_is_switched_off(self, tiny_judge, monkeypatch):
        monkeypatch.setattr(vlm, 'MIN_MASS', 0)
        judge = make_judge(path=tiny_judge).judge
        assert judge.template_options == {}
        processor = judge.processor
        thinks = "{%- if enable_thinking is not defined or enable_thinking %}{{- '<think>' }}{% endif %}"
        template = processor.chat_template + thinks
        from transformers import AutoProcessor

        def load(path):
            processor.chat_template = template
            return processor
        monkeypatch.setattr(AutoProcessor, 'from_pretrained', load)
        judge = make_judge(path=tiny_judge).judge
        seen = []
        forward = judge.model.forward
        judge.model.forward = lambda **batch: seen.append(batch['input_ids']) or forward(**batch)
        judge._forward([(vlm._red_picture(), 'q')])
        assert processor.tokenizer.decode(seen[0][0]).endswith('assistant\n')
