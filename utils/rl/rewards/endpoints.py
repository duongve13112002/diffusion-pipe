"""A pool of servers that all run the same model and share the requests of a reward (the VLM judge, the http rewards)."""

import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

# A refused connection shows at once; a machine that is switched off does not answer at all.
CONNECT_TIMEOUT = 10.0
LONGEST_WAIT = 30.0
# Seconds between two looks at servers that are all down.
PROBE_EVERY = 5.0


class EndpointError(RuntimeError):
    """No server gave a usable answer: a dead or overloaded server, worth another try later."""


class EndpointRefused(EndpointError):
    """A server understood the request and said no (a 4xx): the same request is refused again. `status` is the code."""

    def __init__(self, message, status):
        super().__init__(message)
        self.status = status


class _Transient(Exception):
    pass


def _server_message(response):
    """What the server says is wrong, short, and without the request some servers repeat in it (it holds images)."""
    try:
        body = response.json()
    except ValueError:
        return ' '.join(response.text.split())[:300]
    if isinstance(body, dict):
        error = body.get('error', body)
        if isinstance(error, dict):
            error = error.get('message') or error.get('detail') or error.get('msg') or list(error)
        if isinstance(error, list):
            error = '; '.join(f'{e.get("loc", "")} {e.get("msg", "")}' if isinstance(e, dict) else str(e) for e in error)
        body = error
    return ' '.join(str(body).split())[:500]


class EndpointPool:
    """Sends each request to the server with the least to do. One that fails (no connection, a timeout, 429, 5xx) is left
    alone for `cooldown` seconds while the others take its share. Safe to use from many threads.

    urls: the base addresses; paths are put behind them. name: who asks, for messages. max_retries: tries after the first.
    headers: sent with every request and never shown in a message."""

    def __init__(self, urls, name, timeout=60.0, max_retries=4, max_concurrent=32, cooldown=30.0, headers=None):
        urls = [urls] if isinstance(urls, str) else list(urls)
        if not urls:
            raise ValueError(f'{name}: at least one endpoint is needed')
        for url in urls:
            parts = urlsplit(url) if isinstance(url, str) else None
            if parts is None or parts.scheme not in ('http', 'https') or not parts.hostname:
                raise ValueError(f'{name}: an endpoint is an address like http://10.0.0.2:8000/v1, got {url!r}')
            if parts.username or parts.password:
                raise ValueError(f'{name}: the endpoint on {parts.hostname} has a user name or password in its address, '
                                 'which would end up in the logs')
        # The same address twice is one server.
        self.urls = list(dict.fromkeys(url.rstrip('/') for url in urls))
        self.name = name
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.max_concurrent = max(1, int(max_concurrent))
        self.cooldown = float(cooldown)
        # Goes up when every server is found dead and again when one is back: a request during which it changed failed
        # because of that. See wait_until_alive.
        self.outages = 0
        self._down = False
        self._headers = {**(headers or {}), 'Content-Type': 'application/json'}
        self._client = None
        self._lock = threading.Lock()
        self._probing = threading.Lock()
        self._under_way = dict.fromkeys(self.urls, 0)
        self._rests_until = dict.fromkeys(self.urls, 0.0)
        self._silent_since = None
        self._given_up = None
        # Its own generator: the run's random state is not to depend on failures. The start differs between ranks, which
        # would otherwise all begin with the first server.
        self._random = random.Random()
        self._turn = self._random.randrange(len(self.urls))

    def _get_client(self):
        with self._lock:
            if self._client is None:
                import httpx
                # trust_env False: these are servers of the run's own network, not to be reached through a proxy named in
                # the environment. Idle connections are dropped before the usual server (uvicorn, 5 s) drops them, which
                # would look like a failure of the next request.
                self._client = httpx.Client(
                    timeout=httpx.Timeout(self.timeout, connect=min(CONNECT_TIMEOUT, self.timeout), pool=None),
                    limits=httpx.Limits(max_connections=None, max_keepalive_connections=self.max_concurrent,
                                        keepalive_expiry=2.0),
                    headers=self._headers, trust_env=False)
            return self._client

    def _take(self, tried=(), prefer=None):
        """The server for the next request, counted as busy with it. Servers that rest are used only when all do."""
        with self._lock:
            now = time.monotonic()
            live = [url for url in self.urls if self._rests_until[url] <= now]
            choice = [url for url in live if url not in tried] or live or [url for url in self.urls if url not in tried] \
                or self.urls
            fewest = min(self._under_way[url] for url in choice)
            slack = max(1, self.max_concurrent // len(self.urls) // 2)
            if prefer in choice and self._under_way[prefer] <= fewest + slack:
                url = prefer
            else:
                self._turn += 1
                order = [self.urls[(self._turn + i) % len(self.urls)] for i in range(len(self.urls))]
                url = next(url for url in order if url in choice and self._under_way[url] == fewest)
            self._under_way[url] += 1
            return url

    def _failed(self, url, reason):
        with self._lock:
            now = time.monotonic()
            news = self._rests_until[url] <= now
            self._rests_until[url] = now + self.cooldown
            if self._silent_since is None:
                self._silent_since = now
        if news:
            print(f'WARNING: {self.name}: {url} failed ({reason}); it is not used for {self.cooldown:.0f} s where another '
                  'endpoint can take over', flush=True)

    def _answered(self, url):
        with self._lock:
            self._rests_until[url] = 0.0
            self._silent_since = self._given_up = None
            self._mark(down=False)

    def _mark(self, down):
        if self._down != down:
            self._down = down
            self.outages += 1

    def _send(self, method, url, path, content=None):
        import httpx
        try:
            response = self._get_client().request(method, url + path, content=content)
        except httpx.TimeoutException as e:
            raise _Transient(f'{type(e).__name__} after {self.timeout:.0f} s') from None
        except httpx.RequestError as e:
            raise _Transient(f'{type(e).__name__}: {e}') from None
        status = response.status_code
        if status in (408, 429) or status >= 500:
            raise _Transient(f'HTTP {status}: {_server_message(response)}')
        if status >= 300:
            raise EndpointRefused(f'{self.name}: {url}{path} answered HTTP {status}: {_server_message(response)}', status)
        try:
            return response.json()
        except ValueError:
            raise _Transient(f'the answer is not JSON: {" ".join(response.text.split())[:100]!r}') from None

    def post(self, path, payload, prefer=None, url=None):
        """The JSON answer to a POST of `payload`. prefer: the address to use if it is not much busier than the others (its
        caches may know the picture). url: ask this one, once, whatever its state."""
        content = json.dumps(payload).encode()
        if url is not None:
            return self._once('POST', url, path, content)
        tried, reasons = [], []
        for attempt in range(self.max_retries + 1):
            url = self._take(tried, prefer)
            try:
                answer = self._send('POST', url, path, content)
                self._answered(url)
                return answer
            except _Transient as e:
                self._failed(url, e)
                reasons.append(f'{url}: {e}')
                tried.append(url)
            finally:
                with self._lock:
                    self._under_way[url] -= 1
            if set(tried) >= set(self.urls) and attempt < self.max_retries:
                # Every server has failed this request: give them time, and not every thread at the same moment.
                time.sleep(min(LONGEST_WAIT, 2.0 ** (len(tried) // len(self.urls) - 1)) * self._random.uniform(0.5, 1.5))
        raise EndpointError(f'{self.name}: no answer after {len(reasons)} tries: {"; ".join(dict.fromkeys(reasons))}')

    def get(self, url, path):
        """The JSON answer of one server, asked once."""
        return self._once('GET', url, path)

    def _once(self, method, url, path, content=None):
        try:
            return self._send(method, url, path, content)
        except _Transient as e:
            raise EndpointError(f'{self.name}: {url}{path}: {e}') from None

    def map(self, function, items):
        """[function(item) for item in items] in up to max_concurrent threads; an item that raised has its Exception as the
        result. Items are started in order."""
        items = list(items)

        def run(item):
            try:
                return function(item)
            except Exception as e:
                return e

        if not items:
            return []
        pool = ThreadPoolExecutor(min(self.max_concurrent, len(items)), thread_name_prefix='rl-endpoints')
        try:
            return list(pool.map(run, items))
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

    def check(self, function, urls=None):
        """{url: function(url)} for the servers it works for (all of them, or only `urls`). The others are named in a warning
        and rest; EndpointError when none is left."""
        urls = list(self.urls if urls is None else urls)
        results = dict(zip(urls, self.map(function, urls)))
        failed = {url: result for url, result in results.items() if isinstance(result, Exception)}
        reasons = [f'{url}: {error}' for url, error in failed.items()]
        if len(failed) == len(urls):
            raise EndpointError(f'{self.name}: no endpoint is usable:\n  ' + '\n  '.join(reasons))
        with self._lock:
            for url in failed:
                self._rests_until[url] = time.monotonic() + self.cooldown
        for reason in reasons:
            print(f'WARNING: {self.name}: the run goes on without an endpoint: {reason}', flush=True)
        return {url: result for url, result in results.items() if url not in failed}

    def wait_until_alive(self, function, seconds):
        """For a request that failed on every server. Returns once function(url) works for one of them. If `outages` is then
        still what it was before the request, the servers were well and the request was at fault. EndpointError when none has
        answered for `seconds`. Threads that wait together look once, not each on its own."""
        with self._probing:
            since = self._silent_since
            if since is None:
                return
            if self._given_up is not None:
                raise EndpointError(self._given_up)
            said = None
            while True:
                reasons = []
                for url in self.urls:
                    try:
                        function(url)
                    except Exception as e:
                        reasons.append(f'{url}: {e}')
                    else:
                        self._answered(url)
                        return
                with self._lock:
                    self._mark(down=True)
                now = time.monotonic()
                if now - since >= seconds:
                    self._given_up = (f'{self.name}: no endpoint has answered for {(now - since) / 60:.1f} minutes:\n  '
                                      + '\n  '.join(reasons))
                    raise EndpointError(self._given_up)
                if said is None or now - said >= 60:
                    said = now
                    print(f'WARNING: {self.name}: no endpoint answers; trying for another '
                          f'{(seconds - (now - since)) / 60:.1f} minutes', flush=True)
                time.sleep(min(PROBE_EVERY, max(0.01, seconds - (now - since))))

    def close(self):
        with self._lock:
            client, self._client = self._client, None
        if client is not None:
            client.close()
