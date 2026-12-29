"""Every model over pipeline stages, data-parallel copies, ZeRO and [loop] on four ranks of two machines: the losses and all
gradients are those of one process, and which modules run does not depend on the data (test/stages_of_every_model.py). Here one
case of each kind; the script without --some cuts at every kind of layer and has more kinds of checkpointing, adapters and
[teacher]:
    for r in 0 1 2 3; do RANK=$r WORLD_SIZE=4 LOCAL_RANK=$((r % 2)) MASTER_ADDR=localhost MASTER_PORT=29777 \\
        python test/stages_of_every_model.py "wan t2v 14B" flux & done; wait"""

import os
import re
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from tools.training_speed_models import MODELS

ROOT = Path(__file__).resolve().parents[1]
GROUPS = [list(MODELS)[i::5] for i in range(5)]


@pytest.mark.parametrize('names', GROUPS, ids=lambda names: names[0].replace(' ', '_'))
def test_the_gradients_are_those_of_one_process(names, tmp_path):
    with socket.socket() as s:
        s.bind(('localhost', 0))
        port = s.getsockname()[1]
    logs = [tmp_path / f'{rank}.log' for rank in range(4)]
    processes = []
    for rank, log in enumerate(logs):
        with open(log, 'w') as out:
            processes.append(subprocess.Popen(
                [sys.executable, 'test/stages_of_every_model.py', '--some', *names], cwd=ROOT, stdout=out, stderr=subprocess.STDOUT,
                env={**os.environ, 'RANK': str(rank), 'WORLD_SIZE': '4', 'LOCAL_RANK': str(rank % 2), 'MASTER_ADDR': 'localhost',
                     # The threads of gloo would keep a pool of memory each: 2.4 GB a rank instead of 0.8.
                     'MASTER_PORT': str(port), 'OMP_NUM_THREADS': '1', 'MALLOC_ARENA_MAX': '2'}))
    try:
        codes = [process.wait(1500) for process in processes]
    finally:
        for process in processes:
            process.kill()
    texts = [log.read_text() for log in logs]
    problems = [text[found.start():][:3000] for text in texts if (found := re.search(r'^(FAILED|WRONG) ', text, re.M))]
    assert not problems, '\n'.join(problems)
    assert codes == [0] * 4, texts[0][-3000:]
    for name in names:
        assert all(f'ALIKE {name} in ' in text for text in texts)
