"""Tag balance on real gloo process groups, through DatasetManager.cache: every rank, on one node or several, ends with the
same rows in the same order, and the repeats were computed once and stored."""

import json
import socket
from pathlib import Path

import pytest
import torch.multiprocessing as mp

from test.test_multinode_launch import _Model

BUCKETS = {(32, 32): 12, (48, 32): 8, (32, 48): 8}
DIRECTORIES = ('first', 'second')


def _source(path):
    import numpy as np
    from PIL import Image
    path.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for (w, h), count in BUCKETS.items():
        for i in range(count):
            Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)).save(path / f'{w}x{h}_{i:02d}.png')
            tags = ['common', f'shape {w}x{h}'] + (['rare'] if (w, h) == (32, 32) and i < 4 else [])
            (path / f'{w}x{h}_{i:02d}.txt').write_text(', '.join(tags))
    return path


def _config(root, scope, reuse_metadata_cache=True):
    return {'resolutions': [32], 'enable_ar_bucket': False, 'tag_balance': True, 'tag_balance_scope': scope,
            'reuse_metadata_cache': reuse_metadata_cache,
            'tag_balance_max_growth': 3.0,
            'directory': [{'path': str(root / name), 'num_repeats': 1,
                           'size_buckets': [[w, h, 1] for w, h in BUCKETS]} for name in DIRECTORIES]}


def _worker(rank, init_file, out_dir, hosts, config, multi_node, fail_rank=None):
    from datetime import timedelta
    import deepspeed
    import multiprocess
    multiprocess.current_process().authkey = b'afsaskgfdjh4'
    socket.gethostname = lambda: hosts[rank]
    deepspeed.init_distributed('gloo', auto_mpi_discovery=False, init_method=f'file://{init_file}',
                               rank=rank, world_size=len(hosts), verbose=False, timeout=timedelta(seconds=120))
    from utils import dataset
    dataset.CACHING_POLL_SECONDS = 0.5

    model = _Model()
    agreements = []
    agree = dataset.agree_on_tag_repeats
    dataset.agree_on_tag_repeats = lambda digests: (agreements.append(digests), agree(digests))[1]
    data = dataset.Dataset(config, model)
    manager = dataset.DatasetManager(model, multi_node=multi_node)
    manager.register(data)
    if rank == fail_rank:
        def broken(pool=None):
            raise RuntimeError('this rank cannot read its tag balance')
        for directory in data.directory_datasets:
            directory._load_tag_repeats = broken
        try:
            manager.cache(unload_models=False)
            outcome = 'no error'
        except Exception as e:
            outcome = str(e)
        with open(f'{out_dir}/{rank}.json', 'w') as f:
            json.dump({'outcome': outcome}, f)
        return
    if fail_rank is not None:
        try:
            manager.cache(unload_models=False)
            outcome = 'no error'
        except Exception as e:
            outcome = str(e)
        with open(f'{out_dir}/{rank}.json', 'w') as f:
            json.dump({'outcome': outcome}, f)
        return
    manager.cache(unload_models=False)
    orders = {}
    for directory in data.directory_datasets:
        for bucket in directory.bucket_datasets():
            orders[f'{directory.path.name}/{bucket.size_bucket}'] = [
                spec[1].rsplit('/', 1)[-1] for spec in bucket.iteration_order['image_spec']]
    result = {'orders': orders, 'digests': data.tag_repeat_digest, 'agreements': list(agreements),
              'reports': [d.tag_repeat_table.report for d in data.directory_datasets]}
    # A second start finds the tables stored.
    again = dataset.Dataset(config, model)
    for directory in again.directory_datasets:
        directory._compute_tag_repeats = lambda pool: (_ for _ in ()).throw(AssertionError('computed again'))
    # With reuse_metadata_cache = false a start without --trust_cache rescans, and a rescan reads the captions again.
    again_manager = dataset.DatasetManager(model, multi_node=multi_node, trust_cache=True)
    again_manager.register(again)
    again_manager.cache(unload_models=False)
    result['again'] = again.tag_repeat_digest
    deepspeed.comm.barrier()
    with open(f'{out_dir}/{rank}.json', 'w') as f:
        json.dump(result, f)


def run(tmp_path, name, hosts, scope, multi_node, fail_rank=None, reuse_metadata_cache=True):
    import shutil
    for directory in DIRECTORIES:
        shutil.copytree(tmp_path / 'source', tmp_path / name / directory)
    out = tmp_path / name / 'out'
    out.mkdir()
    mp.spawn(_worker, nprocs=len(hosts),
             args=(str(tmp_path / name / 'init'), str(out), hosts, _config(tmp_path / name, scope, reuse_metadata_cache), multi_node, fail_rank))
    return [json.loads((out / f'{rank}.json').read_text()) for rank in range(len(hosts))]


@pytest.mark.parametrize('reuse_metadata_cache', [True, False], ids=['snapshot', 'legacy'])
@pytest.mark.parametrize('scope', ['directory', 'all'])
@pytest.mark.parametrize('hosts, multi_node', [(['node-a', 'node-a'], False), (['node-a', 'node-b'], True),
                                               (['node-a', 'node-a', 'node-b'], True)])
def test_every_rank_trains_the_same_rows(tmp_path, monkeypatch, scope, hosts, multi_node, reuse_metadata_cache):
    monkeypatch.setenv('DIFFUSION_PIPE_NUM_PROC', '1')
    _source(tmp_path / 'source')
    results = run(tmp_path, 'run', hosts, scope, multi_node, reuse_metadata_cache=reuse_metadata_cache)
    first = results[0]
    for result in results[1:]:
        assert result['orders'] == first['orders'] and result['digests'] == first['digests']
    for result in results:
        assert result['again'] == result['digests']
        # every rank compared the digests of both directories once
        assert result['agreements'] == [[result['digests']]]
    rare = [first['orders'][f'{name}/(32, 32, 1)'] for name in DIRECTORIES]
    for rows in rare:
        counts = {image: rows.count(image) for image in set(rows)}
        assert len(counts) == 12
        assert counts['32x32_00.png'] > counts['32x32_11.png']
        # the images of the rare tag are repeated alike
        repeated = [counts[f'32x32_{i:02d}.png'] for i in range(4)]
        assert max(repeated) - min(repeated) <= 1


def test_a_rank_that_cannot_load_its_table_stops_every_rank(tmp_path, monkeypatch):
    monkeypatch.setenv('DIFFUSION_PIPE_NUM_PROC', '1')
    _source(tmp_path / 'source')
    results = run(tmp_path, 'run', ['node-a', 'node-a'], 'directory', False, fail_rank=1)
    for result in results:
        assert 'rank 1' in result['outcome'] and 'cannot read its tag balance' in result['outcome'], result
