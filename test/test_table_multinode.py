"""Tables cached by several ranks and nodes (gloo): the caches and the rows every rank reads are those the
folder the table was converted from gives, whichever node encoded them."""

import json
import shutil
import sys
from pathlib import Path

import pytest
import torch.multiprocessing as mp

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'tools'))

import folder_to_table  # noqa: E402
from test.test_multinode_launch import (  # noqa: E402
    BUCKET_IMAGES, DIRECTORIES, _dataset_caching_worker, _dataset_config, _image_dir,
)

HOSTS = ['node-a', 'node-a', 'node-b']


def run(tmp_path, name, source, reuse_metadata_cache, multi_node, as_table):
    root = tmp_path / name
    for directory in DIRECTORIES:
        if as_table:
            folder_to_table.main(['--input', str(source), '--output', str(root / directory)])
        else:
            shutil.copytree(source, root / directory)
    config = _dataset_config(root, reuse_metadata_cache)
    if as_table:
        for entry in config['directory']:
            entry['table'] = entry.pop('path')
    out = root / 'out'
    out.mkdir()
    mp.spawn(_dataset_caching_worker, nprocs=len(HOSTS),
             args=(str(root / 'init'), str(out), HOSTS, config, multi_node))
    return [json.loads((out / f'{rank}.json').read_text()) for rank in range(len(HOSTS))]


def without_nodes(rows):
    return {name: {k: v for k, v in row.items() if not k.endswith(('_node', '_time'))} for name, row in rows.items()}


@pytest.mark.parametrize('reuse_metadata_cache', [False, True])
def test_every_rank_of_every_node_reads_the_rows_of_the_folder(tmp_path, monkeypatch, reuse_metadata_cache):
    monkeypatch.setenv('DIFFUSION_PIPE_NUM_PROC', '1')
    source = tmp_path / 'source'
    _image_dir(source)
    folder = run(tmp_path, 'folder', source, reuse_metadata_cache, multi_node=True, as_table=False)
    expected = without_nodes(folder[0]['rows'])
    assert len(expected) == len(DIRECTORIES) * sum(BUCKET_IMAGES.values())
    for multi_node in (False, True):
        results = run(tmp_path, f'table_{multi_node}', source, reuse_metadata_cache, multi_node, as_table=True)
        for result in results:
            assert without_nodes(result['rows']) == expected
            assert result['tasks_again'] == 0
