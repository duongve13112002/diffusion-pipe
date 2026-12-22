import importlib.util
import io
import json
import os
import signal
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import toml
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope='module')
def tool():
    spec = importlib.util.spec_from_file_location('check_dataset', ROOT / 'tools' / 'check_dataset.py')
    module = importlib.util.module_from_spec(spec)
    # The pool's workers import it by its name.
    sys.modules['check_dataset'] = module
    sys.path.insert(0, str(ROOT / 'tools'))
    spec.loader.exec_module(module)
    yield module
    sys.path.remove(str(ROOT / 'tools'))
    del sys.modules['check_dataset']


def picture(seed=0, kind='PNG', size=64):
    pixels = np.random.default_rng(seed).integers(0, 255, (size, size, 3), dtype=np.uint8)
    data = io.BytesIO()
    Image.fromarray(pixels).save(data, kind)
    return data.getvalue()


def half(data):
    return data[:len(data) // 2]


def video(path, frames=24):
    import av
    with av.open(str(path), 'w', options={'movflags': 'faststart'}) as container:
        stream = container.add_stream('mpeg4', rate=8)
        stream.width = stream.height = 64
        for n in range(frames):
            pixels = np.random.default_rng(n).integers(0, 255, (64, 64, 3), dtype=np.uint8)
            container.mux(stream.encode(av.VideoFrame.from_ndarray(pixels, format='rgb24')))
        container.mux(stream.encode())


def run(tool, tmp_path, config, *more):
    file = tmp_path / 'dataset.toml'
    file.write_text(toml.dumps(config))
    output = tmp_path / 'out' / 'broken.txt'
    code = tool.main(['--config', str(file), '--workers', '2', '--output', str(output), *more])
    return code, dict(line.split('\t') for line in output.read_text().splitlines()) if output.exists() else None


def folder(path, **files):
    path.mkdir()
    for name, data in files.items():
        stem, _, suffix = name.rpartition('_')
        (path / f'{stem}.{suffix}').write_bytes(data)
    return str(path)


def test_every_kind_of_file_of_a_folder_is_read_to_its_end(tool, tmp_path):
    images = folder(tmp_path / 'images', good_png=picture(), cut_png=half(picture(1)), cut2_jpg=half(picture(2, 'JPEG')),
                    fine_jpg=picture(3, 'JPEG'), caption_txt=b'not a picture', page_webp=b'<html>404</html>', empty_png=b'')
    masks = folder(tmp_path / 'masks', good_png=half(picture(4)))
    control = folder(tmp_path / 'control', good_png=picture(5), cut_png=picture(6))
    control2 = folder(tmp_path / 'control2', good_png=half(picture(7)))
    default_mask = tmp_path / 'mask.png'
    default_mask.write_bytes(half(picture(8)))
    code, broken = run(tool, tmp_path, {'default_mask_file': str(default_mask), 'directory': [
        {'path': images, 'mask_path': masks, 'control_path': control, 'control_path_2': control2}]})
    assert code == 1
    assert set(broken) == {f'{images}/cut.png', f'{images}/cut2.jpg', f'{images}/page.webp', f'{images}/empty.png',
                           f'{masks}/good.png', f'{control2}/good.png', str(default_mask)}
    assert 'truncated' in broken[f'{images}/cut2.jpg']


def test_a_video_that_broke_off_is_found_and_a_whole_one_is_not(tool, tmp_path):
    path = tmp_path / 'videos'
    path.mkdir()
    video(path / 'good.mp4')
    data = (path / 'good.mp4').read_bytes()
    (path / 'cut.mp4').write_bytes(data[:len(data) * 2 // 3])
    code, broken = run(tool, tmp_path, {'directory': [{'path': str(path)}]})
    assert set(broken) == {f'{path}/cut.mp4'}
    assert 'frames can be decoded' in broken[f'{path}/cut.mp4']


def test_members_of_a_tar_and_a_tar_that_broke_off(tool, tmp_path):
    path = tmp_path / 'tars'
    path.mkdir()
    with tarfile.open(path / 'a.tar', 'w') as tar:
        for name, data in (('x/good.png', picture()), ('x/cut.png', half(picture(1))), ('x/good.txt', b'words')):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    data = (path / 'a.tar').read_bytes()
    (path / 'b.tar').write_bytes(data[:700])
    code, broken = run(tool, tmp_path, {'directory': [{'path': str(path)}]})
    assert f'{path}/a.tar: x/cut.png' in broken
    assert not any('a.tar: x/good' in name for name in broken)
    assert any(name.startswith(f'{path}/b.tar') for name in broken)


def test_cells_of_a_table(tool, tmp_path):
    path = tmp_path / 'table'
    path.mkdir()
    controls = [[{'bytes': picture(1)}], [{'bytes': picture(2)}, {'bytes': half(picture(3))}], [{'bytes': picture(4)}]]
    pq.write_table(pa.table({'img': [picture(), None, half(picture(5))], 'mask': [half(picture(6)), None, None],
                             'control_image': controls, 'caption': ['a', 'b', 'c']}), path / 'part.parquet', row_group_size=2)
    (path / 'torn.parquet').write_bytes(half((path / 'part.parquet').read_bytes()))
    code, broken = run(tool, tmp_path, {'directory': [{'table': str(path), 'table_columns': {'image': 'img'}}]})
    names = sorted(broken)
    assert len(names) == 4, names
    assert any('row 2' in name and 'img' in name for name in names)
    assert any('row 0' in name and 'mask' in name for name in names)
    assert any('row 1' in name and 'control_image' in name for name in names)
    assert any(name.endswith('torn.parquet') for name in names)


def test_pictures_of_a_conversations_file(tool, tmp_path):
    folder(tmp_path / 'pictures', a_png=picture(), b_png=half(picture(1)))
    rows = [{'images': [f'{n}.png'], 'conversations': [{'role': 'user', 'content': '<image>what?'},
                                                      {'role': 'assistant', 'content': 'this'}]} for n in ('a', 'b', 'gone')]
    (tmp_path / 'chat.jsonl').write_text('\n'.join(map(json.dumps, [*rows, {'text': 'only words'}])))
    code, broken = run(tool, tmp_path, {'directory': [
        {'conversations': str(tmp_path / 'chat.jsonl'), 'path': str(tmp_path / 'pictures')}]})
    assert set(broken) == {str(tmp_path / 'pictures' / 'b.png'), str(tmp_path / 'pictures' / 'gone.png')}


def test_a_training_config_checks_its_dataset_and_eval_datasets(tool, tmp_path):
    configs = []
    for name in ('train', 'eval1', 'eval2'):
        path = folder(tmp_path / name, x_png=half(picture()))
        configs.append(tmp_path / f'{name}.toml')
        configs[-1].write_text(toml.dumps({'directory': [{'path': path}]}))
    training = tmp_path / 'run.toml'
    training.write_text(f"dataset = '{configs[0]}'\n"
                        f"[[eval_datasets]]\nname = 'one'\nconfig = '{configs[1]}'\n"
                        f"[[eval_datasets]]\nname = 'two'\nconfig = '{configs[2]}'\n")
    output = tmp_path / 'broken.txt'
    assert tool.main(['--config', str(training), '--workers', '1', '--output', str(output)]) == 1
    broken = output.read_text().splitlines()
    assert {Path(name).parent.name for name in broken} == {'train', 'eval1', 'eval2'}
    with pytest.raises(SystemExit, match='neither'):
        run(tool, tmp_path, {'epochs': 1})


def test_what_was_in_order_is_not_read_again(tool, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(tool, 'FILES_PER_UNIT', 1)
    path = tmp_path / 'images'
    folder(path, a_png=picture(), b_png=half(picture(1)), c_png=picture(2), d_png=picture(3))
    config = {'directory': [{'path': str(path)}]}
    code, broken = run(tool, tmp_path, config)
    assert code == 1 and set(broken) == {f'{path}/b.png'}
    assert '4 files read, 1 broken' in capsys.readouterr().out
    (path / 'b.png').write_bytes(picture(1))
    code, broken = run(tool, tmp_path, config)
    assert code == 0 and broken == {}
    out = capsys.readouterr().out
    assert '4 files read' not in out and 'none is broken' in out
    assert run(tool, tmp_path, config)[0] == 0
    assert '0 files read' in capsys.readouterr().out
    assert run(tool, tmp_path, config, '--recheck')[0] == 0
    assert '4 files read' in capsys.readouterr().out


def test_a_group_with_a_broken_file_is_read_until_it_is_mended(tool, tmp_path, capsys):
    path = folder(tmp_path / 'images', a_png=picture(), b_png=half(picture(1)))
    config = {'directory': [{'path': str(path)}]}
    for _ in range(2):
        code, broken = run(tool, tmp_path, config)
        assert code == 1 and set(broken) == {f'{path}/b.png'}


def test_a_tar_that_was_replaced_is_read_again(tool, tmp_path):
    def write(*pictures):
        with tarfile.open(tmp_path / 'images' / 'a.tar', 'w') as tar:
            for n, data in enumerate(pictures):
                info = tarfile.TarInfo(f'{n}.png')
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    (tmp_path / 'images').mkdir()
    write(picture(), picture(1))
    config = {'directory': [{'path': str(tmp_path / 'images')}]}
    assert run(tool, tmp_path, config)[0] == 0
    # The same name and the same members.
    write(picture(), half(picture(1)))
    code, broken = run(tool, tmp_path, config)
    assert code == 1 and len(broken) == 1


def test_shards_are_disjoint_and_together_everything(tool, tmp_path, monkeypatch):
    monkeypatch.setattr(tool, 'FILES_PER_UNIT', 1)
    path = tmp_path / 'images'
    folder(path, **{f'p{n}_png': half(picture(n)) for n in range(12)})
    config = {'directory': [{'path': str(path)}]}
    found = []
    for shard in range(3):
        run(tool, tmp_path, config, '--shard', f'{shard}/3')
        found.append({line.split('\t')[0] for line in (tmp_path / 'out' / f'broken.txt.{shard}of3').read_text().splitlines()})
    assert sum(map(len, found)) == len(set.union(*found)) == 12
    assert sum(map(bool, found)) > 1
    with pytest.raises(SystemExit):
        run(tool, tmp_path, config, '--shard', '3/3')


def test_a_volume_that_does_not_answer_stops_the_check_and_lists_nothing(tool, tmp_path, monkeypatch):
    path = folder(tmp_path / 'images', a_png=picture())

    def stale(file):
        raise OSError(116, 'Stale file handle')
    monkeypatch.setattr(tool.Image, 'open', stale)
    monkeypatch.setattr(tool.broken_media, 'VOLUME_RETRY_SECONDS', (0,))
    with pytest.raises(RuntimeError, match='cannot be read from its volume'):
        tool.check_unit(('files', path, ['a.png']))


def test_a_file_added_leaves_the_other_groups_known(tool):
    names = [f'{n}.png' for n in range(1000)]
    before = {tool.unit_key(unit) for unit in tool.file_units('/d', names)}
    after = {tool.unit_key(unit) for unit in tool.file_units('/d', [*names, 'new.png'])}
    assert len(before) == 4 and len(before & after) == 3


def test_it_runs_on_a_machine_without_a_gpu(tmp_path):
    """By itself, without what conftest.py does to ComfyUI for the other tests and for the processes they start."""
    (tmp_path / 'data').mkdir()
    (tmp_path / 'data/a.png').write_bytes(picture())
    (tmp_path / 'data/b.png').write_bytes(half(picture()))
    (tmp_path / 'dataset.toml').write_text(toml.dumps({'directory': [{'path': str(tmp_path / 'data')}]}))
    env = {key: value for key, value in os.environ.items() if key != 'PYTHONPATH'}
    done = subprocess.run([sys.executable, str(ROOT / 'tools/check_dataset.py'), '--config', 'dataset.toml', '--workers', '1'], cwd=tmp_path,
                          env={**env, 'CUDA_VISIBLE_DEVICES': ''}, capture_output=True, text=True, timeout=300)
    assert done.returncode == 1 and '2 files read, 1 broken' in done.stdout, done.stdout + done.stderr
    [line] = (tmp_path / 'broken.txt').read_text().splitlines()
    assert line.startswith(str(tmp_path / 'data/b.png') + '\t')


def dies_of_some(unit):
    """check_unit of a decoder that crashes; at top level for the worker processes."""
    kind, where, detail = unit
    if kind == 'files' and 'crash' in detail or where == 'crash.tar':
        os.kill(os.getpid(), signal.SIGKILL)
    if kind == 'files' and 'once' in detail and not os.path.exists(os.path.join(where, 'died')):
        Path(where, 'died').touch()
        os.kill(os.getpid(), signal.SIGKILL)
    return len(detail or ()), [(name, 'bad') for name in detail or () if name == 'bad']


def test_a_process_that_dies_does_not_stop_the_check_and_names_its_file(tool, tmp_path, capsys):
    where = str(tmp_path)
    units = {'a': ('files', where, ['1', 'bad', 'crash', '2', '3']), 'b': ('files', where, ['4', 'once']), 'c': ('tar', 'crash.tar', None),
             **{str(n): ('files', where, [str(n)]) for n in range(10, 14)}}
    results = list(tool.read_units(units, 2, dies_of_some))
    assert sorted(key for key, _ in results) == sorted(units)
    results = dict(results)
    died = 'the process that read it died (a crash in the decoder, or out of memory)'
    assert results['a'] == (5, [('bad', 'bad'), (str(tmp_path / 'crash'), died)])
    # Killed for its memory perhaps: it reads well alone.
    assert results['b'] == (2, []) and results['c'] == (0, [('crash.tar', died)]) and results['13'] == (1, [])
    assert 'WARNING: a process that reads files died' in capsys.readouterr().out


def dies_always(unit):
    os.kill(os.getpid(), signal.SIGKILL)


def dies_of_every_file(unit):
    if unit[2]:
        os.kill(os.getpid(), signal.SIGKILL)
    return 0, []


@pytest.mark.parametrize('check, message', [(dies_always, 'before it has read any'), (dies_of_every_file, '3 files killed the process')])
def test_a_machine_that_kills_every_process_is_not_taken_for_broken_files(check, message, tool, monkeypatch):
    monkeypatch.setattr(tool, 'MAX_DEADLY_FILES', 2)
    with pytest.raises(SystemExit, match=message):
        list(tool.read_units({'a': ('files', '/d', ['1', '2', '3', '4'])}, 1, check))
