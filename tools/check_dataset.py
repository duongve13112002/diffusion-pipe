"""Decode every picture and video of a dataset before training, and list the ones that are broken.

    python tools/check_dataset.py --config examples/dataset.toml [--workers 64] [--output broken.txt]

--config is a dataset config, or a training config (its dataset and its eval datasets are checked). Everything the training
decodes is read to its end: the images and videos of each [[directory]], members of tars, rows of a table, masks,
reference images, the pictures of a conversations file. Nothing is changed or deleted, no GPU is used.

The training itself gets past a broken file only where it decodes while it trains (cache_latents = false: another sample takes
the place); caching stops at the first one. Hence this check, which finds them all in one go.

The result is --output, one line per broken file: the file, a tab, the reason. The exit code is 1 when there are any.
What was found in order is remembered in <output>.progress, so a run that was stopped, or one after the broken files were
replaced, only reads the rest. --recheck forgets it. For several machines, give each --shard 0/4, 1/4, ... of the same dataset.
"""

import argparse
import concurrent.futures
import hashlib
import json
import multiprocessing
import os
import sys
import tarfile
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import toml
from PIL import Image
from tqdm import tqdm

from utils import broken_media, table_source
from utils.captions import NON_MEDIA_SUFFIXES
from utils.common import VIDEO_EXTENSIONS, is_file, write_atomic

FILES_PER_UNIT = 256
# A video whose container promises more frames than this share of what decodes is one whose download broke off. Headers
# that are off by a frame are common.
VIDEO_FRAMES_SHARE = 0.95
# More files than this that kill the process reading them are a fault of the machine.
MAX_DEADLY_FILES = 20


def check_video(file):
    import av
    with av.open(file) as container:
        stream = container.streams.video[0]
        promised = stream.frames
        if not promised and stream.duration and stream.average_rate:
            promised = int(stream.duration * stream.time_base * stream.average_rate)
        elif not promised and container.duration and stream.average_rate:
            promised = int(container.duration / av.time_base * stream.average_rate)
        stream.thread_type = 'AUTO'
        decoded = sum(1 for _ in container.decode(stream))
    if decoded == 0 or decoded < promised * VIDEO_FRAMES_SHARE:
        raise ValueError(f'only {decoded} of its {promised} frames can be decoded')


def check_image(file):
    with Image.open(file) as image:
        # Reads all of the file and skips most of the arithmetic: a jpeg is decoded at an eighth of its size.
        image.draft(None, (1, 1))
        image.load()


def check_open_file(file, name):
    if Path(name).suffix in VIDEO_EXTENSIONS:
        check_video(file)
    else:
        check_image(file)


def check_one(open_file, container, member):
    """None, or (name, reason) of a file that cannot be decoded. A volume that does not answer is waited for, and stops the
    check when it stays away (broken_media.find_broken)."""
    try:
        file = open_file()
        try:
            check_open_file(file, member if container is not None else table_source.media_path_label(member))
        finally:
            if hasattr(file, 'close'):
                file.close()
        return None
    except Exception as error:  # noqa: BLE001
        broken = broken_media.find_broken([(container, member)])
        if broken is not None:
            return broken.name, broken.reason
        if isinstance(error, ValueError) and 'frames can be decoded' in str(error):
            return broken_media.media_name(container, member), str(error)
        return None


def check_unit(unit):
    """(number of files read, [(name, reason)]) of a piece of work of list_units."""
    kind, where, detail = unit
    if kind == 'broken':
        return 0, [(where, detail)]
    broken, count = [], 0

    def check(open_file, container, member):
        nonlocal count
        count += 1
        found = check_one(open_file, container, member)
        if found is not None:
            broken.append(found)

    if kind == 'files':
        for name in detail:
            path = os.path.join(where, name)
            check(lambda: path, None, path)
    elif kind == 'tar':
        try:
            with tarfile.TarFile(where) as tar:
                for member in tar:
                    if member.isfile() and Path(member.name).suffix not in NON_MEDIA_SUFFIXES:
                        check(lambda: tar.extractfile(member), where, member.name)
        except tarfile.TarError as error:
            broken.append((where, f'{type(error).__name__}: {error}'))
    elif kind == 'table':
        number, media, listed = detail
        handle = table_source.table_file(where)
        rows = range(handle.starts[number], handle.starts[number + 1])
        try:
            for column in media:
                suffix = 'video' if column.endswith('video') else 'image'
                name = table_source.media_suffix(column, suffix, VIDEO_EXTENSIONS)
                for row, null in zip(rows, handle.null_mask(number, column)):
                    if not null:
                        reference = table_source.make_cell_ref(where, row, column, None, name)
                        check(lambda: table_source.open_media(reference), None, reference)
            for column, suffix in listed:
                name = table_source.media_suffix(column, suffix, VIDEO_EXTENSIONS)
                for row, length in zip(rows, handle.list_lengths(number, column)):
                    for index in range(length):
                        reference = table_source.make_cell_ref(where, row, column, index, name)
                        check(lambda: table_source.open_media(reference), None, reference)
        except (ValueError, OSError) as error:
            if getattr(error, 'errno', None) is not None:
                raise
            broken.append((f'{where}: rows {rows.start} to {rows.stop - 1}', f'{type(error).__name__}: {error}'))
    return count, broken


def group_of(name):
    return int.from_bytes(hashlib.blake2b(name.encode('utf-8', 'surrogateescape'), digest_size=8).digest(), 'big')


def file_units(directory, names):
    """The files in groups that a file added or removed does not reshuffle, so that the others stay known."""
    groups = 1
    while groups * FILES_PER_UNIT < len(names):
        groups *= 2
    grouped = {}
    for name in sorted(names):
        grouped.setdefault(group_of(name) % groups, []).append(name)
    return [('files', str(directory), group) for _, group in sorted(grouped.items())]


def media_in(directory):
    with os.scandir(directory) as entries:
        return [entry.name for entry in entries if is_file(entry) and Path(entry.name).suffix not in NON_MEDIA_SUFFIXES]


def conversation_images(directory):
    from models.beers_data import parse_row
    path = Path(directory['conversations'])
    root = Path(directory['path']) if directory.get('path') else path.parent
    images = set()
    with open(path, encoding='utf-8') as f:
        for number, line in enumerate(f, 1):
            if line.strip():
                parsed = parse_row(json.loads(line), f'{path}:{number}')
                images.update(str(root / image) for image in (parsed[2] if parsed[0] == 'chat' else ()))
    return images


def directory_units(directory):
    if 'conversations' in directory:
        return file_units('', conversation_images(directory))
    if 'table' in directory:
        source = table_source.TableSource(directory['table'], directory.get('table_columns'))
        units = []
        for file in source.files:
            try:
                handle = table_source.table_file(file)
            except RuntimeError as error:
                if getattr(error.__cause__, 'errno', None) is not None:
                    raise
                units.append(('broken', file, str(error)))
                continue
            media = [c for c in map(source.column, (*table_source.MEDIA_COLUMNS, table_source.MASK_COLUMN)) if handle.has_column(c)]
            listed = [(source.column(c), 'video' if c.endswith('video') else 'image') for c in table_source.CONTROL_COLUMNS
                      if handle.has_column(source.column(c))]
            units += [('table', file, (number, media, listed)) for number in range(handle.num_units)]
        return units
    units = []
    for key, value in directory.items():
        if key == 'path' or key == 'mask_path' or key.startswith('control_path'):
            names = media_in(value)
            tars = [name for name in names if key == 'path' and name.endswith('.tar')]
            units += [('tar', os.path.join(value, name), None) for name in sorted(tars)]
            units += file_units(value, set(names) - set(tars))
    return units


def dataset_configs(path):
    config = toml.load(path)
    if 'directory' in config:
        return [config]
    if 'dataset' not in config:
        raise SystemExit(f'{path} is neither a dataset config ([[directory]]) nor a training config (dataset = ...)')
    paths = [config['dataset'], *(e if isinstance(e, str) else e['config'] for e in config.get('eval_datasets', []))]
    return [toml.load(p) for p in paths]


def list_units(configs):
    units = {}
    for config in configs:
        for directory in config['directory']:
            found = directory_units(directory)
            mask = directory.get('default_mask_file', config.get('default_mask_file'))
            if mask is not None:
                found.append(('files', '', [str(mask)]))
            for unit in found:
                units[unit_key(unit)] = unit
    return units


def unit_key(unit):
    """What a clean result is remembered under: the names in it; of a tar or table also its size and time."""
    kind, where, detail = unit
    if kind != 'files':
        stat = os.stat(where)
        detail = [detail, stat.st_size, stat.st_mtime_ns]
    return hashlib.sha1(json.dumps([kind, where, detail]).encode()).hexdigest()


def unit_size(unit):
    kind, where, detail = unit
    if kind == 'files':
        return len(detail)
    if kind == 'table':
        handle = table_source.table_file(where)
        return handle.starts[detail[0] + 1] - handle.starts[detail[0]]
    return 0


def readers(count):
    # A fresh interpreter for each: listing the dataset leaves threads and open tables behind.
    return concurrent.futures.ProcessPoolExecutor(count, mp_context=multiprocessing.get_context('spawn'))


def read_units(units, workers, check=check_unit):
    """(key, (files read, broken)) of every unit, as they are done. A process that dies (a decoder that crashes, the kernel's
    out-of-memory killer) takes the pool with it: what was being read is then read again, one group at a time."""
    left, deadly = dict(units), []
    while left:
        reading = {}
        with readers(workers) as pool:
            waiting = iter(list(left.items()))
            try:
                while True:
                    # No more than the workers can read now, so that few are in doubt when one dies.
                    while len(reading) < workers and (item := next(waiting, None)) is not None:
                        reading[pool.submit(check, item[1])] = item[0]
                    if not reading:
                        break
                    for future in concurrent.futures.wait(reading, return_when=concurrent.futures.FIRST_COMPLETED).done:
                        result = future.result()
                        key = reading.pop(future)
                        del left[key]
                        yield key, result
            except BrokenProcessPool:
                print(f'WARNING: a process that reads files died (out of memory, or a crash in a decoder). The {len(reading)} '
                      'groups being read are read again, one at a time.', flush=True)
                try:
                    with readers(1) as pool:
                        pool.submit(check, ('files', '', [])).result()
                except BrokenProcessPool:
                    raise SystemExit('A process that reads files dies before it has read any: the machine is out of memory, or '
                                     'a library it loads crashes. This says nothing about the files.') from None
        for key in reading.values():
            yield key, read_alone(left.pop(key), check, deadly)


def read_alone(unit, check, deadly):
    """check(unit) in a process of its own; the file it dies of is found by halving the group."""
    with readers(1) as pool:
        try:
            return pool.submit(check, unit).result()
        except BrokenProcessPool:
            pass
    kind, where, detail = unit
    if kind == 'files' and len(detail) > 1:
        middle = len(detail) // 2
        parts = [read_alone((kind, where, part), check, deadly) for part in (detail[:middle], detail[middle:])]
        return sum(count for count, _ in parts), [found for _, broken in parts for found in broken]
    name = os.path.join(where, detail[0]) if kind == 'files' else where + (f': row group {detail[0]}' if kind == 'table' else '')
    deadly.append(name)
    if len(deadly) > MAX_DEADLY_FILES:
        raise SystemExit(f'{len(deadly)} files killed the process that read them, each alone, among them {name}. So many are more '
                         'likely a fault of the machine (too little memory, a broken decoder library) than of the files.')
    return unit_size(unit), [(name, 'the process that read it died (a crash in the decoder, or out of memory)')]


def parse_shard(value):
    try:
        index, count = map(int, value.split('/'))
    except ValueError:
        index, count = 0, 0
    if not 0 <= index < count:
        raise argparse.ArgumentTypeError(f'{value!r}: write it as 0/4, 1/4, 2/4 and 3/4 for four machines')
    return index, count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', required=True)
    parser.add_argument('--workers', type=int, default=len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count())
    parser.add_argument('--output', default='broken.txt')
    parser.add_argument('--shard', type=parse_shard, default=(0, 1), metavar='I/N')
    parser.add_argument('--recheck', action='store_true', help='read the files found in order before as well')
    args = parser.parse_args(argv)

    index, count = args.shard
    output = Path(args.output if count == 1 else f'{args.output}.{index}of{count}')
    progress = output.with_name(output.name + '.progress')
    units = list_units(dataset_configs(args.config))
    units = {key: unit for key, unit in units.items() if int(key[:8], 16) % count == index}
    known = set()
    if progress.exists() and not args.recheck:
        known = set(progress.read_text().split()) & set(units)
    left = {key: unit for key, unit in units.items() if key not in known}
    print(f'{len(units)} groups of files, {len(known)} of them found in order before')

    broken, files = [], 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(progress, 'w' if args.recheck else 'a') as done, \
            tqdm(total=sum(map(unit_size, left.values())), unit='file', smoothing=0.05) as bar:
        for key, (read, found) in read_units(left, max(args.workers, 1)):
            files += read
            bar.update(read)
            for name, reason in found:
                bar.write(f'{name}: {reason}')
            broken += found
            if not found:
                done.write(key + '\n')
                done.flush()
    lines = sorted({f'{name}\t{" ".join(reason.split())}' for name, reason in broken})
    write_atomic(output, ''.join(line + '\n' for line in lines).encode('utf-8', 'surrogateescape'))
    print(f'{files} files read, {len(lines)} broken: {output}' if lines else f'{files} files read, none is broken')
    return 1 if lines else 0


if __name__ == '__main__':
    sys.exit(main())
