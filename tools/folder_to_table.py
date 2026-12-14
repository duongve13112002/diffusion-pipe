"""Convert a dataset folder to a Parquet or Arrow table that a [[directory]] reads with `table = ...`.

    python tools/folder_to_table.py --input data/edit --output data/edit_table
    python tools/folder_to_table.py --input data/edit --control data/edit_ref --control data/edit_ref2 \
        --mask data/edit_masks --output data/edit_table --format arrow
    python tools/folder_to_table.py --rechunk data/edit_table --output data/edit_table_small --row-group-mb 16

The output is a folder of shards (shard_00000.parquet, ...) and a manifest.json (schema version, shards
with their rows, sizes and sha256, the most reference images of a row). The schema is described in
utils/table_source.py. The media are stored as their files' bytes, so training decodes exactly what it
decoded from the folder; captions are read as the folder loader reads them (captions.json first, else the
.txt beside each file; --multiline-captions as multiline_captions = true).

Rows are sorted by kind (images, then videos) and aspect ratio unless --keep-order: the samples of one
size bucket then sit together, so caching a bucket reads a few row groups instead of every one, and a
row group holds one kind only. Image sizes are read from the file headers and stored; video sizes are
left empty and measured at the first metadata scan, by the same decoder training uses.

Parquet: media columns are stored uncompressed (jpg / png / mp4 are compressed already) and without
dictionaries, the small columns with zstd. A row group is about --row-group-mb of data: a Parquet reader
decodes a whole row group to read one row of it, so this is what each data loader process holds per
column (table_max_read_memory_mb checks it). Arrow files are memory mapped and read by row.

--rechunk rewrites an existing table (one file, or a folder of them) with other row groups or in the
other format, keeping its rows, order and columns.
"""

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from utils import table_source  # noqa: E402
from utils.captions import split_caption_lines  # noqa: E402
from utils.table_source import MANIFEST_FILE, SCHEMA_VERSION, TableSource, table_file  # noqa: E402

CAPTIONS_JSON_FILE = 'captions.json'
# The folder loader's (utils/captions.py NON_MEDIA_SUFFIXES), and .arrow, which is not media either.
NON_MEDIA_SUFFIXES = ('.txt', '.npz', '.json', '.parquet', '.arrow', '.bak', '.db')
BLOB_COLUMNS = ('image', 'video', 'mask', 'control_image', 'control_video')
MiB = 1024 * 1024


def video_extensions():
    import imageio
    extensions = set()
    for item in imageio.config.video_extensions:
        extensions.update((item.extension, item.extension.upper()))
    return extensions


def schema():
    image_item = pa.struct([('bytes', pa.large_binary()), ('width', pa.int32()), ('height', pa.int32())])
    video_item = pa.struct([('bytes', pa.large_binary()), ('width', pa.int32()), ('height', pa.int32()),
                            ('frames', pa.int32()), ('fps', pa.float32())])
    return pa.schema([
        ('sample_id', pa.string()),
        ('image', pa.large_binary()),
        ('video', pa.large_binary()),
        ('mask', pa.large_binary()),
        ('control_image', pa.list_(image_item)),
        ('control_video', pa.list_(video_item)),
        ('caption', pa.list_(pa.string())),
        ('width', pa.int32()),
        ('height', pa.int32()),
        ('frames', pa.int32()),
        ('fps', pa.float32()),
    ])


def files_by_stem(folder):
    """{stem: path} of the files of a folder, as the folder loader matches masks and references."""
    with os.scandir(folder) as entries:
        return {Path(entry.name).stem: Path(folder) / entry.name for entry in entries if entry.is_file()}


def image_size(path):
    with Image.open(path) as image:
        return image.size


def list_samples(args, videos):
    """The samples of the folder: (name, media path, is_video, (width, height) or None, captions or None,
    mask path or None, [reference paths])."""
    folder = Path(args.input)
    media = []
    with os.scandir(folder) as entries:
        for entry in entries:
            if not entry.is_file() or Path(entry.name).suffix in NON_MEDIA_SUFFIXES:
                continue
            if Path(entry.name).suffix == '.tar':
                raise SystemExit(f'{entry.path}: tar files are not converted; unpack them first.')
            media.append(folder / entry.name)
    media.sort()
    if not media:
        raise SystemExit(f'{folder} has no images or videos')
    captions_json = folder / CAPTIONS_JSON_FILE
    caption_data = None
    if captions_json.exists():
        with open(captions_json, encoding='utf-8-sig') as f:
            caption_data = json.load(f)
    masks = files_by_stem(args.mask) if args.mask else {}
    controls = [files_by_stem(folder) for folder in args.control]

    def sample(path):
        is_video = path.suffix in videos
        if caption_data is not None:
            captions = caption_data.get(path.name)
            if captions is not None and not isinstance(captions, list):
                raise SystemExit(f'{captions_json}: {path.name} must map to a list of captions')
        else:
            text_file = path.with_suffix('.txt')
            # As the folder loader splits it (utils/captions.py), with a JSON layout caption kept whole:
            # its lines are not captions of their own.
            captions = (split_caption_lines(text_file.read_text(encoding='utf-8-sig'), args.multiline_captions,
                                            layout_captions=True)
                        if text_file.exists() else None)
        references = []
        for number, stems in enumerate(controls, 1):
            reference = stems.get(path.stem)
            label = 'control_path' if number == 1 else f'control_path_{number}'
            if reference is None:
                if number == 1 or not args.allow_missing_controls:
                    raise SystemExit(f'No {label} file ({args.control[number - 1]}) for {path}')
                references.append(None)
            else:
                references.append(reference)
        while references and references[-1] is None:
            references.pop()
        if None in references:
            raise SystemExit(f'{path}: a reference is missing between others; a table keeps a sample\'s references '
                             'in order without gaps, so fill the gap or leave out the later ones')
        kinds = [reference.suffix in videos for reference in references]
        if kinds != sorted(kinds):
            raise SystemExit(f'{path}: a reference video comes before a reference image; a table stores the images '
                             '(control_image) before the videos (control_video), so list the image folders first')
        try:
            size = None if is_video else image_size(path)
        except Exception as e:
            # As the folder loader skips an image it cannot open, not a million-file conversion stopped by one.
            print(f'WARNING: {path} could not be opened ({type(e).__name__}: {e}). Skipping it.')
            return None
        return path.name, path, is_video, size, captions, masks.get(path.stem), references

    with ThreadPoolExecutor(args.workers) as pool:
        samples = list(pool.map(sample, media))
    skipped = samples.count(None)
    samples = [s for s in samples if s is not None]
    if skipped:
        print(f'Skipped {skipped} file(s) that could not be opened.')
    if not samples:
        raise SystemExit(f'{folder} has no image or video that can be opened')
    if not args.keep_order:
        samples.sort(key=lambda s: (s[2], 0.0 if s[3] is None else s[3][0] / s[3][1], s[0]))
    return samples


def read_row(sample, videos):
    name, path, is_video, size, captions, mask, references = sample
    images, clips = [], []
    for reference in references:
        data = reference.read_bytes()
        if reference.suffix in videos:
            clips.append({'bytes': data, 'width': None, 'height': None, 'frames': None, 'fps': None})
        else:
            width, height = image_size(reference)
            images.append({'bytes': data, 'width': width, 'height': height})
    data = path.read_bytes()
    return {
        'sample_id': name,
        'image': None if is_video else data,
        'video': data if is_video else None,
        'mask': None if mask is None else mask.read_bytes(),
        'control_image': images,
        'control_video': clips,
        'caption': captions,
        'width': None if size is None else size[0],
        'height': None if size is None else size[1],
        'frames': None if is_video else 1,
        'fps': None,
    }


def row_bytes(row):
    total = 0
    for column in BLOB_COLUMNS:
        value = row.get(column)
        if isinstance(value, (bytes, bytearray)):
            total += len(value)
        elif isinstance(value, list):
            total += sum(len(item['bytes']) for item in value if item.get('bytes') is not None)
    return total


def parquet_leaves(table_schema):
    """[(leaf path, Arrow type)] of a schema, as the Parquet writer names the leaf columns (list items are
    `list.element`)."""
    def walk(prefix, data_type):
        if pa.types.is_list(data_type) or pa.types.is_large_list(data_type):
            return walk(prefix + '.list.element', data_type.value_type)
        if pa.types.is_struct(data_type):
            return [leaf for field in data_type for leaf in walk(f'{prefix}.{field.name}', field.type)]
        return [(prefix, data_type)]
    return [leaf for field in table_schema for leaf in walk(field.name, field.type)]


def is_bytes(data_type):
    return pa.types.is_binary(data_type) or pa.types.is_large_binary(data_type)


def blob_columns(table_schema):
    """The top-level columns that hold media bytes, whatever they are called: a binary column, a struct with a
    binary field (a Hugging Face Image), or a list of either."""
    names = []
    for field in table_schema:
        if any(is_bytes(data_type) for leaf, data_type in parquet_leaves(pa.schema([field]))):
            names.append(field.name)
    return names


def row_sizes(array):
    """The media bytes of each row of a (chunked) column, as a list. Chunk by chunk: a Parquet binary column over
    2 GB comes in several chunks that cannot be joined into one binary array."""
    if isinstance(array, pa.ChunkedArray):
        return [size for chunk in array.chunks for size in row_sizes(chunk)]
    if is_bytes(array.type):
        return [length or 0 for length in pc.binary_length(array).to_pylist()]
    if pa.types.is_struct(array.type):
        sizes = [0] * len(array)
        for i in range(array.type.num_fields):
            sizes = [a + b for a, b in zip(sizes, row_sizes(array.field(i)))]
        return sizes
    if pa.types.is_list(array.type) or pa.types.is_large_list(array.type):
        counts = pc.fill_null(pc.list_value_length(array), 0).to_pylist()
        values = row_sizes(array.flatten())
        sizes, position = [], 0
        for count in counts:
            sizes.append(sum(values[position:position + count]))
            position += count
        return sizes
    return [0] * len(array)


class ShardWriter:
    """Writes row groups (Parquet) or record batches (Arrow) into shards of about shard_mb."""

    def __init__(self, output, table_format, table_schema, shard_mb, checksum):
        self.output = Path(output)
        self.format = table_format
        self.schema = table_schema
        self.shard_bytes = shard_mb * MiB
        self.checksum = checksum
        self.shards = []
        self.writer = None
        self.sink = None
        self.rows = 0
        self.written = 0

    def _open(self):
        name = f'shard_{len(self.shards):05d}.{self.format}'
        self.path = self.output / name
        if self.format == 'parquet':
            # By the path of each leaf column (caption.list.element, control_image.list.element.bytes): a name of
            # a top-level column does not match the leaves of a nested one, which then get the default (none).
            leaves = parquet_leaves(self.schema)
            blobs = [leaf for leaf, data_type in leaves if is_bytes(data_type)]
            compression = {leaf: ('NONE' if leaf in blobs else 'ZSTD') for leaf, _ in leaves}
            dictionary = [leaf for leaf, _ in leaves if leaf not in blobs]
            self.writer = pq.ParquetWriter(self.path, self.schema, compression=compression,
                                           use_dictionary=dictionary, write_statistics=True)
        else:
            self.sink = pa.OSFile(str(self.path), 'wb')
            self.writer = ipc.new_file(self.sink, self.schema)
        self.rows = 0
        self.written = 0

    def write(self, table, size):
        if self.writer is None:
            self._open()
        if self.format == 'parquet':
            self.writer.write_table(table, row_group_size=max(table.num_rows, 1))
        else:
            for batch in table.combine_chunks().to_batches(max_chunksize=max(table.num_rows, 1)):
                self.writer.write_batch(batch)
        self.rows += table.num_rows
        self.written += size
        if self.written >= self.shard_bytes:
            self.close_shard()

    def close_shard(self):
        if self.writer is None:
            return
        self.writer.close()
        if self.sink is not None:
            self.sink.close()
            self.sink = None
        self.writer = None
        entry = {'file': self.path.name, 'rows': self.rows, 'bytes': self.path.stat().st_size}
        if self.checksum:
            digest = hashlib.sha256()
            with open(self.path, 'rb') as f:
                for block in iter(lambda: f.read(16 * MiB), b''):
                    digest.update(block)
            entry['sha256'] = digest.hexdigest()
        self.shards.append(entry)


def prepare_output(output, *sources):
    """The output folder, made empty if new. Refused when it holds anything, or is a folder being read."""
    output = Path(output)
    for source in sources:
        if source is not None and output.resolve() == Path(source).resolve():
            raise SystemExit(f'{output} is the folder being converted; give another, empty folder')
    output.mkdir(parents=True, exist_ok=True)
    leftovers = sorted(p.name for p in output.iterdir())
    if leftovers:
        raise SystemExit(f'{output} already holds {", ".join(leftovers[:3])}...; give an empty folder')
    # Removed with the manifest, last: a conversion that was killed leaves it, and a table folder that holds it is
    # refused by training instead of being read as a prefix of the dataset.
    (output / table_source.CONVERTING_MARKER).write_text('this conversion did not finish\n')
    return output


def write_manifest(output, writer, table_format, max_controls, source):
    manifest = {'schema_version': SCHEMA_VERSION, 'format': table_format, 'source': str(source),
                'rows': sum(s['rows'] for s in writer.shards), 'max_controls': max_controls,
                'shards': writer.shards}
    temporary = Path(output) / (MANIFEST_FILE + '.tmp')
    temporary.write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding='utf-8')
    os.replace(temporary, Path(output) / MANIFEST_FILE)
    (Path(output) / table_source.CONVERTING_MARKER).unlink(missing_ok=True)
    return manifest


def convert(args):
    videos = video_extensions()
    output = prepare_output(args.output, args.input, args.mask, *args.control)
    samples = list_samples(args, videos)
    table_schema = schema()
    writer = ShardWriter(output, args.format, table_schema, args.shard_mb, not args.no_checksum)
    group, group_bytes, kind = [], 0, None
    flips = sum(1 for before, after in zip(samples, samples[1:]) if before[2] != after[2])
    if flips > 1:
        print(f'WARNING: --keep-order with images and videos interleaved ({flips} changes of kind): a row group holds '
              'one kind, so each change ends one and the table gets many small row groups. Leave --keep-order out '
              '(images and videos are then written apart).')

    def flush():
        nonlocal group, group_bytes
        if group:
            writer.write(pa.Table.from_pylist(group, schema=table_schema), group_bytes)
        group, group_bytes = [], 0

    def rows():
        # A window of files at a time: Executor.map submits everything at once, which would read the whole
        # dataset into memory before the first row group is written.
        window = args.workers * 4
        with ThreadPoolExecutor(args.workers) as pool:
            for start in range(0, len(samples), window):
                yield from pool.map(lambda s: read_row(s, videos), samples[start:start + window])

    for row in rows():
        is_video = row['video'] is not None
        if kind is not None and is_video != kind:
            flush()  # a row group holds images or videos, not both
        kind = is_video
        group.append(row)
        group_bytes += row_bytes(row)
        if group_bytes >= args.row_group_mb * MiB:
            flush()
    flush()
    writer.close_shard()
    max_controls = max((len(s[6]) for s in samples), default=0)
    manifest = write_manifest(output, writer, args.format, max_controls, Path(args.input).resolve())
    print(f'{manifest["rows"]} samples in {len(writer.shards)} shard(s) at {output}')


def rechunk(args):
    # A compressed Arrow input is read whole, once, to be rewritten; training refuses it.
    allowed = table_source.READ_COMPRESSED_ARROW
    table_source.READ_COMPRESSED_ARROW = True
    try:
        _rechunk(args)
    finally:
        table_source.READ_COMPRESSED_ARROW = allowed
        # A compressed input stays refused afterwards in this process too.
        table_source.forget_files(TableSource(args.rechunk).files)


def _rechunk(args):
    source = TableSource(args.rechunk)
    output = prepare_output(args.output, args.rechunk)
    first = table_file(source.files[0])
    table_schema = first.schema
    writer = ShardWriter(output, args.format, table_schema, args.shard_mb, not args.no_checksum)
    blobs = blob_columns(table_schema)
    pending, pending_bytes = [], 0
    for file in source.files:
        handle = table_file(file)
        if handle.schema != table_schema:
            raise SystemExit(f'{file}: its columns differ from {source.files[0]}; rechunk the files one by one')
        for unit in range(handle.num_units):
            # One row group at a time from the source, cut into rows of the target size.
            table = handle.read_unit(unit, table_schema.names)
            sizes = [0] * table.num_rows
            for column in blobs:
                sizes = [a + b for a, b in zip(sizes, row_sizes(table.column(column)))]
            start = 0
            for i, size in enumerate(sizes):
                pending_bytes += size
                if pending_bytes >= args.row_group_mb * MiB:
                    pending.append(table.slice(start, i + 1 - start))
                    writer.write(pa.concat_tables(pending), pending_bytes)
                    pending, pending_bytes, start = [], 0, i + 1
            if start < table.num_rows:
                pending.append(table.slice(start))
    if pending:
        writer.write(pa.concat_tables(pending), pending_bytes)
    writer.close_shard()
    max_controls = source.control_count()
    manifest = write_manifest(output, writer, args.format, max_controls, source.location.resolve())
    print(f'{manifest["rows"]} rows in {len(writer.shards)} shard(s) at {output}')


def verify(location):
    """Checks every shard of a table folder against the sizes and sha256 its manifest.json records, and returns the
    problems (an empty list: the table is what the converter wrote). A copy that stopped early or a flipped byte
    (an interrupted rsync into a pre-allocated file) shows here and nowhere else: training reads the sizes only."""
    location = Path(location)
    manifest_path = location / MANIFEST_FILE
    if not manifest_path.is_file():
        raise SystemExit(f'{location} has no {MANIFEST_FILE}: only a table written by this tool can be verified')
    with open(manifest_path, encoding='utf-8') as f:
        manifest = json.load(f)
    problems = []
    for shard in manifest['shards']:
        path = location / shard['file']
        if not path.is_file():
            problems.append(f'{path}: missing')
            continue
        if 'bytes' in shard and path.stat().st_size != shard['bytes']:
            problems.append(f'{path}: {path.stat().st_size} bytes, the manifest says {shard["bytes"]}')
            continue
        if 'sha256' not in shard:
            problems.append(f'{path}: the manifest has no sha256 for it (converted with --no-checksum)')
            continue
        digest = hashlib.sha256()
        with open(path, 'rb') as f:
            for block in iter(lambda: f.read(16 * MiB), b''):
                digest.update(block)
        if digest.hexdigest() != shard['sha256']:
            problems.append(f'{path}: the content does not match the sha256 in the manifest')
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--input', help='the dataset folder (images / videos with .txt captions or captions.json)')
    parser.add_argument('--control', action='append', default=[],
                        help='a folder of reference images, as control_path; again for control_path_2, ...')
    parser.add_argument('--mask', help='the folder of masks, as mask_path')
    parser.add_argument('--allow-missing-controls', action='store_true',
                        help='samples may lack their last references (allow_missing_controls)')
    parser.add_argument('--multiline-captions', action='store_true',
                        help='each line of a .txt is a caption (multiline_captions = true)')
    parser.add_argument('--rechunk', help='rewrite this table (a file or folder) instead of converting a folder')
    parser.add_argument('--verify', metavar='TABLE', help='check the shards of this table folder against the sizes and '
                        'sha256 of its manifest.json, then exit')
    parser.add_argument('--output', help='an empty folder for the shards and manifest.json')
    parser.add_argument('--format', choices=('parquet', 'arrow'), default='parquet')
    parser.add_argument('--row-group-mb', type=float, default=64.0,
                        help='media per Parquet row group or Arrow record batch (default 64)')
    parser.add_argument('--shard-mb', type=float, default=1024.0, help='media per shard file (default 1024)')
    parser.add_argument('--keep-order', action='store_true', help='keep the folder order instead of sorting')
    parser.add_argument('--no-checksum', action='store_true', help='leave sha256 out of the manifest')
    parser.add_argument('--workers', type=int, default=8, help='threads reading the files (default 8)')
    args = parser.parse_args(argv)
    if args.verify:
        problems = verify(args.verify)
        if problems:
            raise SystemExit('The table does not match its manifest:\n  ' + '\n  '.join(problems))
        print(f'{args.verify}: every shard matches its manifest.')
        return
    if not args.output:
        parser.error('--output is required')
    if args.row_group_mb <= 0 or args.shard_mb <= 0 or args.workers < 1:
        parser.error('--row-group-mb and --shard-mb must be positive, --workers at least 1')
    if bool(args.input) == bool(args.rechunk):
        parser.error('give --input (a folder to convert) or --rechunk (a table to rewrite)')
    if args.rechunk and (args.control or args.mask or args.allow_missing_controls or args.multiline_captions):
        parser.error('--control, --mask, --allow-missing-controls and --multiline-captions are for --input')
    if args.rechunk:
        rechunk(args)
    else:
        convert(args)


if __name__ == '__main__':
    main()
