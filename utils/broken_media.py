"""Pictures and videos that cannot be decoded when a training batch wants them.

The scan of a dataset opens every file but reads only its header, so a download that broke off half way gets through it.
Where the media is decoded during training ([model] cache_latents = false), such a file used to stop the run from inside a
DataLoader worker, without its name, and again at the same batch after every resume. BrokenMedia is how the decoding says
which file it was; SizeBucketDataset then draws another sample in its place.

A volume that fails to answer is another matter: the file may be fine. It is read again a few times, and then the run
stops, naming the file."""

import errno
import tarfile
import time

from PIL import Image

from utils import table_source
from utils.common import VIDEO_EXTENSIONS

# Seconds to wait before each further try at a file whose volume gave an I/O error.
VOLUME_RETRY_SECONDS = (2, 10, 30)
# As many unreadable files in a row are no accident: a directory that is gone or not mounted.
MAX_BROKEN_IN_A_ROW = 16


class BrokenMedia(Exception):
    """A sample has a file that cannot be decoded. `name` is the file, `error` what reading it raised."""

    def __init__(self, name, error):
        super().__init__(f'{name}: {type(error).__name__}: {error}')
        self.name = name
        self.error = error


def _is_volume_error(error):
    # PIL's own complaints (truncated, not an image) are OSErrors without an errno.
    return isinstance(error, OSError) and error.errno not in (None, errno.ENOENT)


def _decode(container, member):
    """Read one file to its end: `member` of the tar or table `container`, or the path or table cell `member`."""
    suffix = str(member).lower()
    is_video = any(suffix.endswith(extension) for extension in VIDEO_EXTENSIONS)

    def read(file):
        if is_video:
            from comfy_api.latest import InputImpl
            InputImpl.VideoFromFile(file).get_components()
        else:
            with Image.open(file) as image:
                image.load()

    if container is None:
        read(table_source.open_media(member))
    elif table_source.is_table_file(container):
        read(table_source.open_member((container, member)))
    else:
        with tarfile.TarFile(container) as tar:
            read(tar.extractfile(str(member)))


def find_broken(files):
    """The first of `files` ((container or None, member) pairs) that cannot be decoded, as a BrokenMedia, or None. An I/O
    error of the volume is waited out, and raised when it stays."""
    for container, member in files:
        name = table_source.media_path_label(member) if container is None else f'{container}: {member}'
        for wait in (*VOLUME_RETRY_SECONDS, None):
            try:
                _decode(container, member)
                break
            except Exception as error:  # noqa: BLE001
                if not _is_volume_error(error):
                    return BrokenMedia(name, error)
                if wait is None:
                    raise RuntimeError(f'{name} cannot be read from its volume, after {len(VOLUME_RETRY_SECONDS) + 1} '
                                       f'tries: {error}') from error
                print(f'WARNING: {name}: {error}. Reading it again in {wait} s.', flush=True)
                time.sleep(wait)
    return None


def read_or_find_broken(read, files):
    """read(), whose media are `files`. When it fails because one of them cannot be decoded, BrokenMedia; when they all
    can (the failure was the volume's and has passed, or has nothing to do with the files), read() once more, whose error
    is then the caller's."""
    try:
        return read()
    except Exception as error:
        broken = find_broken(files)
        if broken is not None:
            raise broken from error
    return read()
