"""What a saved few-step model says about itself."""

import json
import os
import shutil
import struct


def add_metadata(path, entries):
    """Add strings to the metadata of a safetensors file, which ComfyUI and the hubs show. The tensors are copied as they are."""
    with open(path, 'rb') as source:
        size = struct.unpack('<Q', source.read(8))[0]
        header = json.loads(source.read(size))
        header['__metadata__'] = {**header.get('__metadata__', {}), **entries}
        text = json.dumps(header, separators=(',', ':')).encode()
        # The tensors start at a multiple of 8.
        text += b' ' * (-len(text) % 8)
        partial = f'{path}.partial'
        with open(partial, 'wb') as target:
            target.write(struct.pack('<Q', len(text)) + text)
            shutil.copyfileobj(source, target, 1 << 24)
    os.replace(partial, path)
