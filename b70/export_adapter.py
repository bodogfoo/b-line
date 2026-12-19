#!/usr/bin/env python3
"""Export only the pinned Muse 1.5 rank-two LoRA. Requires numpy and gguf."""
import argparse
import hashlib
import os
from pathlib import Path
import tempfile

import gguf
import numpy as np

DIGEST = '97a585bd2b44ab335f3612791dc581679fbf6e980e3a3c77fcbbdcc90a64a123'
MAGIC = b'MUSE15R2'


def export(source, dest):
    if hashlib.sha256(source.read_bytes()).hexdigest() != DIGEST:
        raise ValueError('Unexpected GGUF SHA-256. Expected mrfakename 1.5 abliteration-lora.gguf')
    r = gguf.GGUFReader(str(source))
    for key, expected in [('general.architecture', 'muse-glimmer'), ('general.type', 'adapter'),
                          ('adapter.type', 'lora'), ('adapter.lora.alpha', 0.0)]:
        if r.fields[key].contents() != expected:
            raise ValueError(key)
    tensors = {t.name: t.data for t in r.tensors}
    if len(tensors) != 208 or len(r.tensors) != 208:
        raise ValueError('Expected 52 layers, two projections each, two tensors each')
    # llama-adapter.h treats alpha=0 as adapter_scale, which defaults to 1.
    # GGUFReader exposes rows first. No Q/K rotary permutation applies to O or down.
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp)/'weights'
        with out.open('wb') as stream:
            stream.write(MAGIC)
            for layer in range(52):
                for kind, width in [('attn_output', 4096), ('ffn_down', 19968)]:
                    for suffix, shape in [('a', (2, width)), ('b', (6656, 2))]:
                        name = f'blk.{layer}.{kind}.weight.lora_{suffix}'
                        matrix = tensors.pop(name)
                        if matrix.shape != shape or matrix.dtype != np.float32 or not np.isfinite(matrix).all():
                            raise ValueError(name)
                        stream.write(matrix.astype('<f4', copy=False).tobytes(order='C'))
        os.link(out, dest)  # Never overwrite the source or an existing output.
    print(hashlib.sha256(dest.read_bytes()).hexdigest(), dest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    export(args.source, args.dest)
