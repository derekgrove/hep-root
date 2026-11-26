"""The XZ streams the decompression tests read, written with Python's lzma module (liblzma).

    python tests/vectors/make_xz_vectors.py        (from the repository root)

`block.bin` is the plain content of `block.xz` (an XZ stream with a CRC64 check and a 64 MiB dictionary) and of
`block.zst`. This writes the same content with the two other integrity checks a stream can carry, CRC32 (what ROOT
writes) and SHA-256, and `zeros.xz`: 64 MiB of zero bytes in 10 kB, a stream that produces far more than any block
around it can say.
"""

import lzma
import os

here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "block.bin"), "rb") as file:
    plain = file.read()
streams = {
    "block-crc32.xz": lzma.compress(plain, format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC32, preset=6),
    "block-sha256.xz": lzma.compress(plain, format=lzma.FORMAT_XZ, check=lzma.CHECK_SHA256, preset=6),
    "zeros.xz": lzma.compress(bytes(64 << 20), format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC32, preset=6),
}
for name, stream in streams.items():
    with open(os.path.join(here, name), "wb") as file:
        file.write(stream)
    print(name, len(stream), "bytes")
