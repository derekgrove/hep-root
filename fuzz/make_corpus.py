"""Seed the fuzz corpora with the object bytes of every histogram, profile, efficiency and graph in the fixtures.

    python fuzz/make_corpus.py        (from the repository root; writes fuzz/corpus/<target>/)

Each seed is the target's input: a class selector byte (not for `efficiency`), the key length as two bytes (the
object's buffer origin) and the uncompressed object bytes. For `decompress` it is the object's length in three
bytes and its compressed bytes: every compressed object of the fixtures (zlib, LZ4, zstd and LZMA among them) and
the block files.
"""

import glob
import os
import re

import uproot

HISTOGRAMS = ["TH1C", "TH1S", "TH1I", "TH1L", "TH1F", "TH1D", "TH2C", "TH2S", "TH2I", "TH2L", "TH2F", "TH2D", "TH3C", "TH3S", "TH3I", "TH3L", "TH3F", "TH3D"]
GRAPHS = ["TGraph", "TGraphErrors", "TGraphAsymmErrors"]
PROFILES = ["TProfile", "TProfile2D"]


def target(classname):
    if classname in HISTOGRAMS:
        return "histogram", bytes([HISTOGRAMS.index(classname)])
    if classname in PROFILES:
        return "profile", bytes([PROFILES.index(classname)])
    if classname in GRAPHS:
        return "graph", bytes([GRAPHS.index(classname)])
    if classname == "TEfficiency":
        return "efficiency", b""
    return None, None


here = os.path.dirname(os.path.abspath(__file__))
for path in sorted(glob.glob(os.path.join(here, "..", "tests", "vectors", "*.root"))):
    file = uproot.open(path)
    for name, classname in file.iterclassnames(recursive=True, cycle=True):
        which, selector = target(classname)
        if which is None:
            continue
        key = file.key(name)
        chunk, cursor = key.get_uncompressed_chunk_cursor()
        data = chunk.raw_data.tobytes()[cursor.index:]
        assert len(data) == key.fObjlen, (path, name, len(data), key.fObjlen)
        os.makedirs(os.path.join(here, "corpus", which), exist_ok=True)
        seed = re.sub(r"[^A-Za-z0-9]+", "_", f"{os.path.basename(path)}_{name}")
        with open(os.path.join(here, "corpus", which, seed), "wb") as out:
            out.write(selector + key.fKeylen.to_bytes(2, "big") + data)

os.makedirs(os.path.join(here, "corpus", "decompress"), exist_ok=True)
for path in sorted(glob.glob(os.path.join(here, "..", "tests", "vectors", "*.root"))):
    with open(path, "rb") as raw:
        content = raw.read()
    file = uproot.open(path)
    for name, classname in file.iterclassnames(recursive=True, cycle=True):
        key = file.key(name)
        if not key.is_compressed or key.fObjlen >= 1 << 24:
            continue
        body = content[key.fSeekKey + key.fKeylen:key.fSeekKey + key.fNbytes]
        seed = re.sub(r"[^A-Za-z0-9]+", "_", f"{os.path.basename(path)}_{name}")
        with open(os.path.join(here, "corpus", "decompress", seed), "wb") as out:
            out.write(key.fObjlen.to_bytes(3, "little") + body)
vectors = os.path.join(here, "..", "tests", "vectors")
plain = os.path.getsize(os.path.join(vectors, "block.bin"))
for name, algorithm in [("block.xz", b"XZ"), ("block-crc32.xz", b"XZ"), ("block-sha256.xz", b"XZ"), ("block.zst", b"ZS")]:
    with open(os.path.join(vectors, name), "rb") as raw:
        stream = raw.read()
    block = algorithm + b"\0" + len(stream).to_bytes(3, "little") + plain.to_bytes(3, "little") + stream
    with open(os.path.join(here, "corpus", "decompress", name.replace(".", "_")), "wb") as out:
        out.write(plain.to_bytes(3, "little") + block)
