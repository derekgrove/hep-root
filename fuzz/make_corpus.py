"""Seed the fuzz corpora with the object bytes of every histogram, profile, efficiency, graph and RooFit object in the
fixtures, plus v0.6.0 `merge`, `roofit_deep`, and `convert` seeds.

    python fuzz/make_corpus.py [<corpus directory>]   (from the repository root; default fuzz/corpus; writes <target>/)

Each seed is the target's input: a class selector byte (not for `efficiency`), the key length as two bytes (the
object's buffer origin) and the uncompressed object bytes. For `roofit`, each RooFit object is also seeded paired
with its file's streamer-info record (selectors 5 to 8: the record's origin, length and bytes, then the object), and
the record is seeded alone (selectors 4 and 9). For `roofit_deep`, every v0.6.0 RooFit/RooStats object (`RooDataHist`,
`RooDataSet`, `RooHistPdf`, `RooFormulaVar`, `RooStats::ModelConfig`, `RooStats::HypoTestResult`,
`RooStats::HypoTestInverterResult`, `RooWorkspace`) is seeded both with built-in `roofit_v06.root` streamer infos
(selectors 0..7) and paired with its file's streamer-info record (selectors 8..15). For `merge`, single-file and
multi-file combinations from `tests/vectors/*.root` are seeded with varied option bytes. For `convert`, whole-file
fixtures containing `TTree`s are seeded with varied conversion flags. For `decompress` a seed is the object's length
in three bytes and its compressed bytes: every compressed object of the fixtures (zlib, LZ4, zstd and LZMA among
them) and the block files. The `rntuple` seeds are each RNTuple of the fixtures as that target takes it (its anchor's
links, its first page list and the whole file) and one page of every column type.
"""

import glob
import os
import random
import re
import struct
import sys

import uproot

HISTOGRAMS = ["TH1C", "TH1S", "TH1I", "TH1L", "TH1F", "TH1D", "TH2C", "TH2S", "TH2I", "TH2L", "TH2F", "TH2D", "TH3C", "TH3S", "TH3I", "TH3L", "TH3F", "TH3D"]
GRAPHS = ["TGraph", "TGraphErrors", "TGraphAsymmErrors"]
PROFILES = ["TProfile", "TProfile2D"]
ROOFIT = ["RooFitResult", "RooArgSet", "RooArgList", "RooWorkspace"]
ROOFIT_DEEP = [
    "RooDataHist",
    "RooDataSet",
    "RooHistPdf",
    "RooFormulaVar",
    "RooStats::ModelConfig",
    "RooStats::HypoTestResult",
    "RooStats::HypoTestInverterResult",
    "RooWorkspace",
]


def target(classname):
    if classname in HISTOGRAMS:
        return "histogram", bytes([HISTOGRAMS.index(classname)])
    if classname in PROFILES:
        return "profile", bytes([PROFILES.index(classname)])
    if classname in GRAPHS:
        return "graph", bytes([GRAPHS.index(classname)])
    if classname in ROOFIT:
        return "roofit", bytes([ROOFIT.index(classname)])
    if classname == "TEfficiency":
        return "efficiency", b""
    return None, None


def streamer_record(file):
    """A file's streamer-info record (the TList at fSeekInfo, uncompressed) and its key length."""
    rf = file.file
    chunk = rf.source.chunk(rf.fSeekInfo, rf.fSeekInfo + rf.fNbytesInfo)
    key = uproot.reading.ReadOnlyKey(chunk, uproot.source.cursor.Cursor(rf.fSeekInfo), {}, rf, rf, read_strings=True)
    chunk, cursor = key.get_uncompressed_chunk_cursor()
    return chunk.raw_data.tobytes()[cursor.index:], key.fKeylen


here = os.path.dirname(os.path.abspath(__file__))
corpus = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "corpus")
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
        os.makedirs(os.path.join(corpus, which), exist_ok=True)
        seed = re.sub(r"[^A-Za-z0-9]+", "_", f"{os.path.basename(path)}_{name}")
        with open(os.path.join(corpus, which, seed), "wb") as out:
            out.write(selector + key.fKeylen.to_bytes(2, "big") + data)
        if which == "roofit":
            record, keylen = streamer_record(file)
            origins = key.fKeylen.to_bytes(2, "big") + keylen.to_bytes(2, "big")
            with open(os.path.join(corpus, which, seed + "_with_infos"), "wb") as out:
                out.write(bytes([selector[0] + 5]) + origins + len(record).to_bytes(4, "big") + record + data)
            for s, head in ((4, keylen.to_bytes(2, "big")), (9, origins + len(record).to_bytes(4, "big"))):
                name = re.sub(r"[^A-Za-z0-9]+", "_", f"{os.path.basename(path)}_streamer_infos_{s}")
                with open(os.path.join(corpus, which, name), "wb") as out:
                    out.write(bytes([s]) + head + record)

os.makedirs(os.path.join(corpus, "decompress"), exist_ok=True)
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
        with open(os.path.join(corpus, "decompress", seed), "wb") as out:
            out.write(key.fObjlen.to_bytes(3, "little") + body)
vectors = os.path.join(here, "..", "tests", "vectors")
plain = os.path.getsize(os.path.join(vectors, "block.bin"))
for name, algorithm in [("block.xz", b"XZ"), ("block-crc32.xz", b"XZ"), ("block-sha256.xz", b"XZ"), ("block.zst", b"ZS")]:
    with open(os.path.join(vectors, name), "rb") as raw:
        stream = raw.read()
    block = algorithm + b"\0" + len(stream).to_bytes(3, "little") + plain.to_bytes(3, "little") + stream
    with open(os.path.join(corpus, "decompress", name.replace(".", "_")), "wb") as out:
        out.write(plain.to_bytes(3, "little") + block)

os.makedirs(os.path.join(corpus, "rntuple"), exist_ok=True)
for path in sorted(glob.glob(os.path.join(here, "..", "tests", "vectors", "rntuple_*.root"))):
    file = uproot.open(path)
    whole = open(path, "rb").read()
    for name, classname in file.iterclassnames(cycle=False):
        if classname != "ROOT::RNTuple":
            continue
        ntuple = file[name]
        links = [ntuple.member(m) for m in ["fSeekHeader", "fNBytesHeader", "fLenHeader", "fSeekFooter", "fNBytesFooter", "fLenFooter", "fMaxKeySize"]]
        groups = ntuple.footer.cluster_group_records
        page_list = groups[0].page_list_link.locator if groups else None
        links += [page_list.offset, page_list.num_bytes] if page_list else [0, 0]
        seed = re.sub(r"[^A-Za-z0-9]+", "_", f"{os.path.basename(path)}_{name}")
        with open(os.path.join(corpus, "rntuple", seed), "wb") as out:
            out.write(b"\x01" + struct.pack("<9Q", *links) + whole)
# One page of each column type, of random bytes: (code, bits).
generator = random.Random(1)
for code, bits in [(0, 1), (1, 8), (2, 8), (3, 8), (4, 8), (5, 16), (6, 16), (7, 32), (8, 32), (9, 64), (10, 64), (11, 16), (12, 32), (13, 64), (14, 32), (15, 64), (16, 96), (17, 16), (18, 16), (19, 32), (20, 32), (21, 64), (22, 64), (23, 16), (24, 32), (25, 64), (26, 32), (27, 64), (28, 12), (29, 7)]:
    elements = 37
    body = bytes(generator.randrange(256) for _ in range((elements * bits + 7) // 8))
    with open(os.path.join(corpus, "rntuple", f"page_{code:02x}"), "wb") as out:
        out.write(b"\x00" + struct.pack("<HHI", code, bits, elements) + body)

# v0.6.0 `roofit_deep` corpus: every deeper RooFit/RooStats object from all fixtures (including roofit_v06.root).
os.makedirs(os.path.join(corpus, "roofit_deep"), exist_ok=True)
for path in sorted(glob.glob(os.path.join(vectors, "*.root"))):
    file = uproot.open(path)
    base = os.path.basename(path)
    si_cache = None
    for name, classname in file.iterclassnames(recursive=True, cycle=True):
        if classname not in ROOFIT_DEEP:
            continue
        sel = ROOFIT_DEEP.index(classname)
        key = file.key(name)
        chunk, cursor = key.get_uncompressed_chunk_cursor()
        data = chunk.raw_data.tobytes()[cursor.index:]
        assert len(data) == key.fObjlen, (path, name, len(data), key.fObjlen)
        seed = re.sub(r"[^A-Za-z0-9]+", "_", f"{base}_{name}")
        with open(os.path.join(corpus, "roofit_deep", seed), "wb") as out:
            out.write(bytes([sel]) + key.fKeylen.to_bytes(2, "big") + data)
        if si_cache is None:
            si_cache = streamer_record(file)
        record, keylen = si_cache
        origins = key.fKeylen.to_bytes(2, "big") + keylen.to_bytes(2, "big")
        with open(os.path.join(corpus, "roofit_deep", seed + "_with_infos"), "wb") as out:
            out.write(bytes([sel + 8]) + origins + len(record).to_bytes(4, "big") + record + data)

# v0.6.0 `merge` corpus: single-file and 2-/3-file merge seeds with varied flags (fast copy, re-encode, codecs, 64-bit).
os.makedirs(os.path.join(corpus, "merge"), exist_ok=True)
MERGE_SINGLES = [
    ("histograms.root", 0x01),          # 1 file, fast_copy=true, None
    ("codecs-lz4.root", 0x09),          # 1 file, fast_copy=true, Lz4
    ("codecs-zstd.root", 0x0d),         # 1 file, fast_copy=true, Zstd
    ("codecs-zlib.root", 0x04),         # 1 file, fast_copy=false, Zlib
    ("objects.root", 0x03),             # 1 file, fast_copy=true, ErrorOnMismatch
    ("rntuple_types.root", 0x05),       # 1 file, RNTuple, Zlib
    ("rntuple_codecs.root", 0x0d),      # 1 file, RNTuple, Zstd
    ("uproot_flat.root", 0x05),         # 1 file, nested dirs + trees, Zlib
    ("write_reference.root", 0x01),     # 1 file, rich analysis objects
    ("scalar_strings.root", 0x00),      # 1 file, string branches re-encode
    ("stl_vectors.root", 0x08),         # 1 file, STL vector branches re-encode
]
for fname, flags in MERGE_SINGLES:
    fpath = os.path.join(vectors, fname)
    if os.path.exists(fpath):
        raw = open(fpath, "rb").read()
        seed = re.sub(r"[^A-Za-z0-9]+", "_", f"single_{fname}")
        with open(os.path.join(corpus, "merge", seed), "wb") as out:
            out.write(bytes([flags]) + raw)

MERGE_PAIRS = [
    ("histograms.root", "histograms.root", 0x11),            # 2 files, fast_copy, None
    ("histograms.root", "histograms.root", 0x35),            # 2 files, 64-bit threshold=4096, Zlib
    ("codecs-lz4.root", "codecs-lz4.root", 0x19),            # 2 files, matching LZ4 fast-copy
    ("codecs-lz4.root", "codecs-zstd.root", 0x1f),           # 2 files, mixed codecs + ErrorOnMismatch
    ("codecs-none.root", "codecs-zlib.root", 0x18),          # 2 files, re-encode to LZ4
    ("rntuple_types.root", "rntuple_types.root", 0x15),      # 2 files, RNTuple append
    ("uproot_flat.root", "uproot_flat.root", 0x15),          # 2 files, nested dirs + fast-copy trees
    ("objects.root", "histograms.root", 0x13),               # 2 files, mixed objects + ErrorOnMismatch
]
for f1, f2, flags in MERGE_PAIRS:
    p1, p2 = os.path.join(vectors, f1), os.path.join(vectors, f2)
    if os.path.exists(p1) and os.path.exists(p2):
        b1, b2 = open(p1, "rb").read(), open(p2, "rb").read()
        if len(b1) + len(b2) + 5 <= 256 * 1024:
            seed = re.sub(r"[^A-Za-z0-9]+", "_", f"pair_{f1}_{f2}_{flags:02x}")
            with open(os.path.join(corpus, "merge", seed), "wb") as out:
                out.write(bytes([flags]) + len(b1).to_bytes(4, "big") + b1 + b2)

MERGE_TRIPLES = [
    ("histograms.root", "histograms.root", "histograms.root", 0x25),
    ("codecs-none.root", "codecs-lz4.root", "codecs-zstd.root", 0x2d),
]
for f1, f2, f3, flags in MERGE_TRIPLES:
    p1, p2, p3 = os.path.join(vectors, f1), os.path.join(vectors, f2), os.path.join(vectors, f3)
    if os.path.exists(p1) and os.path.exists(p2) and os.path.exists(p3):
        b1, b2, b3 = open(p1, "rb").read(), open(p2, "rb").read(), open(p3, "rb").read()
        if len(b1) + len(b2) + len(b3) + 9 <= 256 * 1024:
            seed = re.sub(r"[^A-Za-z0-9]+", "_", f"triple_{f1}_{f2}_{f3}")
            with open(os.path.join(corpus, "merge", seed), "wb") as out:
                out.write(bytes([flags]) + len(b1).to_bytes(4, "big") + len(b2).to_bytes(4, "big") + b1 + b2 + b3)

# v0.6.0 `convert` corpus: TTree fixtures with varied conversion flags (Error/Skip, StdVector/RVec, codecs, clusters).
os.makedirs(os.path.join(corpus, "convert"), exist_ok=True)
CONVERT_SEEDS = [
    ("tree_v05.root", 0x1c),            # Error, StdVector, Zstd, checksums, multi-cluster
    ("tree_v05.root", 0x3b),            # Skip, RVec, Lz4, checksums, single-cluster
    ("stl_vectors.root", 0x14),         # Error, StdVector, Zlib, checksums
    ("scalar_strings.root", 0x10),      # Error, StdVector, None, checksums
    ("codecs-lz4.root", 0x1e),          # Error, RVec, Zstd, checksums, multi-cluster
    ("codecs-zstd.root", 0x58),         # Error, StdVector, Lz4, checksums, batch=32
    ("codecs-zlib.root", 0x04),         # Error, StdVector, Zlib, no checksums
    ("codecs-none.root", 0x20),         # Error, StdVector, None, single-cluster
    ("codecs-lzma.root", 0x1c),         # Error, StdVector, Zstd, checksums
    ("uproot_flat.root", 0x1a),         # Error, RVec, Lz4, checksums
    ("embedded_basket.root", 0x1c),     # Error, StdVector, Zstd, checksums
    ("objects.root", 0x11),             # Skip, StdVector, None, checksums
    ("analysis_objects.root", 0x15),    # Skip, StdVector, Zlib, checksums
    ("histograms.root", 0x00),          # non-tree file (negative/edge seed)
    ("write_reference.root", 0x19),     # Skip, StdVector, Lz4, checksums
]
for fname, flags in CONVERT_SEEDS:
    fpath = os.path.join(vectors, fname)
    if os.path.exists(fpath):
        raw = open(fpath, "rb").read()
        if len(raw) + 1 <= 256 * 1024:
            seed = re.sub(r"[^A-Za-z0-9]+", "_", f"{fname}_{flags:02x}")
            with open(os.path.join(corpus, "convert", seed), "wb") as out:
                out.write(bytes([flags]) + raw)
