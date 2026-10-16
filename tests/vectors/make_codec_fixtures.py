"""Regenerate codecs-*.root, the small ROOT files tests/bulk.rs reads, one per compression.

Taken from rapidity's tests/generate_root_fixture.py (2026-10-16), which keeps them as hex; here they are kept
as the files themselves, beside this script. Run with uproot 5.7.5: mamba run -n rowver python make_codec_fixtures.py
"""
import pathlib

import awkward as ak
import numpy as np
import uproot

COUNTS = [2, 0, 1, 3, 0, 1, 0]
CODECS = {"zlib": uproot.ZLIB(4), "lz4": uproot.LZ4(4), "zstd": uproot.ZSTD(5), "lzma": uproot.LZMA(3), "none": None}


def columns():
    """Seven entries of every kind the reader reads, each value a simple function of its position."""
    index = np.arange(7)
    inner = np.arange(sum(COUNTS))
    return {
        "f4": (index * 0.5).astype("f4"), "f8": index * -1.25, "i1": (index - 3).astype("i1"),
        "u1": (index + 250).astype("u1"), "i2": (index * -1000).astype("i2"), "u2": (index * 9000).astype("u2"),
        "i4": (index - 3).astype("i4") * 100000, "u4": (index + 4294967289).astype("u4"),
        "i8": index.astype("i8") - 2 ** 62, "u8": index.astype("u8") + np.uint64(2 ** 63),
        "b1": index % 2 == 1,
        "pt": ak.unflatten((inner * 1.5).astype("f4"), COUNTS),
        "id": ak.unflatten(inner.astype("i4") - 2, COUNTS),
        "ok": ak.unflatten(inner % 3 == 0, COUNTS),
    }


def main():
    """Write one file per compression beside this script, and the UUID uproot reports for each."""
    target = pathlib.Path(__file__).parent
    uuids = []
    for name, codec in CODECS.items():
        path = target / f"codecs-{name}.root"
        with uproot.recreate(path, compression=codec) as file:
            data = columns()
            tree = file.mktree("Events", {key: (ak.type(value).content if isinstance(value, ak.Array) else value.dtype)
                                          for key, value in data.items()})
            tree.extend({key: value[:4] for key, value in data.items()})
            tree.extend({key: value[4:] for key, value in data.items()})
            file.mktree("Empty", {"x": "float32", "list": "var * float32"})
            file["note"] = "not a tree"
        uuids.append(f"{name} {uproot.open(path).file.uuid}")
    (target / "codecs-uuids.txt").write_text("\n".join(uuids) + "\n")


if __name__ == "__main__":
    main()
