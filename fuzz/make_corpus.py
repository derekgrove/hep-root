"""Seed the fuzz corpora with the object bytes of every histogram, profile, efficiency and graph in the fixtures.

    python fuzz/make_corpus.py        (from the repository root; writes fuzz/corpus/<target>/)

Each seed is the target's input: a class selector byte (not for `efficiency`), the key length as two bytes (the
object's buffer origin) and the uncompressed object bytes.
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
