"""Write uproot_objects.root, read by tests/objects.rs: objects as uproot 5.7 writes them, which differ from ROOT's
own in places (uproot writes TGraph class version 4, without fOption; ROOT 6.38 writes version 5).

    graph       TGraph of 3 points, y range set to [-1, 9]
    h1          TH1D from a NumPy histogram: 3 bins on [0, 3], contents 1, 2, 3, no flow
    h2          TH2D from a NumPy 2D histogram: 2 x 3 bins, contents 0..5 row by row in x

    cd <scratch dir> && python <repo>/tests/vectors/make_uproot_objects_fixture.py
    mv uproot_objects.root <repo>/tests/vectors/
"""

import numpy
import uproot

with uproot.recreate("uproot_objects.root") as f:
    f["graph"] = uproot.as_TGraph({"x": numpy.array([1.0, 2.0, 4.0]), "y": numpy.array([0.5, -2.0, 8.25])}, title="three points", minY=-1.0, maxY=9.0)
    f["h1"] = (numpy.array([1.0, 2.0, 3.0]), numpy.array([0.0, 1.0, 2.0, 3.0]))
    f["h2"] = (numpy.arange(6, dtype=numpy.float64).reshape(2, 3), numpy.array([0.0, 1.0, 2.0]), numpy.array([0.0, 0.5, 1.0, 1.5]))
