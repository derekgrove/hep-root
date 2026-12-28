"""Command-line interface for ``hep-root`` (backed by the unified pure-Rust CLI).

Subcommands:
- ``hep-root ls <file.root>`` — list keys, classes, sizes, tree/RNTuple entry counts
- ``hep-root fit <fitDiagnostics.root> [key]`` — inspect ``RooFitResult`` parameters, pulls, correlations
- ``hep-root eff <file.root> [key]`` — display ``TEfficiency`` tables with exact ROOT intervals
- ``hep-root diff <a.root> <b.root>`` — compare keys, trees, RNTuples, histograms, profiles, efficiencies, and ``RooWorkspace``s
- ``hep-root merge <out.root> <in1.root> <in2.root> ...`` — ``hadd``-style pure-Rust merging
- ``hep-root to-rntuple <in.root>:<tree> <out.root>[:<name>]`` — stream ``TTree`` → Format 1.0 ``ROOT::RNTuple``
- ``hep-root proxy [path]`` — inspect local RFC 3820 VOMS grid proxy certificate
"""

from __future__ import annotations

import os
import sys
from typing import Any, Sequence

from . import _hep_root as _ext  # type: ignore[attr-defined]

__all__ = ["main"]


def _split_at_colon(spec: str) -> tuple[str, str] | None:
    """Split ``spec`` around its last valid file/object separator colon, returning ``None`` if absent.

    Ignores colons inside URL ``scheme://authority``, URL query strings, Windows drive letters
    (``C:\\...``), and the names of files that exist.
    """
    start, stop = 0, len(spec)
    scheme = spec.find("://")
    if scheme != -1:
        start = spec.find("/", scheme + 3)
        if start == -1:
            return None
        query = spec.find("?", start)
        stop = stop if query == -1 else query
    elif os.path.exists(spec):
        return None
    colon = spec.rfind(":", start, stop)
    if colon == -1:
        return None
    file, key = spec[:colon], spec[colon + 1 :]
    if start == 0 and len(file) == 1 and file.isalpha() and key.startswith(("\\", "/")):
        return None
    return file, key


def _colon_in_directory(file: str, key: str) -> bool:
    """Return whether the colon sits inside a directory name (e.g. ``/dir:1/missing.root``) rather than before a key."""
    if "://" in file or not ("/" in key or "\\" in key):
        return False
    return os.path.isdir(file) or (not os.path.isfile(file) and key.lower().endswith(".root"))


def _split_open_spec(spec: str) -> tuple[str, str | None]:
    """Split ``<file.root>:<object>`` for :func:`hep_root.open`, returning ``(spec, None)`` if no object is specified."""
    parts = _split_at_colon(spec)
    if parts is None or not all(parts) or _colon_in_directory(*parts):
        return spec, None
    return parts


def _split_spec(spec: str, *, require_key: bool) -> tuple[str, str | None]:
    """Split ``<file.root>:<object>`` (or optional ``<file.root>[:<object>]``)."""
    if not spec:
        raise ValueError("specification cannot be empty")
    parts = _split_at_colon(spec)
    if parts is not None:
        # An optional object is a bare key name, so any colon preceding `/` or `\\` belongs to a directory path.
        in_directory = _colon_in_directory(*parts) if require_key else "/" in parts[1] or "\\" in parts[1]
        parts = None if in_directory else parts
    if parts is None:
        if require_key:
            raise ValueError(f"expected <file.root>:<path>, got {spec!r}")
        return spec, None
    if not all(parts):
        raise ValueError(f"invalid <file.root>:<path> specification {spec!r}")
    return parts


def _write_bytes(stream: Any, data: bytes) -> None:
    buf = getattr(stream, "buffer", None)
    if buf is not None:
        buf.write(data)
        buf.flush()
    else:
        stream.write(data.decode("utf-8", errors="replace"))
        stream.flush()


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the unified pure-Rust ``hep-root`` CLI."""
    args = list(sys.argv[1:] if argv is None else argv)
    rc, out, err = _ext.run_cli(args)
    try:
        if out:
            _write_bytes(sys.stdout, out)
        if err:
            _write_bytes(sys.stderr, err)
    except BrokenPipeError:
        return 0
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
