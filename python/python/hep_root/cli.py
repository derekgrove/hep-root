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


def _is_windows_drive_split(left: str, right: str) -> bool:
    return len(left) == 1 and left[0].isalpha() and right.startswith(("\\", "/"))


def _split_spec(spec: str, *, require_key: bool) -> tuple[str, str | None]:
    """Split ``<file.root>:<object>`` (or optional ``<file.root>[:<object>]``).

    Ignores colons inside URL ``scheme://authority``, URL query strings, Windows drive
    letters (``C:\\...``), and directory path components (``/dir:1/file.root``).
    """
    if not spec:
        raise ValueError("specification cannot be empty")

    # For URLs (scheme://authority/path:tree), ignore colons inside `scheme://authority`
    # and any `?query` suffix.
    search_start = 0
    search_end = len(spec)
    scheme_pos = spec.find("://")
    is_url = scheme_pos != -1
    if is_url:
        after_scheme = scheme_pos + 3
        slash = spec.find("/", after_scheme)
        if slash == -1:
            if require_key:
                raise ValueError(f"expected <file.root>:<path>, got {spec!r}")
            return spec, None
        search_start = slash
        qpos = spec.find("?", search_start)
        if qpos != -1:
            search_end = qpos
    elif os.path.exists(spec):
        if require_key:
            raise ValueError(f"expected <file.root>:<path>, got {spec!r}")
        return spec, None

    rel = spec[search_start:search_end].rfind(":")
    idx = (search_start + rel) if rel != -1 else -1
    if idx == -1:
        if require_key:
            raise ValueError(f"expected <file.root>:<path>, got {spec!r}")
        return spec, None

    file_part = spec[:idx]
    key_part = spec[idx + 1 :]
    if search_start == 0 and _is_windows_drive_split(file_part, key_part):
        if require_key:
            raise ValueError(f"expected <file.root>:<path>, got {spec!r}")
        return spec, None

    # A colon inside a directory component (e.g. `/tmp/dir:1/out.root`) has a path separator
    # in the right-hand part. For optional output specs (`require_key=False`), RNTuple names
    # are single key names, so any `/` or `\` in `key_part` means the colon belongs to a
    # directory name. For `require_key=True`, detect directory colons when `key_part` ends
    # with `.root` (or `file_part` is a directory) while still allowing `a.root:dir/Events`.
    has_sep = "/" in key_part or "\\" in key_part
    if has_sep:
        if not require_key:
            return spec, None
        if not is_url and (
            os.path.isdir(file_part)
            or (not os.path.isfile(file_part) and key_part.lower().endswith(".root"))
        ):
            raise ValueError(f"expected <file.root>:<path>, got {spec!r}")

    if not file_part or not key_part:
        raise ValueError(f"invalid <file.root>:<path> specification {spec!r}")
    return file_part, key_part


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
