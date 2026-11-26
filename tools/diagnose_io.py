"""Diagnose why the first open is slow on this computer (Windows: ~30 s, macOS: ~11 s).

    python tools/diagnose_io.py PATH_TO_CSV [--workers 8] [--skip-summary]

Run it from the repository root, with the viewer's environment. Each section times one
suspect on its own, so the slow part shows up as one large number:

  1. Imports          how long one new Python process needs to import numpy, pandas,
                      pyarrow, numba and core.fast_io (each worker pays this on Windows)
  2. Pool start       starting the worker pool: with no imports vs with core.fast_io
  3. Opening a file   1024 x (open, seek, read 4 KB, close), one process
  4. Line count       counting lines, one process, whole file in large reads
  5. Index            build_index's work in a pool that is already started,
                      for 1024 / 256 / 64 / 16 blocks (the app uses 1024)
  6. Summary          summarize's work in a pool that is already started, vs
                      fast_io.summarize as the app calls it (starts its own pool)

This file imports only the standard library at the top, so the workers in section 2
("no imports") and section 4 start without numpy or pandas.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

READ_MB = 16                       # read size per call, as in fast_io._count_lines
BLOCK_COUNTS = (1024, 256, 64, 16)
N_OPENS = 1024


def line(name: str, seconds: float, note: str = "") -> None:
    print(f"  {name:<46}{seconds:8.2f} s  {note}", flush=True)


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return time.perf_counter() - t0, out


# ---------------------------------------------------------------- workers (stdlib only)

def _noop(_: int) -> int:
    return os.getpid()


def _import_fast_io() -> None:
    from core import fast_io  # noqa: F401


def _count_lines_light(args: tuple[str, int, int]) -> int:
    path, a, b = args
    n = 0
    with open(path, "rb") as f:
        f.seek(a)
        left = b - a
        while left > 0:
            buf = f.read(min(left, READ_MB << 20))
            n += buf.count(b"\n")
            left -= len(buf)
    return n


# ---------------------------------------------------------------- sections

def section_imports() -> None:
    print("\n1. Imports (one new process each, so nothing is already loaded)")
    for mod in ("numpy", "pandas", "pyarrow.csv", "numba", "core.fast_io"):
        code = (f"import sys, time; sys.path.insert(0, {str(REPO)!r}); "
                f"t = time.perf_counter(); import {mod}; print(time.perf_counter() - t)")
        t_all, out = timed(lambda: subprocess.run([sys.executable, "-c", code],
                                                  capture_output=True, text=True))
        if out.returncode != 0:
            print(f"  {'import ' + mod:<46}  failed:{out.stderr.strip().splitlines()[-1]}")
            continue
        line(f"import {mod}", float(out.stdout.strip()),
             f"(whole process incl. Python start: {t_all:.2f} s)")


def section_pool(workers: int) -> None:
    print(f"\n2. Pool start ({workers} workers; time until every worker has answered)")
    t, _ = timed(lambda: _start_pool(workers, None))
    line("pool, no imports", t)
    t, _ = timed(lambda: _start_pool(workers, _import_fast_io))
    line("pool, importing core.fast_io", t, "<- paid twice per first open (index + summary)")


def _start_pool(workers: int, initializer) -> None:
    with ProcessPoolExecutor(workers, initializer=initializer) as ex:
        list(ex.map(_noop, range(workers)))


def section_open(path: Path) -> None:
    print(f"\n3. Opening the file ({N_OPENS} x open + seek + read 4 KB + close, one process)")
    size = path.stat().st_size

    def run() -> None:
        for k in range(N_OPENS):
            with open(path, "rb") as f:
                f.seek(size * k // N_OPENS)
                f.read(4096)

    t, _ = timed(run)
    line(f"{N_OPENS} opens", t, f"({t / N_OPENS * 1000:.2f} ms per open)")


def section_count(path: Path) -> None:
    print(f"\n4. Line count, one process, whole file ({READ_MB} MB reads)")
    size = path.stat().st_size
    t, n = timed(lambda: _count_lines_light((str(path), 0, size)))
    line("count lines", t, f"({size / t / 1e6:.0f} MB/s, {n:,} lines)")


def section_index(path: Path, workers: int) -> None:
    from core import fast_io

    print(f"\n5. Index work in a pool that is already started ({workers} workers)")
    with ProcessPoolExecutor(workers, initializer=_import_fast_io) as ex:
        list(ex.map(_noop, range(workers)))  # start every worker before timing
        for n_blocks in BLOCK_COUNTS:
            bounds = fast_io._block_bounds(path, n_blocks)
            jobs = [(str(path), a, b) for a, b in bounds]
            t, _ = timed(lambda: list(ex.map(_count_lines_light, jobs, chunksize=16)))
            note = "<- the app's setting" if n_blocks == 1024 else ""
            line(f"{n_blocks} blocks", t, f"({path.stat().st_size / t / 1e6:.0f} MB/s) {note}")
    fast_io.shutdown_workers()
    t, _ = timed(lambda: fast_io.build_index(path, workers=workers))
    line("fast_io.build_index, workers not started yet", t, "(starts the shared pool)")


def section_summary(path: Path, workers: int) -> None:
    from core import fast_io

    print(f"\n6. Summary ({workers} workers)")
    idx = fast_io.build_index(path, workers=workers)
    use_numba = fast_io.HAVE_NUMBA and path.stat().st_size >= fast_io.NUMBA_MIN_BYTES
    jobs = [(str(path), int(a), int(b), int(r), 50, use_numba)
            for a, b, r in zip(idx.byte_starts, idx.byte_ends, idx.row_starts)]
    with ProcessPoolExecutor(workers, initializer=_import_fast_io) as ex:
        t_warm, _ = timed(lambda: list(ex.map(fast_io._summarize_block, jobs[:workers], chunksize=1)))
        line("warm-up: first block on each worker", t_warm,
             "(numba import + loading the compiled kernel)" if use_numba else "")
        t, _ = timed(lambda: list(ex.map(fast_io._summarize_block, jobs, chunksize=4)))
        line("all blocks, pool already started", t, f"({path.stat().st_size / t / 1e6:.0f} MB/s)")
    fast_io.shutdown_workers()
    t, _ = timed(lambda: fast_io.summarize(idx, workers=workers))
    line("fast_io.summarize, workers not started yet", t, "(starts the shared pool)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--skip-summary", action="store_true", help="skip section 6 (about 30 s)")
    args = ap.parse_args()
    path, w = args.csv, args.workers

    print(f"python {sys.version.split()[0]} on {sys.platform}, {os.cpu_count()} logical cores, "
          f"file {path.stat().st_size / 1e9:.2f} GB")
    section_imports()
    section_pool(w)
    section_open(path)
    section_count(path)
    section_index(path, w)
    if not args.skip_summary:
        section_summary(path, w)


if __name__ == "__main__":
    main()
