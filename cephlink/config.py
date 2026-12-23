"""Where things live, and one way to run a function over many cases in parallel.

Three folders, each set by an environment variable (or by the matching option of the `cephlink` command):
  CEPHLINK_DATA    preprocessed Aariz images and the tools' outputs   default <repo>/data/aariz      (--data)
  CEPHLINK_OUT     results of every experiment                        default <repo>/outputs         (--out-dir)
  CEPHLINK_PDDCA   the PDDCA-Lite CT dataset (only for `cephlink ct`) default <repo>/data/PDDCA-Lite
"""
import multiprocessing
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PROGRAMS = REPO / "programs"
DEFINITIONS = REPO / "definitions" / "landmarks.json"


def data_dir():
    return Path(os.environ.get("CEPHLINK_DATA") or REPO / "data" / "aariz")


def pddca_dir():
    return Path(os.environ.get("CEPHLINK_PDDCA") or REPO / "data" / "PDDCA-Lite")


def out_dir():
    d = Path(os.environ.get("CEPHLINK_OUT") or REPO / "outputs")
    d.mkdir(parents=True, exist_ok=True)
    return d


class _Serial:
    """Same interface as multiprocessing.Pool, in this process."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def map(self, fn, items, chunksize=None):
        return [fn(x) for x in items]


def Pool(procs):
    """A process pool. The workers read the case list from module globals set just before the pool starts, so they
    must be forked; without fork (Windows) or with procs <= 1 the work runs in this process, with the same results."""
    if procs <= 1 or "fork" not in multiprocessing.get_all_start_methods():
        return _Serial()
    return multiprocessing.get_context("fork").Pool(procs)
