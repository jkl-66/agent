"""The command line: every step is reachable, explains itself, and fails with a sentence instead of a traceback."""
import os
import subprocess
import sys

import pytest

from cephlink import config
from cephlink.cli import GROUPS

STEPS = [(g, s) for g, (_, steps) in GROUPS.items() for s in steps]


def cephlink(*args, **env):
    # a new process each time: the 2D steps switch the measures of the whole process
    return subprocess.run([sys.executable, "-m", "cephlink", *args], cwd=str(config.REPO), stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, encoding="utf-8", env=dict(os.environ, **env))


@pytest.mark.parametrize("group,step", STEPS)
def test_help(group, step):
    r = cephlink(group, step, "--help")
    assert r.stdout.strip(), r.stderr
    assert "Traceback" not in r.stderr
    assert r.returncode == 0 or "pip install" in r.stderr  # an optional package is not installed


def test_usage_lists_every_step():
    out = cephlink("--help").stdout
    assert all(f"{g} {s}" in out for g, s in STEPS)


def test_unknown_step():
    r = cephlink("cert", "nothing")
    assert r.returncode != 0 and "decision" in r.stderr


def test_missing_data_names_the_file(tmp_path):
    pytest.importorskip("sklearn")
    r = cephlink("--data", str(tmp_path), "--out-dir", str(tmp_path / "out"), "cert", "decision")
    assert r.returncode != 0 and "missing file" in r.stderr and "cephlink status" in r.stderr


def test_status_names_the_next_step(tmp_path):
    env = {"CEPHLINK_DATA": str(tmp_path), "CEPHLINK_OUT": str(tmp_path / "out")}
    assert "next: cephlink data prep" in cephlink("status", **env).stdout
    (tmp_path / "meta.json").write_text("{}")
    (tmp_path / "img02").mkdir()
    assert "next: cephlink tools train --set all --model coarse" in cephlink("status", **env).stdout


def test_operator_list():
    r = cephlink("ops", "list")
    assert r.returncode == 0, r.stderr
    assert all(o in r.stdout for o in ("zoom", "restart", "doctor", "search", "stop"))


def _square(x):
    return x * x


def test_pool_gives_the_same_answer_serial_or_parallel():
    with config.Pool(1) as a, config.Pool(3) as b:
        assert a.map(_square, range(20), chunksize=1) == b.map(_square, range(20), chunksize=1)
