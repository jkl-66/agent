import json
from pathlib import Path

import numpy as np
import pytest

from cephlink.ct import mandible
from cephlink.ct.compile import Case, compile_landmark, evaluate, extract_json
from cephlink.ct.llm import LLM, PayloadRejected, check_outgoing
from cephlink.ct.program import ensemble, independent_of, load_library, run, run_all, spec_text, validate

PROGRAMS = Path(__file__).resolve().parents[1] / "programs"
SPACING = (1.0, 1.0, 2.5)


def toy_mandible(shift=0):
    """A horseshoe body with two rami rising at the back, on an anisotropic grid."""
    m = np.zeros((120, 120, 40), bool)
    x, y = np.meshgrid(np.arange(120), np.arange(120), indexing="ij")
    r = np.hypot((x - 60 - shift) / 40.0, (y - 30) / 70.0)
    arch = (r > 0.8) & (r < 1.0) & (y >= 30)
    m[:, :, 4:12] = arch[:, :, None]
    for cx in (22 + shift, 98 + shift):
        m[cx - 4:cx + 4, 28:40, 4:34] = True     # ramus
        m[cx - 5:cx + 5, 22:30, 28:36] = True    # condylar head, behind and above
        m[cx - 3:cx + 3, 44:50, 28:33] = True    # coronoid, in front and lower
    return m


def test_json_programs_match_the_reference_code():
    lib = load_library(PROGRAMS)
    for shift in (0, 7):
        mask = toy_mandible(shift)
        ref = mandible.detect(mask, SPACING)
        got = run_all(lib, {"mandible": mask}, SPACING)
        for name in ("chin", "condyle_R", "condyle_L"):
            assert np.allclose(got[name], ref[name], atol=1e-9), name
    assert got["condyle_R"][0] > got["chin"][0] > got["condyle_L"][0]
    assert got["condyle_R"][2] > 30 > got["chin"][2]


def test_missing_structure_gives_none():
    lib = load_library(PROGRAMS)
    assert run(lib["chin"], {}, SPACING, lib) is None
    half = toy_mandible()
    half[:55] = False  # no left half
    assert run(lib["condyle_L"], {"mandible": half}, SPACING, lib) is None
    assert run(lib["condyle_R"], {"mandible": half}, SPACING, lib) is not None


@pytest.mark.parametrize("change, expect", [
    (lambda p: p["steps"][1].update(op="eval"), "unknown op"),
    (lambda p: p["steps"][1].update({"in": "low"}), "earlier step"),
    (lambda p: p["steps"][1].update(frac=5), "number in"),
    (lambda p: p["steps"][1].update(direction="up"), "must be one of"),
    (lambda p: p["steps"][1].update(code="import os"), "takes exactly"),
    (lambda p: p.update(output="front"), "yields a point"),
    (lambda p: p["steps"][0].update(name="skull"), "unknown structure"),
    (lambda p: p["steps"].append(dict(p["steps"][0])), "used twice"),
])
def test_validation_rejects_bad_programs(change, expect):
    p = json.loads((PROGRAMS / "chin.json").read_text())
    assert validate(p, structures={"mandible"}) == []
    change(p)
    errs = validate(p, structures={"mandible"})
    assert any(expect in e for e in errs), errs


def test_a_program_cannot_reach_itself():
    lib = load_library(PROGRAMS)
    a = json.loads(json.dumps(lib["chin"]))
    a["steps"].insert(0, {"id": "c", "op": "landmark", "name": "condyle_R"})  # chin -> condyle_R -> chin
    lib = {**lib, "chin": a}
    assert run(a, {"mandible": toy_mandible()}, SPACING, lib) is None


def test_new_program_is_not_offered_landmarks_that_depend_on_it():
    lib = load_library(PROGRAMS)
    assert set(independent_of(lib, "chin")) == set()
    assert set(independent_of(lib, "condyle_R")) == {"chin", "condyle_L"}


def test_ensemble_reports_spread():
    lib = load_library(PROGRAMS)
    shifted = json.loads(json.dumps(lib["chin"]))
    shifted["steps"][4]["width_mm"] = 10.0
    mask = {"mandible": toy_mandible()}
    med, spread, n = ensemble([lib["chin"], lib["chin"]], mask, SPACING)
    assert n == 2 and spread == 0
    med, spread, n = ensemble([lib["chin"], shifted], mask, SPACING)
    assert n == 2 and spread > 1


def test_only_plain_text_may_leave():
    check_outgoing(spec_text())
    with pytest.raises(PayloadRejected):
        check_outgoing(np.zeros(3))
    with pytest.raises(PayloadRejected):
        check_outgoing("data:image/png;base64,AAAA")
    with pytest.raises(PayloadRejected):
        check_outgoing("A" * 300)
    with pytest.raises(PayloadRejected):
        check_outgoing(" ".join(str(i) for i in range(1000)))


class Scripted:
    """Stands in for a model: returns the given replies in order and records what it was sent."""

    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def __call__(self, system, user):
        self.seen.append(user)
        return self.replies.pop(0)


def chin_reply(**edit):
    p = json.loads((PROGRAMS / "chin.json").read_text())
    p["steps"][4].update(edit)
    return "```json\n" + json.dumps(p) + "\n```"


def test_compile_repairs_an_invalid_reply(tmp_path):
    mask = toy_mandible()
    cases = [Case({"mandible": mask}, SPACING)]
    backend = Scripted("Sure! Here it is.", chin_reply(op="lowest"), chin_reply())
    llm = LLM(backend, "scripted", tmp_path)
    res = compile_landmark("chin", "lowest point of the symphysis", llm, {"mandible"}, cases=cases)
    assert res.accepted and len(res.attempts) == 3
    assert "not one JSON object" in backend.seen[1] and "unknown op" in backend.seen[2]
    assert np.allclose(run(res.program, {"mandible": mask}, SPACING), mandible.chin(mask, SPACING))
    # Same request again is served from the cache; the audit log lists every request that was sent.
    again = compile_landmark("chin", "lowest point of the symphysis", LLM(Scripted(), "scripted", tmp_path), {"mandible"}, cases=cases)
    assert again.accepted and llm.calls == 3
    assert len((tmp_path / "audit.jsonl").read_text().splitlines()) == 3


def test_compile_feeds_back_aggregate_error_only():
    mask = toy_mandible()
    target = mandible.chin(mask, SPACING)
    cases = [Case({"mandible": mask}, SPACING, target)]
    backend = Scripted(chin_reply(direction="superior"), chin_reply())
    res = compile_landmark("chin", "lowest point of the symphysis", backend, {"mandible"}, cases=cases, target_mm=1.0)
    assert res.accepted and res.score["mean_mm"] < 1e-6
    assert "too far superior" in backend.seen[1] and "target 1.0 mm" in backend.seen[1]
    check_outgoing(backend.seen[1])
    assert evaluate(res.program, cases)["failed"] == 0


def test_extract_json_needs_an_object():
    assert extract_json('x {"a": 1} y') == {"a": 1}
    with pytest.raises(ValueError):
        extract_json("no braces")
