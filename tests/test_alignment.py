import numpy as np
import pytest

from cephlink.core import elicit, predict
from cephlink.core import synthetic as syn
from cephlink.core.concerns import HYPOTHESES, ground, parse
from cephlink.core.geometry import to_patient_frame
from cephlink.core.measures import MEASURES, compute


def _state(result):
    return {h["key"]: h["state"] for h in result["hypotheses"]}


def test_patient_frame_undoes_any_scanner_pose():
    lm = syn.prognathic(5)
    back = to_patient_frame(syn.rigid(lm, seed=3))
    for k, v in lm.items():
        assert np.allclose(back[k], v, atol=1e-6), k


def test_normal_case_sits_on_the_norms():
    for k, v in compute(syn.normal_case()).items():
        assert abs(MEASURES[k].z(v)) < 0.1, k


def test_parse_finds_concerns_in_order():
    assert parse("我觉得下巴太长，而且有点歪") == ["chin_long"]
    assert parse("下巴歪，还有点地包天") == ["asymmetry", "underbite"]
    assert parse("I think my chin is too long") == ["chin_long"]
    assert parse("牙疼") == []


def test_same_words_ground_to_different_findings():
    """'下巴太长' means vertical excess in one case and a forward mandible in another."""
    r = ground("chin_long", syn.long_chin(12))
    assert r["status"] == "grounded"
    assert _state(r) == {"chin_vertical_excess": "yes", "mandibular_prognathism": "no"}

    r = ground("chin_long", syn.prognathic(8), sigma=0.5)
    assert r["status"] == "grounded"
    assert _state(r) == {"chin_vertical_excess": "no", "mandibular_prognathism": "yes"}


def test_grounding_is_independent_of_scanner_pose():
    r = ground("chin_long", syn.rigid(syn.prognathic(8), seed=7), sigma=0.5)
    assert r["status"] == "grounded"


def test_both_findings_ask_the_patient():
    r = ground("chin_long", syn.prognathic(8, syn.long_chin(12)))
    assert r["status"] == "ambiguous"
    assert "还是" in r["question"]


def test_complaint_without_or_within_normal_deviation():
    assert ground("chin_long", syn.normal_case())["status"] == "mismatch"
    assert ground("chin_long", syn.long_chin(6))["status"] == "mild"


def test_mismatch_reports_what_is_abnormal_instead():
    r = ground("chin_long", syn.deviated(6))
    assert r["status"] == "mismatch"
    assert [m for m, _, _ in r["other_findings"]] == ["menton_deviation"]


def test_landmark_error_asks_for_zoom_on_the_landmarks_that_matter():
    case = syn.long_chin(12)
    r = ground("chin_long", case, sigma=2.0)
    assert r["status"] == "needs_zoom"
    names = [k for k, _ in r["zoom"]]
    assert names[0] == "Stm"  # numerator and denominator of the lip-chin ratio
    assert sum(share for _, share in r["zoom"]) == pytest.approx(1.0)

    refined = {k: 0.3 if k in names[:3] else 2.0 for k in case}
    assert ground("chin_long", case, sigma=refined)["status"] == "grounded"


def test_setback_resolves_prognathism_in_the_same_measures():
    case = syn.prognathic(8)
    targets = [m for m, _ in HYPOTHESES["mandibular_prognathism"].evidence]
    best, good = predict.suggest(case, "bsso_ap", targets)
    assert -9.0 <= best <= -7.0
    assert good[0] <= best <= good[1]
    rows = {r["measure"]: r for r in predict.check(case, predict.plan_for("bsso_ap", best), targets)}
    assert all(rows[t]["verdict"] == "resolved" for t in targets)
    assert not [r for r in rows.values() if r["verdict"] == "side_effect"]


def test_wide_soft_tissue_response_is_reported_as_uncertain():
    case = syn.long_chin(12)
    rows = {r["measure"]: r for r in predict.check(case, predict.plan_for("genio_vertical", 12.0),
                                                   ["chin_height_ratio"])}
    lo, mid, hi = rows["chin_height_ratio"]["z_after"]
    assert rows["chin_height_ratio"]["verdict"] != "resolved"
    assert hi - lo > 1.0


def test_plan_moves_bone_fully_and_soft_tissue_by_ratio():
    case = syn.normal_case()
    after = predict.apply(case, predict.plan_for("genio_ap", 10.0))
    assert after["Pog"][1] - case["Pog"][1] == pytest.approx(10.0)
    assert after["Pog_s"][1] - case["Pog_s"][1] == pytest.approx(9.0)
    back = predict.apply(case, predict.plan_for("genio_ap", -10.0))
    assert back["Pog_s"][1] - case["Pog_s"][1] == pytest.approx(-5.5)
    assert np.allclose(after["Sn"], case["Sn"])


def test_coarse_to_fine_reaches_any_target_without_noise():
    for target in np.linspace(0.0, 12.0, 49):
        got = elicit.coarse_to_fine(0.0, 12.0, lambda a, b: abs(a - target) <= abs(b - target), rounds=5)
        assert abs(got - target) <= 3.0 * 0.6 ** 4 + 1e-9


def test_coarse_to_fine_beats_regenerating_random_candidates():
    err = elicit.compare(rounds=5, jnd=1.0, trials=500)
    assert err["coarse_to_fine"] < err["random_candidates"]
