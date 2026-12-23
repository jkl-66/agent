import math

import numpy as np
import pytest

from cephlink.core import synthetic as syn
from cephlink.core.bounds import bounded, calibrate_scale, conformal_radius
from cephlink.core.consult import Action, Consultation, RuleController
from cephlink.core.geometry import to_patient_frame
from cephlink.core.harness import Claim, Harness
from cephlink.core.measures import MEASURES
from cephlink.core.simulate import SimulatedSite

# ---- bounds ---------------------------------------------------------------------------------------------------


def test_conformal_radius_is_the_right_order_statistic():
    assert conformal_radius(range(1, 10), alpha=0.1) == 9      # ceil(10 * 0.9) = 9th smallest of 9
    assert conformal_radius(range(1, 20), alpha=0.1) == 18     # ceil(20 * 0.9) = 18th smallest of 19
    assert math.isinf(conformal_radius(range(1, 5), alpha=0.1))


def test_bound_of_a_distance_is_the_sum_of_radii():
    b = bounded(lambda x: np.linalg.norm(x["a"] - x["b"]), {"a": [0, 0, 0], "b": [10, 0, 0]}, {"a": 1.0, "b": 0.5})
    assert b.value == pytest.approx(10.0)
    assert b.bound == pytest.approx(1.5, abs=1e-3)
    assert [n for n, _ in b.shares] == ["a", "b"]


def test_calibrated_bound_is_scale_times_root_sum_square():
    b = bounded(lambda x: np.linalg.norm(x["a"] - x["b"]), {"a": [0, 0, 0], "b": [10, 0, 0]}, {"a": 1.0, "b": 0.5},
                scale=2.0)
    assert b.spread == pytest.approx(math.sqrt(1.25), abs=1e-3)
    assert b.bound == pytest.approx(2 * math.sqrt(1.25), abs=1e-3)
    assert b.worst == pytest.approx(1.5, abs=1e-3)
    assert dict(b.shares)["a"] == pytest.approx(0.8, abs=1e-3)  # share of the variance


def test_calibrated_scale_covers_new_cases():
    rng = np.random.default_rng(0)
    spread = rng.uniform(0.5, 2.0, 4000)
    err = np.abs(rng.normal(size=4000)) * spread * 0.4  # errors proportional to the spread
    q = calibrate_scale(err[:2000], spread[:2000], alpha=0.1)
    assert np.mean(err[2000:] <= q * spread[2000:]) == pytest.approx(0.9, abs=0.02)


def test_ellipse_radius_counts_only_the_semi_axis_along_the_gradient():
    """A landmark known to slide along a contour (long semi-axis) barely moves a distance measured across it."""
    f = lambda x: x["a"][0]  # noqa: E731  moves only with a's x coordinate
    c, s = np.cos(np.radians(30)), np.sin(np.radians(30))
    ell = [[3 * c, 3 * s, 0], [-0.5 * s, 0.5 * c, 0], [0, 0, 0]]  # 3 mm along 30 deg, 0.5 mm across, none out of plane
    b = bounded(f, {"a": [0, 0, 0]}, {"a": ell}, scale=1.0)
    assert b.spread == pytest.approx(math.hypot(3 * c, 0.5 * s), abs=1e-3)
    assert b.worst == pytest.approx(3.0, abs=1e-3)  # worst case: the longest semi-axis
    lying = bounded(f, {"a": [0, 0, 0]}, {"a": [[0, 3, 0], [0.5, 0, 0], [0, 0, 0]]}, scale=1.0)
    assert lying.spread == pytest.approx(0.5, abs=1e-3)  # sliding along y does not move x
    con = Consultation({"a": [0, 0, 0]}, {"a": np.array(ell)})
    assert con.radius("a") == pytest.approx(3.0)


def test_bound_sees_a_kink():
    assert bounded(lambda x: abs(x["p"][0]), {"p": [0, 0, 0]}, {"p": 2.0}).bound == pytest.approx(2.0, abs=1e-3)


def test_measure_bound_covers_random_moves_within_the_radii():
    lm = syn.rigid(syn.long_chin(10), seed=2)
    names = ["Sn", "Stm", "Me_s", "Po_R", "Po_L", "Or_R", "Or_L", "N"]
    sub, rad = {n: lm[n] for n in names}, {n: 1.0 for n in names}
    fn = lambda x: MEASURES["chin_height_ratio"].fn(to_patient_frame(x))  # noqa: E731
    b = bounded(fn, sub, rad)
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(3000):
        moved = {}
        for n, p in sub.items():
            d = rng.normal(size=3)
            moved[n] = p + d / np.linalg.norm(d) * rng.uniform(0, 1) ** (1 / 3)
        worst = max(worst, abs(fn(moved) - b.value))
    assert worst <= b.bound * 1.02


# ---- harness --------------------------------------------------------------------------------------------------


def _harness(x=3.0, u=0.5, t=1.0):
    """One claim 'x is above t', with value x and uncertainty bound u read from inputs."""
    h = Harness()
    h.set("x", x, "test")
    h.set("u", u, "test")
    h.set("other", 0, "test")

    def compute():
        v, b = h.inputs.get("x"), h.inputs.get("u")
        side = "above" if v - b > t else "below" if v + b < t else "unsure"
        return Claim(side, (v,), (b,), (-1,), margin=(v - b - t) if side == "above" else -1.0, needs_approval=True)

    return h, lambda: [("c", ["x", "u"], compute)]


def test_approval_is_reused_while_its_inputs_are_unchanged():
    h, specs = _harness()
    assert h.evaluate(specs())["c"].outcome == "review"
    h.approve("c", "dr")
    assert h.evaluate(specs())["c"].outcome == "reuse"
    h.set("other", 1, "test")  # not read by the claim
    assert h.evaluate(specs())["c"].outcome == "reuse"


def test_small_change_carries_the_approval_and_a_move_away_costs_nothing():
    h, specs = _harness()
    h.evaluate(specs())
    h.approve("c", "dr")  # m = 3 - 0.5 - 1 = 1.5
    h.set("x", 2.2, "test")
    o = h.evaluate(specs())["c"]
    assert o.outcome == "carry" and o.shift == pytest.approx(0.8)
    h.set("x", 9.0, "test")  # further from the threshold
    o = h.evaluate(specs())["c"]
    assert o.outcome == "carry" and o.shift == pytest.approx(0.0)


def test_large_change_is_rechecked():
    h, specs = _harness()
    h.evaluate(specs())
    h.approve("c", "dr")
    h.set("x", 1.2, "test")
    assert h.evaluate(specs())["c"].outcome == "recheck"


def test_a_sharper_but_moved_value_needs_a_new_signature():
    """B is measured from the signed version: the claim is robust again (smaller bound) but has moved by more
    than the margin the clinician signed, so it goes back to the clinician."""
    h, specs = _harness()
    h.evaluate(specs())
    h.approve("c", "dr")  # m = 1.5
    h.set("x", 1.4, "test")
    h.set("u", 0.1, "test")
    o = h.evaluate(specs())["c"]
    assert o.claim.robust and o.outcome == "review" and o.shift == pytest.approx(1.6)


def test_result_is_archived_when_its_inputs_changed_while_open():
    h, specs = _harness()
    h.evaluate(specs())
    req = h.dispatch("ask", ("c",))
    h.set("x", 2.0, "test")
    assert not h.receive(req, lambda: h.set("answer", 1, "patient"))
    assert req.status == "archived" and h.inputs.version("answer") == 0
    h.evaluate(specs())
    req = h.dispatch("ask", ("c",))
    h.set("other", 5, "test")  # not something the request was bound to
    assert h.receive(req, lambda: h.set("answer", 1, "patient"))


def test_commit_waits_for_open_actions_and_unsettled_claims():
    h, specs = _harness()
    h.evaluate(specs())
    assert h.commit()["status"] == "pending"  # needs approval
    h.approve("c", "dr")
    h.evaluate(specs())
    req = h.dispatch("ask", ("c",))
    assert h.commit()["status"] == "pending"  # an action is still open
    h.receive(req, lambda: None)
    assert h.commit()["status"] == "committed"
    h.set("x", 2.5, "test")
    assert h.commit()["status"] == "pending"  # not evaluated since the change
    h.evaluate(specs())
    assert h.commit()["status"] == "committed"


# ---- consultation chain ---------------------------------------------------------------------------------------


def _run(truth, complaint, radius=2.0, noise=0.8, seed=0, **site):
    rng = np.random.default_rng(seed)
    detected = {k: v + rng.normal(0, noise, 3) for k, v in truth.items()}
    c = Consultation(detected, radius)
    c.say(complaint)
    s = SimulatedSite(truth, seed=seed, **site)
    return c, s, c.run(s)


def test_chain_goes_from_complaint_to_a_signed_plan():
    truth = syn.rigid(syn.long_chin(12), seed=1)
    c, _, res = _run(truth, "我觉得下巴太长了", target={"genio_vertical": 6.0})
    assert res["status"] == "committed"
    assert c.h.claims["concern:chin_long"].decision == "grounded:chin_vertical_excess"
    counts, _ = c.cost()
    assert counts["refine_landmark"] >= 1  # the landmark error mattered for this conclusion
    assert abs(c.h.inputs.get("target:genio_vertical") - 6.0) <= 1.5
    assert c.h.inputs.get("plan")["genio_vertical"] == pytest.approx(c.h.inputs.get("target:genio_vertical"), abs=0.05)
    text = c.report()
    assert "颏部" in text and "方案" in text


def test_precise_landmarks_need_no_refinement():
    truth = syn.rigid(syn.long_chin(12), seed=1)
    c, _, res = _run(truth, "下巴太长", radius=0.3, noise=0.0, target={"genio_vertical": 10.0})
    assert res["status"] == "committed"
    assert "refine_landmark" not in c.cost()[0]


def test_two_fitting_explanations_are_settled_by_asking_the_patient():
    truth = syn.prognathic(8, syn.long_chin(12))
    c, _, res = _run(truth, "下巴太长", radius=0.3, noise=0.0,
                     intent={"chin_long": "mandibular_prognathism"}, target={"bsso_ap": -6.0})
    assert res["status"] == "committed"
    assert c.cost()[0]["ask_patient"] == 1
    concern = c.h.claims["concern:chin_long"]
    assert concern.decision == "grounded:mandibular_prognathism" and concern.detail["by"] == "patient"
    assert "bsso_ap" in c.h.inputs.get("plan")


def test_intent_first_settles_a_concern_when_the_patient_means_the_sure_explanation():
    truth = syn.prognathic(9.0, syn.long_chin(12))  # prognathism surely holds, vertical excess is unsure at 1 mm

    def concern(cfg, answer=None):
        c = Consultation(truth, 1.0, cfg=cfg)
        c.say("下巴太长")
        if answer:
            c.h.set("answer:chin_long", answer, "patient")
        c.evaluate()
        assert c.h.claims["hyp:mandibular_prognathism"].decision == "yes"
        assert c.h.claims["hyp:chin_vertical_excess"].decision == "unsure"
        return c.h.claims["concern:chin_long"]

    assert concern({}).decision == "uncertain"  # default: unchanged
    assert concern({"intent_first": True}).decision == "ambiguous"  # ask first
    got = concern({"intent_first": True}, "mandibular_prognathism")
    assert got.decision == "grounded:mandibular_prognathism" and got.detail["by"] == "patient"
    assert concern({"intent_first": True}, "chin_vertical_excess").decision == "uncertain"


def test_complaint_the_measures_do_not_support_goes_to_the_clinician():
    c, _, res = _run(syn.deviated(6), "下巴太长", radius=0.3, noise=0.0)
    assert res["status"] == "committed"
    assert c.h.claims["concern:chin_long"].decision == "mismatch"
    assert "plan" not in c.h.inputs.names()
    assert "另见异常" in c.report()


def _signed(seed=1):
    truth = syn.rigid(syn.long_chin(12), seed=seed)
    c, s, res = _run(truth, "下巴太长", radius=0.3, noise=0.0, target={"genio_vertical": 10.0})
    assert res["status"] == "committed"
    return truth, c, s


def test_edit_to_a_landmark_no_claim_reads_changes_nothing():
    truth, c, _ = _signed()
    reviews = c.cost()[0]["clinician_review"]
    c.correct_landmark("Prn", truth["Prn"] + 3.0, 0.5)  # nasal tip: not in any measure here
    out = c.evaluate()
    assert all(o.outcome in ("reuse", "ok") for o in out.values())
    assert c.h.commit()["status"] == "committed"
    assert c.cost()[0]["clinician_review"] == reviews


def test_small_norm_change_carries_large_one_goes_back_to_the_clinician():
    _, c, s = _signed()
    mean, sd = c.norm("chin_height_ratio")
    c.set_norm("chin_height_ratio", mean + 0.02, sd)
    assert c.evaluate()["concern:chin_long"].outcome == "carry"
    c.set_norm("chin_height_ratio", mean + 0.4, sd)
    assert c.evaluate()["concern:chin_long"].outcome in ("review", "recheck")


def test_patient_changing_the_target_reopens_only_the_plan():
    _, c, s = _signed()
    c.set_target("genio_vertical", c.h.inputs.get("target:genio_vertical") - 4.0)
    out = c.evaluate()
    assert out["plan:target:genio_vertical"].outcome == "recheck"
    assert out["concern:chin_long"].outcome == "reuse"
    assert c.h.commit()["status"] == "pending"
    res = c.run(s)
    assert res["status"] == "committed"
    assert c.h.inputs.get("plan")["genio_vertical"] == pytest.approx(c.h.inputs.get("target:genio_vertical"))


def test_vague_complaint_is_narrowed_by_a_closed_question():
    truth = syn.long_chin(12)
    c, _, res = _run(truth, "我对自己的侧脸不太满意", radius=0.3, noise=0.0,
                     intent={"_intake": "chin_long"}, target={"genio_vertical": 10.0})
    assert res["status"] == "committed"
    assert c.h.inputs.get("picked") == ["chin_long"]
    assert c.h.claims["concern:chin_long"].decision == "grounded:chin_vertical_excess"
    assert "追问后病人选的关注点" in c.report()


def test_independent_source_that_disagrees_widens_the_radius():
    truth = syn.long_chin(12)
    c = Consultation(truth, 2.0)
    c.say("下巴太长")
    c.evaluate()
    act = Action("independent_estimate", ("concern:chin_long",), {"name": "Stm"})
    c.deliver(c.open(act), (truth["Stm"] + np.array([0, 0, 0.5]), 1.0))  # agrees, and is sharper
    assert c.radius("Stm") == 1.0
    c.evaluate()
    c.deliver(c.open(act), (truth["Stm"] + np.array([0, 0, 6.0]), 1.0))  # 5.5 mm off: someone is wrong
    assert c.radius("Stm") == pytest.approx(5.5 + 1.0)


def test_second_detector_widens_only_where_it_disagrees():
    truth = syn.long_chin(12)
    detected = dict(truth)
    detected["Stm"] = truth["Stm"] + np.array([0, 0, 9.0])  # a gross error the radius does not cover
    c = Consultation(detected, 3.0, cfg={"bound_scale": 0.8})
    c.say("下巴太长")
    first = RuleController(screen=True).choose(c, c.evaluate())
    assert [a.name for a in first] == ["screen_landmarks"] and "Stm" in first[0].args["names"]
    second = {n: (truth[n] + np.array([0.5, 0, 0]), 3.0) for n in first[0].args["names"]}
    c.deliver(c.open(first[0]), second)
    assert c.radius("Stm") > 9.0           # 8.5+ mm apart: one of them is wrong, cover both
    assert c.radius("Sn") == 3.0           # agrees within both radii and is not sharper: unchanged
    out = c.evaluate()
    assert RuleController(screen=True).choose(c, out)[0].name != "screen_landmarks"  # once per case
    assert out["concern:chin_long"].claim.detail["shares"][0][0] == "Stm"  # the widened point is refined first


def test_answer_given_on_a_stale_state_is_archived():
    truth = syn.prognathic(8, syn.long_chin(12))
    c = Consultation(truth, 0.3)
    c.say("下巴太长")
    out = c.evaluate()
    assert out["concern:chin_long"].claim.decision == "ambiguous"
    ask = Action("ask_patient", ("concern:chin_long",), {"concern": "chin_long", "question": "?", "options": []})
    req = c.open(ask)
    c.correct_landmark("Stm", truth["Stm"] + np.array([0, 0, 1.0]), 0.3)  # clinician edits while the patient answers
    assert not c.deliver(req, "chin_vertical_excess")
    assert c.h.inputs.version("answer:chin_long") == 0
    c.evaluate()
    c.h.commit()
    assert any(r.status == "archived" for r in c.h.requests)
