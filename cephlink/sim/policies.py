"""Compare check policies on simulated cases: how often the committed conclusion matches the one the true landmarks
give, how often a wrong one is committed without warning, and what each policy costs.

Usage: cephlink sim policies [--n 300] [--seed 0] [--errors gauss | real:<json>] [--det-sd 1.3]
           [--outlier 0.05] [--rho 0] [--cal-errors same | gauss] [--n-cal 200] [--alpha 0.1]
           [--tools refine | none] [--refine-sd 0.3] [--refine-errors real:outputs/pddca_zoom.json]
           [--policies pipeline,refine_all,chain] [--plan]

Cases: anatomical variation (1 mm sd per landmark and axis) around the synthetic normal face; one complaint; the trait
behind it drawn across its threshold, sometimes with a second trait so that two explanations fit; a random scanner
frame.

Detection error, added in the patient frame (x right, y anterior, z up) before the case is put in its scanner frame:
  gauss       Gaussian, det-sd per axis, plus a share (outlier) of gross errors of 6-12 mm
  real:<json> error vectors of the landmark programs on PDDCA's held-out cases (an output of cephlink/ct/evaluate.py),
              drawn with replacement, one per landmark. They were measured on the chin and the condyles only and are
              applied here to every landmark. rho > 0 makes the errors of one case share a common part.
Radius = the conformal radius of that error model from n-cal errors; q from n-cal calibration cases.
--cal-errors gauss calibrates radius and q on the Gaussian model while the cases follow --errors (a wrong error model).

Policies (diagnosis only, so the costs compare the checking):
  pipeline     detected landmarks as they are; the patient is asked when two explanations fit; clinician signs once
  refine_all   every landmark the concern reads is refined first, then as pipeline
  chain_worst  conformal radii, worst-case bounds, and the rule controller: refine by share, then the clinician
  chain        the same with calibrated bounds: q * spread
  chain_screen chain, after one pass of a second automatic detector over the landmarks the concern reads
  refine_all_bound  every landmark the concern reads is refined first; then calibrated bounds on the refined radii
               (q calibrated on refined landmarks) and an undecided conclusion goes to the clinician. The strongest
               policy that does not choose its actions case by case.
--tools none: there is no refinement tool and no second source; an undecided conclusion goes straight to the clinician.
Reference: the same rules on the true landmarks (radius 0; the patient's intent settles ambiguity).
"mild" and "mismatch" are scored together as "not supported": both mean no surgical indication from this concern.

Then, on the chain's signed cases, one edit at a time (a landmark the conclusion reads, one it does not, a norm), and
whether the signature has to be renewed: always (no harness), when any input read changed (dependencies only), or
when the harness says so (reuse / carry / review).

--plan: on cases whose true conclusion supports surgery, the whole chain (diagnosis, the patient's target, the draft
plan and its predicted outcome) is run on the detected landmarks and on the true ones, with the same hidden target.

The simulated tools see the truth and refinement never fails. The numbers compare policies under these assumptions;
they say nothing about accuracy on real scans.
"""
import copy
import json
import time
from pathlib import Path

import numpy as np

from cephlink import config
from cephlink.core import synthetic as syn
from cephlink.core.bounds import calibrate_scale, conformal_radius
from cephlink.core.concerns import CONCERNS, HYPOTHESES
from cephlink.core.consult import Consultation, RuleController
from cephlink.core.geometry import FRAME_LANDMARKS
from cephlink.core.measures import MEASURES
from cephlink.core.simulate import SimulatedSite

TEXT = {"chin_long": "下巴太长", "chin_short": "下巴太短", "underbite": "地包天", "asymmetry": "下巴歪"}
Q90 = 2.5003  # 90% quantile of the length of a 3D standard normal vector: radius that covers a tool with sd s is Q90*s
POLICIES = ("pipeline", "refine_all", "chain_worst", "chain", "chain_screen", "refine_all_bound")
BINS = ((0, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, np.inf))
DEV = 8  # PDDCA cases the programs were written on; their errors are left out of the pool


class PoolSite(SimulatedSite):
    """The simulated site whose refinement draws its error from a pool of real zoom errors (--refine-errors).
    --joint: the detection error and the zoom error of a landmark are one real (program, zoom) pair, so the zoom
    point of this case is fixed beforehand (zoom_pts, scanner frame) and refinement returns, by joint mode:
      zoom   the zoom point, fixed radius
      mid    the midpoint of the current point and the zoom point, fixed radius
      mid_d  the midpoint, radius k * sqrt(c0^2 + |current - zoom|^2): wide where the two tools disagree"""
    pool = None
    zoom_pts = None
    mode, k, c0 = "", 0.0, 1.5

    def refine_landmark(self, name, xyz, radius):
        if self.pool is None:
            return super().refine_landmark(name, xyz, radius)
        if self.zoom_pts is None:
            return self.truth[name] + self.pool[self.rng.integers(len(self.pool))], self.refine[1]
        done = self.__dict__.setdefault("_done", {})
        if name in done:  # the tool gives the same answer when asked again
            return done[name]
        z = self.zoom_pts[name]
        mid = (np.asarray(xyz, float) + z) / 2
        if self.mode == "zoom":
            out = z, self.refine[1]
        elif self.mode == "mid":
            out = mid, self.refine[1]
        else:
            out = mid, self.k * float(np.sqrt(self.c0 ** 2 + np.sum((np.asarray(xyz, float) - z) ** 2)))
        done[name] = out
        return out


Site = SimulatedSite


def zoom_pool(path, start="ts"):
    """Error vectors of the real 3D zoom (cephlink/ct/zoom.py test), started from the landmark programs; all 33
    cases, each zoomed by a fold that did not see it."""
    R = json.loads(Path(path).read_text())
    return np.array([x["err_xyz"] for row in R["starts"][start] for x in row.values() if x is not None])


def joint_pairs(path, start="ts"):
    """Real (program error, zoom error) pairs on PDDCA, all 33 cases."""
    R = json.loads(Path(path).read_text())
    rows = [x for row in R["starts"][start] for x in row.values() if x is not None]
    return np.array([x["start"] for x in rows]), np.array([x["err_xyz"] for x in rows])


class JointErrors:
    """Detection errors drawn as indices into the real pairs; remembers which pair each landmark got."""

    def __init__(self, det, zoom):
        self.det, self.zoom, self.last = det, zoom, {}
        self.pool, self.mean = det, det.mean(0)

    def describe(self):
        return (f"{len(self.det)} real PDDCA (program, zoom) pairs: program mean "
                f"{np.linalg.norm(self.det, axis=1).mean():.2f} mm, zoom {np.linalg.norm(self.zoom, axis=1).mean():.2f}")

    def sample(self, names, rng):
        self.last = {n: int(rng.integers(len(self.det))) for n in names}
        return {n: self.det[i].copy() for n, i in self.last.items()}, []


def frame_rotation(seed):
    """The rotation syn.rigid applies for this frame seed."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


class DiagnosisOnly(RuleController):
    """The rule controller without the plan stage."""

    def choose(self, c, outcomes):
        return [a for a in super().choose(c, outcomes) if a.name not in ("elicit_target", "propose_plan")]


class Errors:
    """Detection error of one landmark, in the patient frame."""

    def __init__(self, sd=1.3, p_out=0.0, pool=None, rho=0.0, gross=(6.0, 12.0)):
        self.sd, self.p_out, self.rho, self.gross = sd, p_out, rho, gross
        self.pool = None if pool is None else np.asarray(pool, float)
        self.mean = np.zeros(3) if pool is None else self.pool.mean(0)

    @classmethod
    def from_pddca(cls, path, rho=0.0):
        rows = sorted(json.loads(Path(path).read_text()), key=lambda r: r["case"])[DEV:]
        pool = [r[k] for r in rows for k in r if k.endswith("_xyz") and r[k] is not None]
        return cls(pool=pool, rho=rho)

    def describe(self):
        if self.pool is None:
            return f"Gaussian, sd {self.sd} mm/axis, {100 * self.p_out:.0f}% gross errors"
        return (f"{len(self.pool)} PDDCA error vectors, bias {self.mean.round(2)}, sd {self.pool.std(0).round(2)} "
                f"(x right, y anterior, z up), max {np.linalg.norm(self.pool, axis=1).max():.1f} mm, rho {self.rho}")

    def _one(self, rng):
        if self.pool is not None:
            return self.pool[rng.integers(len(self.pool))].copy(), False
        if rng.random() < self.p_out:
            d = rng.normal(size=3)
            return d / np.linalg.norm(d) * rng.uniform(*self.gross), True
        return rng.normal(0.0, self.sd, 3), False

    def sample(self, names, rng):
        """{landmark: error vector} for one case, and the landmarks that got a gross error."""
        shared = self._one(rng)[0] if self.rho else None
        out, bad = {}, []
        for n in names:
            e, gross = self._one(rng)
            if shared is not None:
                e = self.mean + np.sqrt(self.rho) * (shared - self.mean) + np.sqrt(1 - self.rho) * (e - self.mean)
            out[n] = e
            if gross:
                bad.append(n)
        return out, bad


def make_case(rng):
    """Landmarks in the patient frame, the complaint, what the patient means, and the seed of the scanner frame."""
    lm = {k: v + rng.normal(0.0, 1.0, 3) for k, v in syn.normal_case().items()}
    ck = str(rng.choice(list(TEXT)))
    if ck == "chin_long":
        lm = syn.long_chin(rng.uniform(0, 16), lm)
        if rng.random() < 0.4:
            lm = syn.prognathic(rng.uniform(0, 10), lm)
    elif ck == "chin_short":
        lm = syn.long_chin(-rng.uniform(0, 10), lm)
        if rng.random() < 0.4:
            lm = syn.prognathic(-rng.uniform(0, 10), lm)
    elif ck == "underbite":
        lm = syn.prognathic(rng.uniform(-2, 10), lm)
    else:
        lm = syn.deviated(rng.choice([-1, 1]) * rng.uniform(0, 7), lm)
    intent = {ck: str(rng.choice(CONCERNS[ck].hypotheses))}
    return lm, ck, intent, int(rng.integers(1 << 30))


def detect(lm, errors, rng, frame):
    """True and detected landmarks in the scanner frame, and the landmarks with a gross error."""
    e, bad = errors.sample(list(lm), rng)
    return syn.rigid(lm, frame), syn.rigid({k: v + e[k] for k, v in lm.items()}, frame), bad


def calibrate(rng, errors, n, alpha):
    errs = [np.linalg.norm(errors.sample(["x"], rng)[0]["x"]) for _ in range(n)]
    return conformal_radius(errs, alpha), float(np.mean(errs))


def reads(ck, have):
    names = {n for hk in CONCERNS[ck].hypotheses for m, _ in HYPOTHESES[hk].evidence for n in MEASURES[m].needs}
    return sorted((names | set(FRAME_LANDMARKS)) & set(have))


def label(c, ck):
    d = c.h.claims[f"concern:{ck}"].decision
    if d.startswith("grounded:"):
        return d.split(":", 1)[1]
    return "not_supported" if d in ("mild", "mismatch") else "undecided"


def consult(lm, radius, ck, site, ctrl, q=0.0, intent_first=False):
    c = Consultation(lm, radius, cfg={"bound_scale": q, "intent_first": intent_first})
    c.say(TEXT[ck])
    res = c.run(site, ctrl)
    return c, res


def hyp_scores(lm, radius, ck, q=0.0):
    """{hypothesis: (score, worst-case bound, spread)} before any check."""
    c = Consultation(lm, radius, cfg={"bound_scale": q})
    c.say(TEXT[ck])
    c.evaluate()
    return {hk: (c.h.claims[f"hyp:{hk}"].value[0], c.h.claims[f"hyp:{hk}"].detail["worst"],
                 c.h.claims[f"hyp:{hk}"].detail["spread"]) for hk in CONCERNS[ck].hypotheses}


def calibrate_q(rng, n, radius, errors, alpha):
    """Normalized conformal scale for hypothesis scores, from n cases not used in the comparison."""
    errs, spreads = [], []
    for _ in range(n):
        lm, ck, _, frame = make_case(rng)
        truth, det, _ = detect(lm, errors, rng, frame)
        true = hyp_scores(truth, 0.0, ck)
        for hk, (v, _, s) in hyp_scores(det, radius, ck).items():
            errs.append(abs(v - true[hk][0]))
            spreads.append(s)
    return calibrate_scale(errs, spreads, alpha)


def edit_trials(c, ck, rng):
    """One edit per kind on copies of a signed case: what the harness asks for."""
    key = f"concern:{ck}"
    used = reads(ck, c.landmarks())
    out = {}
    for kind in ("lm_read", "lm_other", "norm"):
        d = copy.deepcopy(c)
        if kind == "norm":
            m = str(rng.choice([m for hk in CONCERNS[ck].hypotheses for m, _ in HYPOTHESES[hk].evidence]))
            mean, sd = d.norm(m)
            d.set_norm(m, mean + rng.uniform(-0.3, 0.3) * sd, sd)
        else:
            pool = used if kind == "lm_read" else [n for n in d.landmarks() if n not in used]
            n = str(rng.choice(pool))
            v = rng.normal(size=3)
            d.correct_landmark(n, d.landmarks()[n] + v / np.linalg.norm(v) * rng.uniform(0.2, 1.5), d.radius(n))
        o = d.evaluate()[key]
        out[kind] = {"outcome": o.outcome, "deps_changed": o.claim.deps != d.h.approvals[key].deps,
                     "shift": o.shift}
    return out


def plan_claims(c):
    return {k: cl.decision for k, cl in c.h.claims.items() if k.startswith("plan:") and not k.startswith(
        ("plan:basis:", "plan:target:"))}


def plan_stage(truth, det, radius, q, ck, intent, ct, tools, ctrl_kw, rng):
    """The whole chain on the detected landmarks against the same chain on the true ones, same hidden target."""
    hk = label(ct, ck)
    if hk in ("not_supported", "undecided"):
        return None
    dof, best, (lo, hi) = ct.target_range(hk)
    far = hi if best >= 0 else lo
    if abs(far) < 0.5:
        return None
    want = float(rng.uniform(0.4, 1.0) * far)
    s1, s2 = (int(s) for s in rng.integers(1 << 30, size=2))
    ref, ref_res = consult(truth, 0.0, ck, Site(truth, intent, {dof: want}, seed=s1, **tools),
                           RuleController())
    c, res = consult(det, radius, ck, Site(truth, intent, {dof: want}, seed=s2, **tools),
                     RuleController(**ctrl_kw), q=q)
    counts, cost = c.cost()
    plan, ref_plan = c.h.inputs.get("plan") or {}, ref.h.inputs.get("plan") or {}
    out = {"hyp": hk, "dof": dof, "want": want, "status": res["status"], "ref_status": ref_res["status"],
           "label": label(c, ck), "counts": counts, "cost": cost,
           "plan": plan.get(dof), "ref_plan": ref_plan.get(dof),
           "claims": plan_claims(c), "ref_claims": plan_claims(ref),
           "overrides": sorted(k for k, a in c.h.approvals.items() if a.override and k.startswith("plan:"))}
    return out


def run(a):
    rng = np.random.default_rng(a.seed)
    if a.errors.startswith("real:"):
        errors = Errors.from_pddca(a.errors[5:], a.rho)
    else:
        errors = Errors(a.det_sd, a.outlier)
    cal_errors = errors if a.cal_errors == "same" else Errors(a.det_sd, a.outlier)
    radius, _ = calibrate(rng, cal_errors, a.n_cal, a.alpha)
    _, mean_err = calibrate(rng, errors, 2000, a.alpha)
    global Site
    r_refine = Q90 * a.refine_sd
    refine_errors = Errors(a.refine_sd)
    if a.joint:
        det_p, zoom_p = joint_pairs(a.refine_errors[5:], a.joint_start)
        if a.joint == "fuse":  # per axis w * program + (1 - w) * zoom, w minimizing the mean squared error
            ms, mz, msz = (det_p ** 2).mean(0), (zoom_p ** 2).mean(0), (det_p * zoom_p).mean(0)
            w = np.clip((mz - msz) / (ms + mz - 2 * msz), 0, 1)
            print(f"fuse: weight on the program per axis {w.round(2)}")
            zoom_p = w * det_p + (1 - w) * zoom_p
            a.joint = "zoom"  # the fused point plays the zoom's part
        errors = cal_errors = JointErrors(det_p, zoom_p)
        radius, _ = calibrate(rng, cal_errors, a.n_cal, a.alpha)
        _, mean_err = calibrate(rng, errors, 2000, a.alpha)
        PoolSite.mode = a.joint
        mid = (det_p + zoom_p) / 2
        if a.joint == "zoom":
            PoolSite.pool = zoom_p
        else:
            PoolSite.pool = mid
        if a.joint == "mid_d":
            sig = np.sqrt(PoolSite.c0 ** 2 + np.sum((det_p - zoom_p) ** 2, axis=1))
            PoolSite.k = conformal_radius(np.linalg.norm(mid, axis=1) / sig, a.alpha)
            r_refine = float(np.mean(PoolSite.k * sig))
        else:
            r_refine = conformal_radius(np.linalg.norm(PoolSite.pool, axis=1), a.alpha)
        refine_errors = Errors(pool=PoolSite.pool)
        Site = PoolSite
        print(f"joint {a.joint}: {errors.describe()}; refined point mean error "
              f"{np.linalg.norm(PoolSite.pool, axis=1).mean():.2f} mm, radius {r_refine:.2f} mm (mean)"
              + (f", k {PoolSite.k:.2f}" if a.joint == "mid_d" else ""))
    elif a.refine_errors:
        PoolSite.pool = zoom_pool(a.refine_errors[5:])
        refine_errors = Errors(pool=PoolSite.pool)
        r_refine = conformal_radius(np.linalg.norm(PoolSite.pool, axis=1), a.alpha)
        Site = PoolSite
        print(f"refinement: {len(PoolSite.pool)} real 3D zoom errors, mean {np.linalg.norm(PoolSite.pool, axis=1).mean():.2f}"
              f" mm, sd {PoolSite.pool.std(0).round(2)} (x y z), radius {r_refine:.2f} mm")
    tools = dict(refine=(a.refine_sd, r_refine), manual=(0.3, Q90 * 0.3), independent=(a.det_sd, Q90 * a.det_sd))
    screen_sd = a.screen_sd or a.det_sd
    r_screen, _ = calibrate(rng, Errors(screen_sd, a.outlier), 200, a.alpha)
    tools["screen"] = (screen_sd, r_screen, a.outlier)
    q = calibrate_q(np.random.default_rng(a.seed + 1000), a.n_cal, radius, cal_errors, a.alpha)
    limits = {} if a.tools == "refine" else {"max_refine": 0, "max_independent": 0}
    policies = [p for p in a.policies.split(",") if not (p.startswith("refine_all") and a.tools == "none")]
    q_ref = 0.0
    if "refine_all_bound" in policies or a.chain_q == "max":
        q_ref = calibrate_q(np.random.default_rng(a.seed + 2000), a.n_cal, r_refine, refine_errors, a.alpha)
        print(f"refine_all_bound: q {q_ref:.2f} on refined landmarks")
    if a.chain_q == "max":  # the chain's states mix coarse and refined landmarks: take the larger of the two scales
        print(f"chain q: max of {q:.2f} (coarse) and {q_ref:.2f} (refined)")
        q = max(q, q_ref)
    print(f"detection: {errors.describe()}; mean 3D error {mean_err:.2f} mm")
    print(f"calibration: {'same model' if cal_errors is errors else cal_errors.describe()}, {a.n_cal} errors and "
          f"{a.n_cal} cases, alpha {a.alpha}: radius {radius:.2f} mm, q {q:.2f}")
    print(f"tools: {a.tools}; refine sd {a.refine_sd} (radius {r_refine:.2f}); second detector sd {screen_sd} "
          f"(radius {r_screen:.2f})")
    t = 1.5  # cfg:support, the hypothesis threshold
    rows = []
    t0 = time.time()
    for i in range(a.n):
        lm0, ck, intent, frame = make_case(rng)
        truth, det, bad = detect(lm0, errors, rng, frame)
        if a.joint:
            rot = frame_rotation(frame)
            PoolSite.zoom_pts = {n: truth[n] + rot @ errors.zoom[i] for n, i in errors.last.items()}
        seeds = rng.integers(1 << 30, size=len(POLICIES) + 1)
        ct, _ = consult(truth, 0.0, ck, Site(truth, intent, seed=int(seeds[0]), **tools), DiagnosisOnly())
        true_scores = {hk: ct.h.claims[f"hyp:{hk}"].value[0] for hk in CONCERNS[ck].hypotheses}
        row = {"concern": ck, "truth": label(ct, ck), "outliers": bad,
               "outlier_read": sorted(set(bad) & set(reads(ck, truth))),
               "distance": float(min(abs(s - t) for s in true_scores.values())), "policies": {}}

        # both bounds before any check, against the true score
        row["bound"] = [{"hyp": hk, "err": abs(v - true_scores[hk]), "worst": w, "cal": q * s}
                        for hk, (v, w, s) in hyp_scores(det, radius, ck).items()]
        row["lm_err"] = [float(np.linalg.norm(det[n] - truth[n])) for n in reads(ck, truth)]

        for p, seed in zip(POLICIES, seeds[1:]):
            if p not in policies:
                continue
            site = Site(truth, intent, seed=int(seed), **tools)
            lm, extra, rr = dict(det), 0, {}
            if p.startswith("refine_all"):
                for n in reads(ck, det):
                    lm[n], rr[n] = site.refine_landmark(n, lm[n], radius)
                    extra += 1
            if p == "refine_all_bound":
                ctrl = DiagnosisOnly(max_refine=0, max_independent=0)
                c, res = consult(lm, {n: rr.get(n, radius) for n in lm}, ck, site, ctrl, q=q_ref)
            else:
                ctrl = DiagnosisOnly(floor=r_refine + 0.05, screen=p == "chain_screen", **limits)
                c, res = consult(lm, radius if p.startswith("chain") else 0.0, ck, site, ctrl,
                                 q=q if p in ("chain", "chain_screen") else 0.0)
            counts, cost = c.cost()
            if extra:
                counts["refine_landmark"] = counts.get("refine_landmark", 0) + extra
                cost += extra
            ap = c.h.approvals.get(f"concern:{ck}")
            row["policies"][p] = {"label": label(c, ck), "status": res["status"], "counts": counts, "cost": cost,
                                  "override": bool(ap and ap.override),
                                  "manual": sorted(n for n in c.landmarks()
                                                   if c.h.inputs.entry(f"lm:{n}").author == "clinician"),
                                  "widened": sorted(n for n in reads(ck, det) if any(
                                      e.author == "tool:screen" and "不一致" in e.note
                                      for e in c.h.inputs.history(f"r:{n}")))}
            if p == "chain" and res["status"] == "committed" and ap and not ap.override:
                row["edits"] = edit_trials(c, ck, rng)
        if a.plan:
            row["plan"] = plan_stage(truth, det, radius, q, ck, intent, ct, tools,
                                     dict(floor=r_refine + 0.05, **limits), rng)
        rows.append(row)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{a.n} cases, {time.time() - t0:.0f} s", flush=True)
    return rows, {"radius": radius, "mean_err": mean_err, "r_refine": r_refine, "q": q, "policies": policies}


def verdict(row, p):
    q = row["policies"][p]
    if q["status"] != "committed":
        return "pending"
    if q["label"] == "undecided":
        return "disclosed"
    return "correct" if q["label"] == row["truth"] else "wrong"


def wilson(k, n, z=1.96):
    """95% interval of a proportion, in percent."""
    if not n:
        return 0.0, 0.0
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * max(0.0, mid - half), 100 * min(1.0, mid + half)


def summarize(rows, info):
    n = len(rows)
    policies = info["policies"]
    print(f"\n{n} cases; truth: " + ", ".join(f"{k} {v}" for k, v in sorted(
        {lab: sum(r['truth'] == lab for r in rows) for lab in {r['truth'] for r in rows}}.items())))
    e = np.array([x for r in rows for x in r["lm_err"]])
    print(f"landmarks the concerns read: error within the radius {100 * np.mean(e <= info['radius']):.1f}%")
    print("\npolicy       correct  wrong(silent) [95% CI]   disclosed  pending   refines  questions  reviews  "
          "by hand  cost")
    for p in policies:
        v = [verdict(r, p) for r in rows]
        cnt = lambda a: np.mean([r["policies"][p]["counts"].get(a, 0) for r in rows])  # noqa: E731
        lo, hi = wilson(v.count("wrong"), n)
        print(f"{p:11s} {100 * v.count('correct') / n:6.1f}%  {100 * v.count('wrong') / n:6.1f}% [{lo:4.1f}, {hi:4.1f}]   "
              f"{100 * v.count('disclosed') / n:7.1f}%  {100 * v.count('pending') / n:6.1f}%   "
              f"{cnt('refine_landmark'):6.2f}   {cnt('ask_patient'):6.2f}    {cnt('clinician_review'):5.2f}   "
              f"{np.mean([len(r['policies'][p]['manual']) for r in rows]):5.2f}  "
              f"{np.mean([r['policies'][p]['cost'] for r in rows]):5.2f}")

    print("\nwrong (silent) by how far the true score is from the threshold (score units = mean SD)")
    print("distance      cases   " + "  ".join(f"{p:>10s}" for p in policies) + "   chain disclosed")
    for lo, hi in BINS:
        sel = [r for r in rows if lo <= r["distance"] < hi]
        if not sel:
            continue
        cells = "  ".join(f"{100 * np.mean([verdict(r, p) == 'wrong' for r in sel]):9.1f}%" for p in policies)
        print(f"[{lo:.2f}, {hi:.2f})  {len(sel):5d}   {cells}   {100 * np.mean([verdict(r, 'chain') == 'disclosed' for r in sel]):9.1f}%")

    b = [x for r in rows for x in r["bound"]]
    err = np.array([x["err"] for x in b])
    print(f"\nscore error before any check, {len(b)} hypotheses: mean |error| {err.mean():.2f}, "
          f"90th pct {np.quantile(err, 0.9):.2f}")
    for kind in ("worst", "cal"):
        U = np.array([x[kind] for x in b])
        per = ", ".join(f"{hk} {100 * np.mean([x['err'] <= x[kind] for x in b if x['hyp'] == hk]):.0f}%"
                        for hk in dict.fromkeys(x["hyp"] for x in b))
        print(f"  {kind:5s} bound: mean U {U.mean():.2f}, covers {100 * np.mean(err <= U):.1f}%  ({per})")
    if "chain_screen" in policies:
        print(f"\ncases with a gross error on a landmark the concern reads: {sum(bool(r['outlier_read']) for r in rows)}")
        for p in ("chain", "chain_screen"):
            wrong = [r for r in rows if verdict(r, p) == "wrong"]
            print(f"  {p}: {len(wrong)} silent errors, {sum(bool(r['outlier_read']) for r in wrong)} of them with such an error")
        bad = sum(len(r["outlier_read"]) for r in rows)
        caught = sum(len(set(r["policies"]["chain_screen"]["widened"]) & set(r["outlier_read"])) for r in rows)
        false = sum(len(set(r["policies"]["chain_screen"]["widened"]) - set(r["outlier_read"])) for r in rows)
        print(f"  second detector: widened {caught} of {bad} gross errors on read landmarks, plus {false} landmarks "
              f"without one")

    ed = [r["edits"] for r in rows if "edits" in r]
    if ed:
        print(f"\nedits after the chain's signature ({len(ed)} signed cases, one edit of each kind)")
        print("edit                      renew: always   dependencies only   harness   (reuse / carry / review)")
        for kind, zh in (("lm_read", "landmark it reads, 0.2-1.5 mm"), ("lm_other", "landmark it does not read"),
                         ("norm", "norm mean +-0.3 SD")):
            es = [e[kind] for e in ed]
            oc = [e["outcome"] for e in es]
            renew = np.mean([o in ("review", "recheck") for o in oc])
            print(f"{zh:30s}  100.0%   {100 * np.mean([e['deps_changed'] for e in es]):10.1f}%      "
                  f"{100 * renew:6.1f}%   ({oc.count('reuse')} / {oc.count('carry')} / "
                  f"{sum(o in ('review', 'recheck') for o in oc)})")

    pl = [r["plan"] for r in rows if r.get("plan")]
    if pl:
        done = [x for x in pl if x["status"] == "committed"]
        same = [x for x in done if x["label"] == x["hyp"] and x["plan"] is not None and x["ref_plan"] is not None]
        print(f"\nwhole chain on the {len(pl)} cases whose true conclusion supports surgery")
        print(f"  committed {len(done)} ({100 * len(done) / len(pl):.1f}%); same diagnosis as the truth and a plan "
              f"drafted {len(same)} ({100 * len(same) / len(pl):.1f}%)")
        other = [x for x in done if x not in same]
        print("  the rest: " + ", ".join(f"{k} {v}" for k, v in sorted(
            {lab: sum(x["label"] == lab for x in other) for lab in {x["label"] for x in other}}.items())))
        if same:
            d = np.array([abs(x["plan"] - x["want"]) for x in same])
            dr = np.array([abs(x["ref_plan"] - x["want"]) for x in same])
            print(f"  |plan - what the patient wants|: mean {d.mean():.2f} mm, within 1 mm {100 * np.mean(d <= 1):.1f}%, "
                  f"90th pct {np.quantile(d, 0.9):.2f}  (same chain on the true landmarks: mean {dr.mean():.2f}, "
                  f"within 1 mm {100 * np.mean(dr <= 1):.1f}%)")
            pairs = [(x["claims"][k], x["ref_claims"][k]) for x in same for k in x["claims"] if k in x["ref_claims"]]
            agree = np.mean([u == v for u, v in pairs])
            print(f"  predicted-outcome claims: {len(pairs)}, same as on the true landmarks {100 * agree:.1f}%")
            kinds = {}
            for u, v in pairs:
                if u != v:
                    kinds[f"{v} -> {u}"] = kinds.get(f"{v} -> {u}", 0) + 1
            print("    differences (truth -> chain): " + (", ".join(f"{k} {v}" for k, v in sorted(kinds.items())) or "none"))
            print(f"  per case: questions to the patient {np.mean([x['counts'].get('ask_patient', 0) for x in same]):.2f}"
                  f" + target elicitations {np.mean([x['counts'].get('elicit_target', 0) for x in same]):.2f}, clinician "
                  f"reviews {np.mean([x['counts'].get('clinician_review', 0) for x in same]):.2f}, refinements "
                  f"{np.mean([x['counts'].get('refine_landmark', 0) for x in same]):.2f}; plan claims signed as an "
                  f"accepted uncertainty in {100 * np.mean([bool(x['overrides']) for x in same]):.1f}% of cases")


def add_args(ap):
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--errors", default="gauss", help="gauss, or real:<json written by cephlink/ct/evaluate.py>")
    ap.add_argument("--det-sd", type=float, default=1.3)
    ap.add_argument("--outlier", type=float, default=0.05)
    ap.add_argument("--rho", type=float, default=0.0, help="shared part of the errors within a case (real errors)")
    ap.add_argument("--cal-errors", default="same", choices=("same", "gauss"))
    ap.add_argument("--n-cal", type=int, default=200)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--tools", default="refine", choices=("refine", "none"))
    ap.add_argument("--refine-sd", type=float, default=0.3)
    ap.add_argument("--refine-errors", default="", help="real:<outputs/pddca_zoom.json>: refinement errors drawn from "
                    "the real 3D zoom; its radius is their conformal radius (overrides --refine-sd)")
    ap.add_argument("--joint", default="", choices=("", "zoom", "mid", "mid_d", "fuse"),
                    help="with --refine-errors: detection and zoom errors drawn as real pairs (see PoolSite)")
    ap.add_argument("--chain-q", default="coarse", choices=("coarse", "max"),
                    help="the chain's bound scale: calibrated on coarse landmarks, or the larger of that and the scale "
                         "calibrated on refined landmarks")
    ap.add_argument("--joint-start", default="ts", choices=("ts", "gt", "atlas"),
                    help="the coarse tool of the pairs: landmark programs on the automatic / manual mask, or the "
                         "multi-atlas median")
    ap.add_argument("--screen-sd", type=float, default=0.0, help="second detector sd per axis; 0: same as --det-sd")
    ap.add_argument("--policies", default=",".join(POLICIES))
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--out", default="")


def main(a):
    rows, info = run(a)
    summarize(rows, info)
    out = Path(a.out or config.out_dir() / f"sim_policies_sd{a.det_sd}_out{a.outlier}_ref{a.refine_sd}_n{a.n}.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"args": vars(a), "info": info, "rows": rows}, ensure_ascii=False, indent=1,
                              default=float))
    print(f"\nwrote {out}")
