"""Evaluate the rule agent (the consultation chain with a fixed controller) on Aariz.

Arms
  pipeline         coarse points, the rule as is: no bound, no tool call
  agent            one fixed radius per landmark
  agent_case       per-case radius: the conformal radius of the error divided by the tool's own spread, times this
                   case's spread (heatmap covariance and disagreement of the 5 rotated views)
  agent_ell        the same as an ellipse (Mahalanobis length of the error in this case's covariance), so a landmark
                   that slides along a contour gets a long radius along it and a short one across it
  agent_alarm      agent_ell, and an image with too many unusual landmarks goes to the clinician
  agent_restart20  agent_ell, and a landmark whose radius is above 20 mm is zoomed from the shape model's prediction.
                   This is the deployed rule agent, the "rule agent" row of `cephlink ops`
  junior_rule      reference: the rule on the junior orthodontists' points

  cephlink agent eval --setting same     all-machine tools; calibrated on the 150 validation images; 150 test x 3
  cephlink agent eval --setting shift    ART-Plus-only tools; A = ART Plus validation, B = the six other machines'
                                         validation; stream = the others' train + test images, one complaint each
  -> agent_<setting>.json
"""
import json
import os
import time
from pathlib import Path

import numpy as np

from cephlink import config
from cephlink.agent import chain as E
from cephlink.agent.chain import L, Consultation, DiagnosisOnly, conformal_radius, calib_q, consult, label  # noqa: F401

DATA = config.data_dir()
C0 = 0.3  # mm, floor of every spread
# AARIZ_ZTTA=1: the zoom's covariance also gets the disagreement of its 5 rotated views (cephlink/tools/zoom_views.py)
ZTTA = os.environ.get("AARIZ_ZTTA", "") == "1"
# AARIZ_SHAPECOV=1: the coarse point's covariance also gets r r^T, r = its residual from the robust shape-model fit
# (cephlink/tools/shape_model.py): where the other landmarks say it should be
SHAPECOV = os.environ.get("AARIZ_SHAPECOV", "") == "1"


def load(model_set):
    meta = json.loads((DATA / "meta.json").read_text())
    rd = lambda f: json.loads((DATA / model_set / f).read_text())  # noqa: E731
    co, zo, cu, zu = rd("coarse.json"), rd("zoom.json"), rd("coarse_unc.json"), rd("zoom_unc.json")
    if ZTTA:
        zt = rd("zoom_tta.json")
        for i in zu:
            for n in zu[i]:
                zu[i][n]["tta_cov"] = zt[i][n]["tta_cov"]
    zs = rd("zoom_shape.json") if (DATA / model_set / "zoom_shape.json").exists() else None
    if SHAPECOV:
        sh = rd("shape.json")
        for i in cu:
            for n in cu[i]:
                cu[i][n]["shape_res"] = sh[i][n]["res"]
    ims = []
    for r in meta:
        i = r["id"]
        ims.append({"id": i, "split": r["split"], "machine": r["machine"], "scale_ok": r["scale_ok"],
                    "truth": {n: L.embed(p) for n, p in r["senior"].items()},
                    "junior": {n: L.embed(p) for n, p in r["junior"].items()},
                    "coarse": {n: L.embed(p) for n, p in co[i].items()},
                    "zoom": {n: L.embed(p) for n, p in zo[i].items()},
                    "cu": cu[i], "zu": zu[i]})
        if zs is not None:  # the zoom restarted at the shape-model prediction (cephlink/tools/restart.py)
            ims[-1]["zs"] = {n: L.embed(v["p"]) for n, v in zs[i].items()}
            ims[-1]["zsu"] = zs[i]
    return ims


def cov(im, kind, n):
    """2 x 2 covariance (image axes x, y down; mm^2) of the tool's point of landmark n on this case."""
    u = im["cu" if kind == "coarse" else "zu"][n]
    c = np.array(u["cov"])
    far = max(0.0, u["spread"] ** 2 - np.trace(c)) / 2  # probability beyond the 6 mm window, spread isotropically
    s = c + (far + C0 ** 2) * np.eye(2)
    if "tta_cov" in u:  # always for the coarse point; for the zoom with AARIZ_ZTTA=1
        s = s + np.array(u["tta_cov"])
    if "shape_res" in u:  # coarse point with AARIZ_SHAPECOV=1
        s = s + np.outer(u["shape_res"], u["shape_res"])
    return s


def err2(im, src, n):
    d = im[src][n] - im["truth"][n]
    return np.array([d[1], -d[2]])  # back from the embedding (0, x, -y)


def emb(v):
    return np.array([0.0, v[0], -v[1]])


def fit(cal, kind, alpha):
    """Per-landmark scales: q_iso for |e| / sqrt(trace), q_ell for the Mahalanobis length of e."""
    names = list(cal[0]["truth"])
    q_iso, q_ell = {}, {}
    for n in names:
        si = [np.linalg.norm(err2(im, kind, n)) / np.sqrt(np.trace(cov(im, kind, n))) for im in cal]
        se = []
        for im in cal:
            e, s = err2(im, kind, n), cov(im, kind, n)
            se.append(float(np.sqrt(e @ np.linalg.solve(s, e))))
        q_iso[n], q_ell[n] = conformal_radius(si, alpha), conformal_radius(se, alpha)
    return q_iso, q_ell


def radii(im, kind, q, shape):
    out = {}
    for n in q:
        s = cov(im, kind, n)
        if shape == "iso":
            out[n] = float(q[n] * np.sqrt(np.trace(s)))
        else:
            w, v = np.linalg.eigh(s)
            out[n] = np.array([q[n] * np.sqrt(max(w[0], 0)) * emb(v[:, 0]), q[n] * np.sqrt(max(w[1], 0)) * emb(v[:, 1]),
                               np.zeros(3)])
    return out


def rmax(r):
    r = np.asarray(r, float)
    return float(np.linalg.norm(r, axis=1).max()) if r.ndim == 2 else float(np.max(r))


def flags(im, th):
    """Landmarks whose heatmap spread or view disagreement is above its calibration threshold."""
    return np.array([im["cu"][n]["spread"] > th["spread"][n] or
                     np.sqrt(np.trace(im["cu"][n]["tta_cov"])) > th["tta"][n] for n in th["spread"]])


def alarm_model(cal):
    names = list(cal[0]["truth"])
    th = {"spread": {n: np.percentile([im["cu"][n]["spread"] for im in cal], 90) for n in names},
          "tta": {n: np.percentile([np.sqrt(np.trace(im["cu"][n]["tta_cov"])) for im in cal], 90) for n in names}}
    th["cut"] = float(np.percentile([flags(im, th).mean() for im in cal], 99))
    return th


class Site(E.RealSite):
    """RealSite with a per-case zoom radius."""

    def __init__(self, im, intent, r_zoom, r_manual):
        super().__init__(im, intent, r_zoom, r_manual)

    def refine_landmark(self, name, xyz, radius):
        self.moves.append(("zoom", name))
        return self.im["zoom"][name], self.r_zoom[name]


class GateSite(Site):
    """Site whose zoom knows its reach: the crop is 25.6 mm wide and the zoom was trained from starts within 8 mm of
    the point, so when the coarse point's own radius is above `gate` mm the zoom cannot be trusted to have found the
    point; its answer then keeps the coarse radius and the chain goes on to the clinician (agent_gate<mm> arms)."""

    def __init__(self, im, intent, r_zoom, r_manual, r_coarse, gate):
        super().__init__(im, intent, r_zoom, r_manual)
        self.r_coarse, self.gate = r_coarse, gate

    def refine_landmark(self, name, xyz, radius):
        p, r = super().refine_landmark(name, xyz, radius)
        if rmax(self.r_coarse[name]) > self.gate:
            self.moves.append(("gated", name))
            return p, self.r_coarse[name]
        return p, r


def restart_radius(im, n, q):
    """Ellipse radius of the restarted zoom: its heatmap covariance plus the disagreement between where it landed and
    where the shape model put the start (a restart that wandered off the prediction is less sure), scaled by the
    zoom's per-landmark scale q."""
    u = im["zsu"][n]
    d = np.array(u["p"]) - np.array(u["start"])
    s = np.array(u["cov"]) + (max(0.0, u["spread"] ** 2 - np.trace(u["cov"])) / 2 + C0 ** 2) * np.eye(2) + np.outer(d, d)
    w, v = np.linalg.eigh(s)
    return np.array([q * np.sqrt(max(w[0], 0)) * emb(v[:, 0]), q * np.sqrt(max(w[1], 0)) * emb(v[:, 1]), np.zeros(3)])


class RestartSite(GateSite):
    """GateSite whose out-of-reach zoom restarts at the shape-model prediction (agent_restart<mm> arms)."""

    def __init__(self, im, intent, r_zoom, r_manual, r_coarse, gate, zq):
        super().__init__(im, intent, r_zoom, r_manual, r_coarse, gate)
        self.zq = zq

    def refine_landmark(self, name, xyz, radius):
        if rmax(self.r_coarse[name]) > self.gate:
            self.moves.append(("restart", name))
            return self.im["zs"][name], restart_radius(self.im, name, self.zq[name])
        return Site.refine_landmark(self, name, xyz, radius)


def calibrate(cal, alpha):
    """Everything the arms need, from labelled calibration images."""
    base = E.calibrate(cal, alpha)  # fixed radii (v1 agent), clinician radius, q's of the fixed radii
    used = sorted({n for ck in L.CONCERNS for n in L.reads(ck, cal[0]["truth"])})
    cq_iso, cq_ell = fit(cal, "coarse", alpha)
    zq_iso, zq_ell = fit(cal, "zoom", alpha)
    m = {"base": base, "used": used, "alarm": alarm_model(cal), "zq_ell": zq_ell}
    for shape, cq, zq in (("iso", cq_iso, zq_iso), ("ell", cq_ell, zq_ell)):
        rc = lambda im, cq=cq, shape=shape: radii(im, "coarse", cq, shape)  # noqa: E731
        rz = lambda im, zq=zq, shape=shape: radii(im, "zoom", zq, shape)  # noqa: E731
        m[shape] = {"rc": rc, "rz": rz,
                    "q": calib_q(cal, lambda im, ck, rc=rc: (im["coarse"], rc(im)), alpha),
                    "floor": float(np.median([rmax(rz(im)[n]) for im in cal for n in used])) + 0.05,
                    "cover_c": float(np.mean([np.linalg.norm(err2(im, "coarse", n)) <= rmax(rc(im)[n])
                                              for im in cal for n in used])),
                    "mean_r": float(np.mean([rmax(rc(im)[n]) for im in cal for n in used]))}
    return m


def run(arm, im, ck, intent, m):
    """One consultation; arm in pipeline, junior_rule, agent (fixed radii), agent_case, agent_ell, agent_alarm."""
    b = m["base"]
    intent_first = arm.endswith("_i")  # e.g. agent_restart20_i: the cephlink.core.consult intent_first rule switched on
    arm = arm[:-2] if intent_first else arm
    if arm in ("pipeline", "junior_rule", "agent"):
        cfg = {"radius": b["iso"], "q": b["q_iso"], "q_zoom": b["q_zoom"], "r_zoom": b["r_zoom"],
               "r_manual": b["r_manual"], "floor": b["floor"]}
        return E.run_arm(arm, im, ck, intent, cfg)
    sh = m["iso" if arm == "agent_case" else "ell"]
    rc, rz = sh["rc"](im), sh["rz"](im)
    if arm.startswith("agent_gate"):  # agent_ell with the zoom's reach, e.g. agent_gate12.8
        site = GateSite(im, intent, rz, b["r_manual"], rc, float(arm[len("agent_gate"):]))
    elif arm.startswith("agent_restart"):  # out of reach: restart the zoom at the shape prediction
        site = RestartSite(im, intent, rz, b["r_manual"], rc, float(arm[len("agent_restart"):]), m["zq_ell"])
    else:
        site = Site(im, intent, rz, b["r_manual"])
    extra, alarm = 0, False
    if arm == "agent_alarm" and flags(im, m["alarm"]).mean() > m["alarm"]["cut"]:
        alarm = True
        used = L.reads(ck, im["coarse"])
        lm = {n: im["junior"][n] if n in used else im["coarse"][n] for n in im["coarse"]}
        rad = {n: b["r_manual"] if n in used else rc[n] for n in lm}
        extra = 3 * len(used)
        site.moves += [("clinician", n) for n in used]
        c, res = consult(lm, rad, ck, site, DiagnosisOnly(max_refine=0, max_independent=0), sh["q"])
    else:
        c, res = consult(dict(im["coarse"]), rc, ck, site,
                         DiagnosisOnly(floor=sh["floor"], max_independent=0, max_refine=1), sh["q"], intent_first)
    counts, cost = c.cost()
    used = L.reads(ck, im["truth"])
    final = c.landmarks()
    return {"label": label(c, ck) if res["status"] == "committed" else "unfinished", "cost": cost + extra,
            "zooms": counts.get("refine_landmark", 0), "alarm": alarm,
            "manual": sum(1 for k, _ in site.moves if k == "clinician"), "moves": site.moves,
            "lm_err": float(np.mean([np.linalg.norm(final[n] - im["truth"][n]) for n in used]))}


def describe(m, tag):
    b = m["base"]
    print(f"[{tag}] clinician radius {b['r_manual']:.2f} mm; fixed radii: q {b['q_iso']:.2f}, floor {b['floor']:.2f}, "
          f"mean radius {np.mean([b['iso'][n] for n in m['used']]):.2f} mm")
    for s in ("iso", "ell"):
        x = m[s]
        print(f"[{tag}] per-case {s}: q {x['q']:.2f}, zoom floor {x['floor']:.2f}, mean coarse radius "
              f"{x['mean_r']:.2f} mm (longest semi-axis for ell), covers {100 * x['cover_c']:.1f}% of calibration points")
    print(f"[{tag}] alarm: share of flagged landmarks above {m['alarm']['cut']:.2f}")


ARMS = ("pipeline", "agent", "agent_case", "agent_ell", "agent_alarm", "agent_restart20", "junior_rule")


def evaluate(rows_in, ms, arms, title, out_path, seed, extra_pairs):
    rows, t0 = [], time.time()
    for k, (im, ck, intent) in enumerate(rows_in):
        truth, scores = E.truth_of(im, ck, intent)
        row = {"id": im["id"], "machine": im["machine"], "scale_ok": im["scale_ok"], "concern": ck, "truth": truth,
               "distance": float(min(abs(s - E.T) for s in scores.values())), "arms": {}}
        for arm in arms:
            name, m, disp = arm if isinstance(arm, tuple) else (arm, ms[0], arm)
            row["arms"][disp] = run(name, im, ck, intent, m)
        rows.append(row)
        if (k + 1) % 200 == 0:
            print(f"  {k + 1}/{len(rows_in)} cases, {time.time() - t0:.0f} s", flush=True)
    names = [a if isinstance(a, str) else a[2] for a in arms]
    summary = {"all": E.table(rows, names, title)}
    near = [r for r in rows if r["distance"] < 0.5]
    summary["near"] = E.table(near, names, "true score within 0.5 SD of the threshold")
    ok = [r for r in rows if r["scale_ok"]]
    if len(ok) < len(rows):
        summary["scale_ok"] = E.table(ok, names, "images whose pixel size is reliable")
    for name in names:
        al = [r["arms"][name].get("alarm", False) for r in rows]
        if any(al):
            print(f"  {name}: alarm on {100 * np.mean(al):.1f}% of cases")
    print("\npaired")
    pairs = {f"{a}-{b}": E.paired(rows, a, b) for a, b in extra_pairs}
    Path(out_path).write_text(json.dumps({"summary": summary, "pairs": pairs, "rows": rows},
                                         default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))
    print(f"\nwrote {out_path}")


def same(a):
    ims = load("all")
    cal = [im for im in ims if im["split"] == "valid"]
    test = [im for im in ims if im["split"] == "test"]
    m = calibrate(cal, a.alpha)
    describe(m, "valid")
    print("\ntools on the test images")
    E.tool_table(test, "test")
    evaluate(E.cases(test, a.seed), [m], ARMS, "test images x 3 complaints", a.out or config.out_dir() / "agent_same.json", a.seed,
             [("agent", "pipeline"), ("agent_ell", "agent"), ("agent_case", "agent"), ("agent_ell", "agent_case"),
              ("agent_alarm", "agent_ell"), ("agent_restart20", "agent_ell")])


def shift(a):
    ims = load("art")
    art = [im for im in ims if im["machine"] == "ART Plus"]
    a_cal = [im for im in art if im["split"] == "valid"]
    other = [im for im in ims if im["machine"] != "ART Plus"]
    b_cal = [im for im in other if im["split"] == "valid"]
    stream = [im for im in other if im["split"] != "valid"]
    print(f"A (ART Plus) calibration {len(a_cal)}; B (6 other machines) calibration {len(b_cal)}, stream {len(stream)}")
    mA, mB = calibrate(a_cal, a.alpha), calibrate(b_cal, a.alpha)
    describe(mA, "A")
    describe(mB, "B")
    print("\ntools (trained on ART Plus only)")
    E.tool_table([im for im in art if im["split"] == "test"], "A test")
    E.tool_table(stream, "B stream")
    arms = [("pipeline", mA, "pipeline"), ("agent", mA, "agent@A"), ("agent_case", mA, "case@A"),
            ("agent_ell", mA, "ell@A"), ("agent_alarm", mA, "alarm@A"), ("agent_restart20", mA, "restart20@A"), ("agent", mB, "agent@B"),
            ("agent_ell", mB, "ell@B")]
    evaluate(E.cases(stream, a.seed, one=True), [mA], arms, "site B stream", a.out or config.out_dir() / "agent_shift.json",
             a.seed, [("case@A", "agent@A"), ("ell@A", "agent@A"), ("alarm@A", "ell@A"), ("alarm@A", "agent@B"),
                      ("ell@B", "agent@B"), ("restart20@A", "ell@A")])


def add_args(ap):
    ap.add_argument("--setting", choices=("same", "shift"), default="same")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--out", default="")


def main(a):
    same(a) if a.setting == "same" else shift(a)
