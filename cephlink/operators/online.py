"""Operator paths + site memory on the new-machine stream.

`cephlink ops train --setting shift` showed: with Q fixed from ART Plus, `search` over many revealed outputs finds more committing
states and the miscalibration of Q shows up as wrong commits (learned 9.3% > alpha 5%). Here Q is updated online along
the stream exactly as in cert_online.tracker (ACI on err_t = 1{S_dec,t > Q_t}; Lemma 2 makes this sound for ANY
controller, so also for search + learned order). Every policy is then rolled out with its case's Q_t.

  cephlink ops online [--procs 6] [--orders 3]
  -> outputs/op_online.json
"""
import json
import pickle
import time

import numpy as np

from cephlink import config
from cephlink.certificate import decision as C
from cephlink.operators import policy as P
from cephlink.certificate.decision import X, E, L
from cephlink.certificate.online import tracker

OUT = config.out_dir()
W = {}
AL = "0.05"


def _roll(args):
    k, qs = args  # qs: {setting name: Q_t for this case}
    im, ck, intent = W["test"][k]
    g = P.grids(im, ck, intent)
    ops = P.op_list(g)
    rng = np.random.default_rng(k)
    rnd = rng.random(len(ops))
    out = {}
    for name, q in qs.items():
        Xf = P.features(g, ck, q)
        pol = {"learned": W["model"].predict_proba(Xf)[:, 1],
               "heuristic": np.array([(f[3 + len(P.ALL_LM) + len(P.CKS) + 2] + 1e-3) * np.exp(f[3 + len(P.ALL_LM) + len(P.CKS)])
                                      * {"zoom": 1.0, "restart": 0.7, "doctor": 0.3}[o[0]] for f, o in zip(Xf, ops)]),
               "random": rnd}
        for pn, s in pol.items():
            out[f"{pn}|{name}"] = P.rollout(g, ops, s, q)
    return out


def main(a):
    C.G["tools"] = "all"
    alpha = float(AL)
    # --- the shift setting of policy.data, keeping the stream's S_dec
    ims = X.load("art")
    art = [im for im in ims if im["machine"] == "ART Plus"]
    shape_ims = [im for im in art if im["split"] == "test"]
    cal_ims = [im for im in art if im["split"] == "valid"]
    stream = [im for im in ims if im["machine"] != "ART Plus" and im["split"] != "valid"]
    m = X.calibrate(shape_ims, 0.1)
    cal_cases = E.cases(cal_ims, 0)
    jobs_c = {}
    for im, ck, intent in cal_cases:
        jobs_c.setdefault(im["id"], (im, []))[1].append((ck, intent))
    cert = [r for out, _ in C.score_all(list(jobs_c.values()), m, a.procs) for r in out]
    QA = {ck: C.qcal([r["S_dec"] for r in cert if r["concern"] == ck], alpha) for ck in L.CONCERNS}
    test = E.cases(stream, 0, one=True)
    trows = [out[0] for out, _ in C.score_all([(im, [(ck, intent)]) for im, ck, intent in test], m, a.procs)]
    S = np.array([r["S_dec"] for r in trows])
    con = np.array([r["concern"] for r in trows])
    site = np.array([im["machine"] for im, _, _ in test])
    truth = [r["truth"] for r in trows]
    n = len(test)
    print(f"stream {n} cases; fixed-A certificate failure {100 * np.mean([S[i] > QA[con[i]] for i in range(n)]):.1f}%",
          flush=True)
    settings = {"fixed": dict(eta=0.0, per_site=False), "pooled_eta0.1": dict(eta=0.1, per_site=False),
                "pooled_eta0.5": dict(eta=0.5, per_site=False), "site_eta0.1": dict(eta=0.1, per_site=True),
                "site_eta0.1_p0.25": dict(eta=0.1, per_site=True, p=0.25)}
    W.update(m=m, test=test, model=pickle.loads((OUT / "op_policy_shift_model.pkl").read_bytes())[AL])
    P.W.update(m=m)
    res = {"n": n, "QA": QA, "orders": []}
    rng = np.random.default_rng(a.seed)
    for oi in range(a.orders):
        o = rng.permutation(n)
        Qs = {}
        for name, kw in settings.items():
            Q, err, _ = tracker(S, con, site, QA, o, alpha, rng=np.random.default_rng(a.seed + oi), **kw)
            Qs[name] = (Q, float(err.mean()))
        t0 = time.time()
        with config.Pool(a.procs) as pool:
            rolls = pool.map(_roll, [(k, {nm: float(Qs[nm][0][k]) for nm in settings}) for k in range(n)], chunksize=2)
        rows = {}
        for name in settings:
            r = {"cert_failure": Qs[name][1]}
            for pn in ("learned", "heuristic", "random"):
                r[pn] = P.summarize([x[f"{pn}|{name}"] for x in rolls], truth, -1e11)
            out = C.run_all(test, list(Qs[name][0]), m, a.procs)
            r["rule"] = C.summarize_runs(trows, out)
            rows[name] = r
            print(f"order {oi} {name:18s} cert failure {100 * r['cert_failure']:5.2f}% | " + " | ".join(
                f"{pn} {100 * r[pn]['correct']:.1f}/{100 * r[pn]['wrong']:.2f}/{100 * r[pn]['undecided']:.1f} c{r[pn]['cost']:.2f}"
                for pn in ("rule", "learned", "heuristic", "random")), flush=True)
        res["orders"].append(rows)
        print(f"  ({time.time() - t0:.0f} s)", flush=True)
    keys = list(settings)
    res["mean"] = {nm: {pn: {k: float(np.mean([o[nm][pn][k] for o in res["orders"]])) for k in ("correct", "wrong", "undecided", "cost")}
                        for pn in ("rule", "learned", "heuristic", "random")} for nm in keys}
    for nm in keys:
        res["mean"][nm]["cert_failure"] = float(np.mean([o[nm]["cert_failure"] for o in res["orders"]]))
    (OUT / "op_online.json").write_text(json.dumps(res))
    print("\nmean over orders (correct / wrong / undecided %, cost):")
    for nm in keys:
        v = res["mean"][nm]
        print(f"  {nm:18s} cert failure {100 * v['cert_failure']:5.2f}% | " + " | ".join(
            f"{pn} {100 * v[pn]['correct']:.1f}/{100 * v[pn]['wrong']:.2f}/{100 * v[pn]['undecided']:.1f} c{v[pn]['cost']:.2f}"
            for pn in ("rule", "learned", "heuristic", "random")))


def add_args(ap):
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--orders", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
