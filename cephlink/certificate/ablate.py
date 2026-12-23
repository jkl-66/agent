"""Which tools make a wrong state reachable, and how the radius shape trades width for Q.

Same images and shape split as `cephlink/certificate/decision.py same`. For each variant: the tools a controller may use and a
multiplier per tool on its radius (the shape of U; Q is recalibrated, so only the relative sizes matter). Reports
P(S_dec > 0), Q at alpha (per complaint), and how many test cases are still undecided at the coarse state and at the
best reachable state (every landmark at the tool that makes the interval narrowest that the chain could pick: zoom
or restart) -- a proxy for how much work and how many referrals the certificate leaves.

  cephlink cert ablate [--alpha 0.05] [--procs 5]
"""

import numpy as np

from cephlink import config
from cephlink.certificate import decision as C
from cephlink.certificate.decision import X, E, L

V = {}


def inputs_variant(im, m):
    cand, R, srcs, truth, rc = ORIG(im, m)
    keep, mult = V["keep"], V["mult"]
    for n in list(cand):
        idx = [k for k, s in enumerate(srcs[n]) if s in keep]
        cand[n], R[n] = cand[n][idx], R[n][idx] * np.array([mult.get(srcs[n][k], 1.0) for k in idx])[:, None, None]
        srcs[n] = [srcs[n][k] for k in idx]
    return cand, R, srcs, truth, rc


ORIG = C.image_inputs


def job(i):
    im, cs = C.G["jobs"][i]
    out, _ = C.scores_for(im, cs, C.G["m"])
    # coarse-state margins for the workload proxy: the largest Q at which the coarse state is committed
    cand, R, srcs, truth, rc = C.image_inputs(im, C.G["m"])
    one = {n: cand[n][:1] for n in cand}
    Rone = {n: R[n][:1] for n in R}
    tabs = {mk: C.mtable(mk, one) for mk in C.VM}
    for r in out:
        hyps = L.CONCERNS[r["concern"]].hypotheses
        r["commit_c"] = min(float((abs(v - C.T) / U).reshape(-1)[0])
                            for v, U in (C.hgrid(h, one, Rone, tabs)[1:] for h in hyps))
    return out


VARIANTS = [
    ("all tools", ("coarse", "zoom", "restart", "junior"), {}),
    ("no clinician", ("coarse", "zoom", "restart"), {}),
    ("no restart", ("coarse", "zoom", "junior"), {}),
    ("coarse + zoom", ("coarse", "zoom"), {}),
    ("coarse only", ("coarse",), {}),
    ("all, clinician radius x2", ("coarse", "zoom", "restart", "junior"), {"junior": 2.0}),
    ("all, clinician radius x0.5", ("coarse", "zoom", "restart", "junior"), {"junior": 0.5}),
    ("all, restart radius x2", ("coarse", "zoom", "restart", "junior"), {"restart": 2.0}),
    ("all, zoom+restart x0.7", ("coarse", "zoom", "restart", "junior"), {"zoom": 0.7, "restart": 0.7}),
    ("all, coarse x1.5", ("coarse", "zoom", "restart", "junior"), {"coarse": 1.5}),
]


def add_args(ap):
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--procs", type=int, default=5)


def main(a):
    ims = X.load("all")
    pool = [im for im in ims if im["split"] in ("valid", "test")]
    perm = np.random.default_rng(0).permutation(len(pool))
    m = X.calibrate([pool[i] for i in perm[:100]], 0.1)
    rest = [pool[i] for i in perm[100:]]
    by = {}
    for im, ck, intent in E.cases(rest, 0):
        by.setdefault(im["id"], (im, []))[1].append((ck, intent))
    jobs = list(by.values())
    ids = [j[0]["id"] for j in jobs]
    cert_ids = set(ids[:100])
    C.image_inputs = inputs_variant
    print(f"alpha {a.alpha}; 100 calibration images x 3 complaints, 100 test x 3")
    print("  variant                       P(S>0)   Q chin_long/chin_short/underbite   test undecided at coarse state")
    for name, keep, mult in VARIANTS:
        V.update(keep=keep, mult=mult)
        C.G.update(jobs=jobs, m=m)
        with config.Pool(a.procs) as p:
            rows = [r for out in p.map(job, range(len(jobs))) for r in out]
        cert = [r for r in rows if r["id"] in cert_ids]
        test = [r for r in rows if r["id"] not in cert_ids]
        Q = {ck: C.qcal([r["S_dec"] for r in cert if r["concern"] == ck], a.alpha) for ck in L.CONCERNS}
        und = np.mean([r["commit_c"] <= Q[r["concern"]] for r in test])
        print(f"  {name:28s} {np.mean([r['S_dec'] > 0 for r in rows]):6.3f}   "
              + " / ".join(f"{Q[ck]:5.2f}" for ck in L.CONCERNS) + f"                 {100 * und:5.1f}%", flush=True)
