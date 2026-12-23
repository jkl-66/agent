"""How much could a learned controller gain? The clairvoyant bound.

Every tool's answer is fixed per case, so the reachable set of states is a product (per landmark: coarse, zoom,
restart, clinician point). Under the any-controller certificate (S_dec, Q calibrated once), a state commits when every
hypothesis interval v_h +- Q U_h clears the threshold. A controller that knew every tool's answer in advance (no truth)
would go to the CHEAPEST committing state. No real controller, learned or LLM, can be cheaper or leave fewer cases
undecided under the same Q; its wrong rate stays <= alpha by the certificate. So
    clairvoyant undecided / cost  vs  the rule agent's  =  the head-room for learning tool calls.
Cost as cephlink.core.consult charges it: zoom or restart 1 per landmark, one clinician review 3 (covers all its points).

  cephlink cert oracle [--procs 8]   (needs outputs/cert_decision_same_all.json)
"""
import json

import numpy as np

from cephlink import config
from cephlink.certificate import decision as C
from cephlink.certificate.decision import X, E, L, T

W = {}


def case_bound(im, ck, intent, Q):
    cand, R, srcs, truth, rc = C.image_inputs(im, W["m"])
    keys = {mk for hk in L.CONCERNS[ck].hypotheses for mk, _ in L.HYPOTHESES[hk].evidence}
    tabs = {mk: C.mtable(mk, cand) for mk in keys}
    ttabs = {mk: C.mtable(mk, truth) for mk in keys}
    one = {n: R[n][:1] for n in R}
    hyps = list(L.CONCERNS[ck].hypotheses)
    order = []
    for h in hyps:
        order += [n for n in C.hyp_names(h) if n not in order]
    a_min, sides, tyes = None, [], []
    for h in hyps:
        o, v, U = C.hgrid(h, cand, R, tabs)
        vstar = float(C.hgrid(h, truth, one, ttabs)[1].reshape(-1)[0])
        tyes.append(vstar >= T)
        v, U = C._place(v, o, order), C._place(U, o, order)
        a = np.abs(v - T) / U
        a_min = a if a_min is None else np.minimum(a, a_min)
        sides.append(v >= T)
    shp = [len(cand[n]) for n in order]
    a_min = np.broadcast_to(a_min, shp)
    s1, s2 = (np.broadcast_to(s, shp) for s in sides)
    ih = intent[ck]
    names = [C.label_of([x, y], hyps, ih) for x in (False, True) for y in (False, True)]
    code = s1.astype(np.int8) * 2 + s2.astype(np.int8)  # label of state = names[code]
    tlab = C.label_of(tyes, hyps, ih)
    und = np.isin(code, [k for k, nm in enumerate(names) if nm == "undecided"])
    wrongs = np.isin(code, [k for k, nm in enumerate(names) if nm != tlab])
    # cost of each state: 1 per zoomed / restarted landmark, 3 once if any clinician point
    nz = np.zeros(shp)
    anyj = np.zeros(shp, bool)
    for j, n in enumerate(order):
        idx = [1] * len(order)
        idx[j] = shp[j]
        s = np.array(srcs[n])
        nz = nz + np.isin(s, ("zoom", "restart")).astype(float).reshape(idx)
        anyj = anyj | (s == "junior").reshape(idx)
    cost = nz + 3.0 * anyj
    auto_ok = ~np.broadcast_to(anyj, shp)
    out = {"id": im["id"], "concern": ck, "truth": tlab}
    for tag, q in Q.items():
        commit = (a_min > q) & ~und
        for scope, mask in (("all", commit), ("auto", commit & auto_ok)):
            if not mask.any():
                out[f"{tag}|{scope}"] = ("undecided", None)
                continue
            c = np.where(mask, cost, np.inf)
            best = np.flatnonzero(c == c.min())
            k = best[np.argmax(a_min.reshape(-1)[best])]  # tie: the widest margin
            out[f"{tag}|{scope}"] = (names[int(code.reshape(-1)[k])], float(c.reshape(-1)[k]))
        # how many of the committing states are wrong (a learned policy could land on one)
        out[f"{tag}|frac_wrong_commit"] = float((commit & wrongs).sum() / max(1, commit.sum()))
    return out


def _job(k):
    im, ck, intent = W["jobs"][k]
    return case_bound(im, ck, intent, {t: W["Q"][t][ck] for t in W["Q"]})


def main(a):
    old = json.loads((config.out_dir() / "cert_decision_same_all.json").read_text())
    test_ids = set(old["test_ids"])
    ims = X.load("all")
    pool = [im for im in ims if im["split"] in ("valid", "test")]
    perm = np.random.default_rng(0).permutation(len(pool))
    shape_ims, rest = [pool[i] for i in perm[:100]], [pool[i] for i in perm[100:]]
    m = X.calibrate(shape_ims, 0.1)
    cases = [c for c in E.cases(rest, 0) if c[0]["id"] in test_ids]
    Q = {f"S_dec|{x}": old["Q"][f"S_dec|{x}"] for x in ("0.1", "0.05", "0.02")}
    W.update(m=m, jobs=cases, Q=Q)
    C.G["tools"] = "all"
    with config.Pool(a.procs) as p:
        res = p.map(_job, range(len(cases)))
    n = len(res)
    print(f"{n} test cases (same distribution, canonical split); Q = S_dec, any-controller certificate")
    print("  alpha   controller                      correct  wrong  undecided  cost")
    summary = {}
    for tag in Q:
        al = tag.split("|")[1]
        run = old["runs"].get(tag)
        if run:
            print(f"  {al:5s}   rule agent (deployed)            {100*run['correct']:5.1f}  {100*run['wrong']:5.2f}"
                  f"  {100*run['undecided']:6.1f}   {run['cost']:.2f}")
        for scope in ("all", "auto"):
            v = [r[f"{tag}|{scope}"] for r in res]
            lab = [x[0] for x in v]
            ok = sum(l == r["truth"] for l, r in zip(lab, res))
            und = lab.count("undecided")
            costs = [x[1] for x in v if x[1] is not None]
            s = {"correct": ok / n, "wrong": (n - ok - und) / n, "undecided": und / n,
                 "cost_committed": float(np.mean(costs)) if costs else None}
            summary[f"{tag}|{scope}"] = s
            name = "clairvoyant (all tools)" if scope == "all" else "clairvoyant (no clinician)"
            print(f"  {al:5s}   {name:32s} {100*s['correct']:5.1f}  {100*s['wrong']:5.2f}  {100*s['undecided']:6.1f}"
                  f"   {s['cost_committed']:.2f} (committed cases)")
        fw = np.mean([r[f"{tag}|frac_wrong_commit"] for r in res])
        print(f"          mean share of committing states that are wrong: {100*fw:.2f}%")
    (config.out_dir() / "cert_oracle.json").write_text(json.dumps({"summary": summary, "rows": res}))


def add_args(ap):
    ap.add_argument("--procs", type=int, default=8)
