"""The operators, and a learned order to call them in.

Every action is an OPERATOR with a precondition, a cost, an effect on the case state and a one-line spec (the same
spec can be handed to an LLM as its tool description, so an LLM baseline sees exactly these operators):
  zoom(n)     reveal the zoom answer for landmark n            cost 1
  restart(n)  reveal the zoom restarted at the shape-model prediction of n (distances / angles of the other points)
                                                                cost 1
  doctor(n)   reveal the clinician's point for n               cost 3 for the first clinician call, 1 after
  search      free: among ALL revealed candidates (any mix, including going back to an earlier one) find a state
              whose every hypothesis interval clears the threshold at scale Q; commit the widest-margin one
  stop        hand the case to the doctor (undecided)
Why `search` is safe: S_dec (cephlink/certificate/decision.py) covers every controller that commits only states with margin > Q, so
any order of operators and any choice among revealed candidates keeps P(commit and wrong) <= alpha.

The learned part: which operator to reveal next, and when to stop. Imitation of the clairvoyant controller
(cephlink/certificate/oracle.py): on training cases, the operators used by the cheapest committing state are positives. Features are
known BEFORE the call (coarse radius, the landmark's share in the binding interval, tool type, landmark, complaint,
the coarse-state margin), so the policy is a ranking of operators per case; it reveals in that order, runs `search`
after each reveal, and stops when it can commit or when the next operator's score falls below tau (sweep tau ->
cost / undecided curve).
Policies compared on the 300 test cases (same distribution, canonical split), Q = S_dec:
  rule agent (deployed), learned ranking, hand heuristic ranking (sensitivity x coarse radius, zoom < restart <
  doctor), random ranking, reveal-everything, clairvoyant.
Train = shape images (100) + calibration images (100), 3 complaints each. Test images never seen.

  cephlink ops list                              the operators, one line each
  cephlink ops train --setting same|shift        fit the order, evaluate every policy -> op_policy_<setting>*
  cephlink ops rank  --rankings FILE             evaluate an order that something else (e.g. an LLM) wrote
"""
import json
import time
from pathlib import Path

import numpy as np

from cephlink import config
from cephlink.certificate import decision as C
from cephlink.certificate.decision import X, E, L, T

OPS = {
    "zoom": {"src": "zoom", "cost": 1, "spec": "局部放大精修这个点，返回新位置和误差椭圆"},
    "restart": {"src": "restart", "cost": 1,
                "spec": "在形状模型（其余点的距离和角度）预测的位置重新放大，纠正粗检测的大错"},
    "doctor": {"src": "junior", "cost": 3, "spec": "请医生补这个点（本例第一次 3，之后每点 1）"},
    "search": {"cost": 0, "spec": "在已有的全部候选里找能下结论的组合，提交间隔最宽的那个"},
    "stop": {"cost": 0, "spec": "交医生，未定"},
}
TOOLS = ("zoom", "restart", "doctor")
ALL_LM = ['ANS', 'UIT', 'LIT', 'Me', 'Po', 'Or', 'N', 'S', 'B', 'A', 'Sn', 'Pog_s', 'N_s']
CKS = list(L.CONCERNS)
ALPHAS = ("0.05", "0.1")
W = {}


def grids(im, ck, intent):
    cand, R, srcs, truth, rc = C.image_inputs(im, W["m"])
    keys = {mk for hk in L.CONCERNS[ck].hypotheses for mk, _ in L.HYPOTHESES[hk].evidence}
    tabs = {mk: C.mtable(mk, cand) for mk in keys}
    ttabs = {mk: C.mtable(mk, truth) for mk in keys}
    one = {n: R[n][:1] for n in R}
    hyps = list(L.CONCERNS[ck].hypotheses)
    order = []
    for h in hyps:
        order += [n for n in C.hyp_names(h) if n not in order]
    shp = [len(cand[n]) for n in order]
    a_min, sides, tyes, share = None, [], [], {}
    for h in hyps:
        o, v, U = C.hgrid(h, cand, R, tabs)
        vstar = float(C.hgrid(h, truth, one, ttabs)[1].reshape(-1)[0])
        tyes.append(vstar >= T)
        # each landmark's share of U_h^2 at the coarse state (index 0 everywhere)
        c0 = tuple([0] * len(o))
        g = {}
        for mk, d in L.HYPOTHESES[h].evidence:
            names, val, grad = tabs[mk]
            for j, n in enumerate(names):
                gg = grad[tuple([0] * len(names))][j] * d / (len(L.HYPOTHESES[h].evidence) * L.MEASURES[mk].sd)
                g[n] = g.get(n, 0) + gg
        tot = sum(float(((R[n][0] @ g[n]) ** 2).sum()) for n in g) + 1e-12
        share[h] = {n: float(((R[n][0] @ g[n]) ** 2).sum()) / tot for n in g}
        share[h]["_a0"] = float(abs(v[c0] - T) / U[c0])
        v = np.broadcast_to(C._place(v, o, order), shp)
        U = np.broadcast_to(C._place(U, o, order), shp)
        a = (np.abs(v - T) / U).astype(np.float32)
        a_min = a if a_min is None else np.minimum(a, a_min)
        sides.append(v >= T)
    ih = intent[ck]
    names = [C.label_of([x, y], hyps, ih) for x in (False, True) for y in (False, True)]
    code = (sides[0].astype(np.int8) * 2 + sides[1].astype(np.int8))
    tlab = C.label_of(tyes, hyps, ih)
    und = np.isin(code, [k for k, nm in enumerate(names) if nm == "undecided"])
    A = np.where(und, np.float32(-1), a_min)
    del a_min, und
    return dict(order=order, srcs=srcs, rc=rc, A=A, code=code, names=names, tlab=tlab, hyps=hyps, share=share)


def op_list(g):
    """Every revealable operator of the case: (tool, landmark, axis, index on that axis)."""
    out = []
    for j, n in enumerate(g["order"]):
        for t in TOOLS:
            if OPS[t]["src"] in g["srcs"][n]:
                out.append((t, n, j, g["srcs"][n].index(OPS[t]["src"])))
    return out


def features(g, ck, q):
    rows = []
    hyps = g["hyps"]
    bind = min(hyps, key=lambda h: g["share"][h]["_a0"])  # the hypothesis closest to its threshold
    a0 = min(g["share"][h]["_a0"] for h in hyps)
    for t, n, j, k in op_list(g):
        r = X.rmax(g["rc"][n])
        f = [float(t == x) for x in TOOLS] + [float(n == x) for x in ALL_LM] + [float(ck == x) for x in CKS]
        f += [np.log(r), float(r > 20.0), g["share"][bind].get(n, 0.0), max(g["share"][h].get(n, 0.0) for h in hyps),
              a0 / max(q, 0.05), np.log(a0 / max(q, 0.05) + 1e-3)]
        rows.append(f)
    return np.array(rows, float)


def clairvoyant_ops(g, q):
    """Operators used by the cheapest committing state (ties: widest margin); None if nothing commits."""
    shp = g["A"].shape
    nz = np.zeros(shp, np.float32)
    anyj = np.zeros(shp, bool)
    for j, n in enumerate(g["order"]):
        idx = [1] * len(shp)
        idx[j] = shp[j]
        s = np.array(g["srcs"][n])
        nz = nz + np.isin(s, ("zoom", "restart")).astype(np.float32).reshape(idx)
        anyj = anyj | (s == "junior").reshape(idx)
    cost = nz + 2.0 * anyj + np.broadcast_to(np.zeros(shp, np.float32), shp)
    # doctor points cost 3 for the first, 1 after: cost = (#non-coarse) + 2 * any_doctor
    nj = np.zeros(shp, np.float32)
    for j, n in enumerate(g["order"]):
        idx = [1] * len(shp)
        idx[j] = shp[j]
        nj = nj + (np.array(g["srcs"][n]) == "junior").astype(np.float32).reshape(idx)
    cost = cost + nj
    ok = g["A"] > q
    if not ok.any():
        return None, None
    c = np.where(ok, cost, np.inf)
    best = np.flatnonzero(c == c.min())
    k = best[np.argmax(g["A"].reshape(-1)[best])]
    st = np.unravel_index(k, shp)
    used = {(g["srcs"][n][st[j]], n) for j, n in enumerate(g["order"]) if st[j] != 0}
    return used, float(c.reshape(-1)[k])


def rollout(g, ops, scores, q):
    """Reveal operators in score order; search after each; returns the path (cost, label or None) per prefix."""
    allowed = [[0] for _ in g["order"]]
    path, cost, doc = [], 0.0, False

    def search():
        sub = g["A"][np.ix_(*allowed)]
        k = int(np.argmax(sub))
        if sub.reshape(-1)[k] <= q:
            return None
        st = np.unravel_index(k, sub.shape)
        full = tuple(allowed[j][st[j]] for j in range(len(st)))
        c = int(g["code"][full])
        return g["names"][c], 1.0 if c == 3 else 0.0  # code 3: both hypotheses hold -> ask the patient

    lab, ask = search() or (None, 0.0)
    path.append((ask, lab, np.inf))
    if lab is not None:
        return path
    for i in np.argsort(-scores, kind="stable"):
        t, n, j, k = ops[i]
        cost += (3.0 if not doc else 1.0) if t == "doctor" else 1.0
        doc = doc or t == "doctor"
        allowed[j].append(k)
        lab, ask = search() or (None, 0.0)
        path.append((cost + ask, lab, float(scores[i])))
        if lab is not None:
            break
    return path


def _prep(k):
    im, ck, intent = W["jobs"][k]
    g = grids(im, ck, intent)
    out = {"id": im["id"], "concern": ck, "truth": g["tlab"], "ops": [o[:2] for o in op_list(g)]}
    for al in ALPHAS:
        q = W["Q"][al][ck]
        used, c = clairvoyant_ops(g, q)
        out[f"X|{al}"] = features(g, ck, q).tolist()
        out[f"y|{al}"] = [int(used is not None and (OPS[t]["src"], n) in used) for t, n in out["ops"]]
        out[f"clair|{al}"] = c
    return out


def _roll(k):
    im, ck, intent = W["jobs"][k]
    g = grids(im, ck, intent)
    ops = op_list(g)
    rng = np.random.default_rng(k)
    out = {"truth": g["tlab"]}
    for al in ALPHAS:
        q = W["Q"][al][ck]
        Xf = features(g, ck, q)
        pol = {"learned": W["model"][al].predict_proba(Xf)[:, 1],
               "heuristic": np.array([(f[3 + len(ALL_LM) + len(CKS) + 2] + 1e-3) * np.exp(f[3 + len(ALL_LM) + len(CKS)])
                                      * {"zoom": 1.0, "restart": 0.7, "doctor": 0.3}[o[0]] for f, o in zip(Xf, ops)]),
               "random": rng.random(len(ops))}
        llm = W.get("llm", {}).get(f"{k}|{al}")
        if llm is not None:  # the LLM's ordered list of operator ids; operators it left out are never revealed
            sc = np.full(len(ops), -1e12)
            for r, i in enumerate(llm):
                if 0 <= i < len(ops):
                    sc[i] = len(ops) - r
            pol = {"llm": sc}
        for name, s in pol.items():
            out[f"{name}|{al}"] = rollout(g, ops, s, q)
        if W.get("export"):
            hy = g["hyps"]
            bind = min(hy, key=lambda h: g["share"][h]["_a0"])
            out[f"table|{al}"] = {
                "complaint": ck, "margin_over_Q": round(min(g["share"][h]["_a0"] for h in hy) / max(q, 0.05), 3),
                "operators": [{"id": i, "op": t, "landmark": n, "coarse_radius_mm": round(X.rmax(g["rc"][n]), 1),
                               "share_of_uncertainty": round(g["share"][bind].get(n, 0.0), 3)}
                              for i, (t, n, j, kk) in enumerate(ops)]}
    return out


def summarize(paths, truths, tau):
    """Stop at the first prefix that commits, or before revealing an operator scored below tau."""
    res = []
    for p, t in zip(paths, truths):
        cost, lab = 0.0, None
        for c, l, s in p:
            if s < tau:
                break
            cost, lab = c, l
            if l is not None:
                break
        res.append((cost, "undecided" if lab is None else ("correct" if lab == t else "wrong")))
    n = len(res)
    v = [r[1] for r in res]
    return {"correct": v.count("correct") / n, "wrong": v.count("wrong") / n, "undecided": v.count("undecided") / n,
            "cost": float(np.mean([r[0] for r in res]))}


def data(a):
    """(m, train cases, test cases, Q per alpha, rule agent summary per alpha) for the setting."""
    if a.setting == "same":
        old = json.loads((config.out_dir() / "cert_decision_same_all.json").read_text())
        cert_ids, test_ids = set(old["cert_ids"]), set(old["test_ids"])
        ims = X.load("all")
        pool = [im for im in ims if im["split"] in ("valid", "test")]
        perm = np.random.default_rng(0).permutation(len(pool))
        shape_ims, rest = [pool[i] for i in perm[:100]], [pool[i] for i in perm[100:]]
        m = X.calibrate(shape_ims, 0.1)
        rest_cases = E.cases(rest, 0)
        train = E.cases(shape_ims, 0) + [c for c in rest_cases if c[0]["id"] in cert_ids]
        test = [c for c in rest_cases if c[0]["id"] in test_ids]
        Q = {al: old["Q"][f"S_dec|{al}"] for al in ALPHAS}
        rule = {al: old["runs"][f"S_dec|{al}"] for al in ALPHAS}
        return m, train, test, Q, rule
    # shift: ART Plus is the only labelled machine; S_dec calibrated on ART valid; test = 539-case stream of 6 machines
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
    res_c = C.score_all(list(jobs_c.values()), m, a.procs)
    cert = [r for out, _ in res_c for r in out]
    Q = {al: {ck: C.qcal([r["S_dec"] for r in cert if r["concern"] == ck], float(al)) for ck in L.CONCERNS}
         for al in ALPHAS}
    test = E.cases(stream, 0, one=True)  # the same 539 cases and intents as `cephlink agent eval --setting shift`
    res_s = C.score_all([(im, [(ck, intent)]) for im, ck, intent in test], m, a.procs)
    trows = [out[0] for out, _ in res_s]
    rule = {}
    for al in ALPHAS:
        out = C.run_all(test, [Q[al][r["concern"]] for r in trows], m, a.procs)
        rule[al] = C.summarize_runs(trows, out)
    train = E.cases(shape_ims, 0) + cal_cases
    return m, train, test, Q, rule


def report(te, rule, clair=None):
    truths = [r["truth"] for r in te]
    rep = {}
    names = [k.split("|")[0] for k in te[0] if "|" in k and not k.startswith("table")]
    for al in ALPHAS:
        run = rule[al]
        print(f"alpha {al} (Q = S_dec; every policy below has P(commit and wrong) <= alpha; cost incl. patient questions)")
        print("  policy                       correct  wrong  undecided  cost")
        print(f"  rule agent (deployed)          {100*run['correct']:5.1f}  {100*run['wrong']:5.2f}  "
              f"{100*run['undecided']:6.1f}   {run['cost']:.2f}")
        rep[al] = {"rule": run}
        llm_cost = None
        if f"llm|{al}" in te[0]:
            llm_cost = summarize([r[f"llm|{al}"] for r in te], truths, -1e11)["cost"]
        for name in dict.fromkeys(names):
            if f"{name}|{al}" not in te[0]:
                continue
            paths = [r[f"{name}|{al}"] for r in te]
            ss = [s for p in paths for _, _, s in p[1:] if s > -1e11]
            taus = [-1e11] if name in ("random", "llm") or not ss else \
                [-1e11] + list(np.quantile(ss, np.linspace(0.02, 0.98, 49)))
            curve = [{"tau": float(t), **summarize(paths, truths, t)} for t in taus]
            rep[al][name] = curve
            f = curve[0]
            print(f"  {name:10s} (until commit)   {100*f['correct']:5.1f}  {100*f['wrong']:5.2f}  {100*f['undecided']:6.1f}"
                  f"   {f['cost']:.2f}")
            if len(curve) > 1:
                at_u = min((c for c in curve if c["undecided"] <= run["undecided"]), key=lambda c: c["cost"], default=None)
                at_c = min((c for c in curve if c["cost"] <= run["cost"]), key=lambda c: c["undecided"], default=None)
                if at_c:
                    print(f"  {name:10s}   at cost <= rule: undecided {100*at_c['undecided']:.1f}%, wrong "
                          f"{100*at_c['wrong']:.2f}%, cost {at_c['cost']:.2f}")
                if at_u:
                    print(f"  {name:10s}   at undecided <= rule: cost {at_u['cost']:.2f}, wrong {100*at_u['wrong']:.2f}%")
                if llm_cost is not None:
                    at_l = min((c for c in curve if c["cost"] <= llm_cost), key=lambda c: c["undecided"], default=None)
                    if at_l:
                        rep[al][f"{name}@llm_cost"] = at_l
                        print(f"  {name:10s}   at cost <= LLM ({llm_cost:.2f}): correct {100*at_l['correct']:.1f}%, "
                              f"wrong {100*at_l['wrong']:.2f}%, undecided {100*at_l['undecided']:.1f}%, cost {at_l['cost']:.2f}")
        print()
    return rep


def main(a):
    import pickle
    C.G["tools"] = "all"
    m, train, test, Q, rule = data(a)
    W.update(m=m, Q=Q)
    tag = a.setting
    if getattr(a, "limit", 0):
        train, test, tag = train[:a.limit], test[:a.limit], f"{a.setting}_try{a.limit}"
        print(f"--limit {a.limit}: a trial run; only the 'rule agent' row uses every test case\n")
    mp = config.out_dir() / f"op_policy_{tag}_model.pkl"
    if getattr(a, "rankings", None):
        W["llm"] = json.loads(Path(a.rankings).read_text())
        W["model"] = pickle.loads(mp.read_bytes())
        idx = sorted({int(k.split("|")[0]) for k in W["llm"]})
        W["jobs"] = test
        with config.Pool(a.procs) as p:
            te = p.map(_roll, idx, chunksize=1)
        print(f"external rankings on {len(idx)} of {len(test)} test cases\n")
        # rule agent on the same subset is not stored per case for `same`; compare against the learned run file
        prev = json.loads((config.out_dir() / f"op_policy_{a.setting}_cases.json").read_text())
        sub = [prev[i] for i in idx]
        for r, s in zip(te, sub):
            r.update({k: v for k, v in s.items() if k != "truth"})
        rep = report(te, rule)
        (config.out_dir() / f"op_policy_{a.setting}_llm.json").write_text(json.dumps({"report": rep, "idx": idx}))
        return
    W["jobs"] = train
    t0 = time.time()
    with config.Pool(a.procs) as p:
        tr = p.map(_prep, range(len(train)), chunksize=1)
    print(f"[{a.setting}] train: {len(tr)} cases prepared in {time.time() - t0:.0f} s", flush=True)
    from sklearn.ensemble import GradientBoostingClassifier
    W["model"] = {}
    for al in ALPHAS:
        Xs = np.concatenate([np.array(r[f"X|{al}"]) for r in tr])
        ys = np.concatenate([np.array(r[f"y|{al}"]) for r in tr])
        W["model"][al] = GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                                    subsample=0.8, random_state=0).fit(Xs, ys)
        print(f"  alpha {al}: {len(ys)} operator rows, {ys.mean():.3f} positive; clairvoyant commits "
              f"{np.mean([r[f'clair|{al}'] is not None for r in tr]):.3f} of train cases", flush=True)
    mp.write_bytes(pickle.dumps(W["model"]))
    W["jobs"], W["export"] = test, True
    t0 = time.time()
    with config.Pool(a.procs) as p:
        te = p.map(_roll, range(len(test)), chunksize=1)
    print(f"[{a.setting}] test: {len(te)} cases rolled out in {time.time() - t0:.0f} s\n", flush=True)
    tables = [{al: r.pop(f"table|{al}") for al in ALPHAS} for r in te]
    (config.out_dir() / f"op_policy_{tag}_tables.json").write_text(json.dumps(tables))
    (config.out_dir() / f"op_policy_{tag}_cases.json").write_text(json.dumps(te))
    rep = report(te, rule)
    (config.out_dir() / f"op_policy_{tag}.json").write_text(json.dumps({"report": rep, "Q": Q}))


def add_args(ap):
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--setting", choices=("same", "shift"), default="same")
    ap.add_argument("--limit", type=int, default=0, help="only the first N training and test cases, to try things out "
                    "(files get the suffix _tryN)")


def add_args_rank(ap):
    ap.add_argument("--rankings", required=True, help="json {\"<test index>|<alpha>\": [operator ids in order]}; the ids "
                    "are those of op_policy_<setting>_tables.json, written by `cephlink ops train`")
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--setting", choices=("same", "shift"), default="same")


def add_args_list(ap):
    pass


def main_list(a):
    print(f"{'operator':10s} {'cost':6s} what it does")
    for k, o in OPS.items():
        print(f"{k:10s} {'3 / 1' if k == 'doctor' else o['cost']!s:6s} {o['spec']}")
    print("doctor: 3 for the first call on a case, 1 after. A patient question at commit costs 1.")
