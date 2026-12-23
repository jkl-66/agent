"""One case, step by step: the learned operator order next to the rule agent.

For test cases of the same-distribution split (alpha = 5%, Q = S_dec), every step is printed: the operator, the
landmark, its cost, and the best margin over every state `search` can reach afterwards (commit when it is above Q).

  cephlink ops case --id <image id> --complaint chin_long   this image, this complaint
  cephlink ops case --scan 120                              pick two telling cases among 120: one the rule agent leaves
                                                            undecided, one where `restart` repairs a far-off point
  --draw also writes op_case_<k>.png, the points and ellipses on the film (needs matplotlib and the images)
  -> op_case.json: coordinates (mm, film x right, film y down) of every landmark source, radii and traces
"""
import json
import pickle

import numpy as np

from cephlink import config
from cephlink.certificate import decision as C
from cephlink.operators import policy as P
from cephlink.certificate.decision import X

W = {}


def trace(k):
    im, ck, intent = W["jobs"][k]
    g = P.grids(im, ck, intent)
    ops = P.op_list(g)
    q = W["Q"][ck]
    sc = W["model"].predict_proba(P.features(g, ck, q))[:, 1]
    allowed = [[0] for _ in g["order"]]

    def best():
        sub = g["A"][np.ix_(*allowed)]
        kk = int(np.argmax(sub))
        st = np.unravel_index(kk, sub.shape)
        full = tuple(allowed[j][st[j]] for j in range(len(st)))
        lab = g["names"][int(g["code"][full])] if sub.reshape(-1)[kk] > q else None
        choice = {n: g["srcs"][n][full[j]] for j, n in enumerate(g["order"])}
        return float(sub.reshape(-1)[kk]), lab, choice

    m0, lab, ch = best()
    steps = [{"op": "start", "landmark": None, "margin": m0, "label": lab, "state": ch, "cost": 0.0}]
    cost, doc = 0.0, False
    hy = g["hyps"]
    bind = min(hy, key=lambda h: g["share"][h]["_a0"])
    if lab is None:
        for i in np.argsort(-sc, kind="stable"):
            t, n, j, kk = ops[i]
            cost += (3.0 if not doc else 1.0) if t == "doctor" else 1.0
            doc = doc or t == "doctor"
            allowed[j].append(kk)
            m, lab, ch = best()
            steps.append({"op": t, "landmark": n, "score": float(sc[i]), "share": g["share"][bind].get(n, 0.0),
                          "coarse_r": X.rmax(g["rc"][n]), "margin": m, "label": lab, "state": ch, "cost": cost})
            if lab is not None:
                break
    mm = dict(W["m"])
    mm["ell"] = dict(W["m"]["ell"], q=max(q, 1e-9))
    rule = X.run("agent_restart20", im, ck, intent, mm)
    return {"k": k, "id": im["id"], "concern": ck, "intent": intent[ck], "truth": g["tlab"], "Q": q, "bind": bind,
            "hyps": hy, "steps": steps, "rule": {"label": rule["label"], "cost": rule["cost"],
                                                  "moves": [list(x) for x in rule["moves"]]}}


def geometry(im):
    """Every source's point (mm, film x right / y down) and 2x2 ellipse semi-axes for each landmark."""
    cand, R, srcs, truth, rc = C.image_inputs(im, W["m"])
    out = {}
    for n in im["truth"]:
        d = {"truth": [float(im["truth"][n][1]), float(-im["truth"][n][2])]}
        for s, p, r in zip(srcs[n], cand[n], R[n]):
            d[s] = {"p": [float(p[0]), float(-p[1])], "axes": [[float(a[0]), float(-a[1])] for a in r[:2]]}
        out[n] = d
    return out


def render(case, geo, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    img = np.load(config.data_dir() / "img02" / f"{case['id']}.npy")
    used = sorted({s["landmark"] for s in case["steps"] if s["landmark"]} | set(case["steps"][-1]["state"]))
    pts = np.array([geo[n]["coarse"]["p"] for n in used] + [geo[n]["truth"] for n in used])
    lo, hi = pts.min(0) - 25, pts.max(0) + 25
    fig, ax = plt.subplots(figsize=(6, 6 * (hi[1] - lo[1]) / (hi[0] - lo[0])), dpi=170)
    ax.imshow(img, cmap="gray", extent=(0, img.shape[1] * 0.2, img.shape[0] * 0.2, 0))
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(hi[1], lo[1]); ax.axis("off")
    col = {"coarse": "#f97316", "zoom": "#3b82f6", "restart": "#14b8a6", "junior": "#ef4444"}
    th = np.linspace(0, 2 * np.pi, 60)
    final = case["steps"][-1]["state"]
    for n in used:
        for s in ("coarse",) + tuple(x for x in ("zoom", "restart", "junior")
                                     if any(st["landmark"] == n and P.OPS[st["op"]]["src"] == x for st in case["steps"][1:])):
            g = geo[n][s]
            a = np.array(g["axes"])
            ring = np.array(g["p"])[None] + np.cos(th)[:, None] * a[0] + np.sin(th)[:, None] * a[1]
            ax.add_patch(Polygon(ring, closed=True, fill=False, ec=col[s], lw=1.6 if final.get(n) == s else 0.8,
                                 ls="-" if final.get(n) == s else "--"))
            ax.plot(*g["p"], "o", ms=3.5, color=col[s])
        ax.plot(*geo[n]["truth"], "+", ms=7, mew=1.4, color="#22c55e")
        ax.annotate(n, geo[n]["coarse"]["p"], xytext=(5, -5), textcoords="offset points", color="white", fontsize=7)
    for i, st in enumerate(case["steps"][1:], 1):
        n = st["landmark"]
        p = geo[n][P.OPS[st["op"]]["src"]]["p"]
        ax.annotate(str(i), p, xytext=(-11, 6), textcoords="offset points", color="#fde047", fontsize=9, weight="bold")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def show(t):
    print(f"\nimage {t['id']}, complaint {t['concern']}: truth {t['truth']}; Q = {t['Q']:.2f}")
    print("  step  operator  landmark  cost so far  best margin  conclusion")
    for i, s in enumerate(t["steps"]):
        print(f"  {i:4d}  {s['op']:8s}  {s['landmark'] or '-':8s}  {s['cost']:11.0f}  {s['margin']:11.2f}  {s['label'] or '-'}")
    if t["steps"][-1]["label"] is None:
        print("  nothing left to call: undecided, the case goes to the clinician")
    print(f"  rule agent on the same case: {t['rule']['label']}, cost {t['rule']['cost']}")


def main(a):
    C.G["tools"] = "all"
    a.setting = "same"
    m, train, test, Q, rule = P.data(a)
    model = pickle.loads((config.out_dir() / "op_policy_same_model.pkl").read_bytes())["0.05"]
    W.update(m=m, jobs=test, Q=Q["0.05"], model=model)
    P.W.update(m=m)
    if a.id:
        idx = [k for k, (im, ck, _) in enumerate(test) if im["id"] == a.id and a.complaint in (None, ck)]
        if not idx:
            known = sorted({im["id"] for im, _, _ in test})
            raise SystemExit(f"{a.id} is not one of the {len(known)} test images, e.g. {', '.join(known[:3])}")
        with config.Pool(min(a.procs, len(idx))) as p:
            picks = p.map(trace, idx, chunksize=1)
        summ = None
    else:
        idx = list(np.random.default_rng(1).permutation(len(test))[:a.scan])
        with config.Pool(a.procs) as p:
            tr = p.map(trace, idx, chunksize=1)
        right = [t for t in tr if t["steps"][-1]["label"] == t["truth"]]
        pickA = [t for t in right if t["rule"]["label"] in ("undecided", "unfinished") and 2 <= len(t["steps"]) - 1 <= 5]
        pickB = [t for t in right if any(s["op"] == "restart" for s in t["steps"][1:])]
        print(f"scanned {len(tr)}: rule agent undecided but path commits {len(pickA)}, repaired by restart {len(pickB)}")
        picks = []
        for t in sorted(pickA, key=lambda t: len(t["steps"]))[:1] + sorted(pickB, key=lambda t: len(t["steps"]))[:1]:
            if t not in picks:
                picks.append(t)
        summ = {"steps_hist": [len(t["steps"]) - 1 for t in tr if t["steps"][-1]["label"] is not None],
                "undecided_learned": sum(t["steps"][-1]["label"] is None for t in tr),
                "undecided_rule": sum(t["rule"]["label"] in ("undecided", "unfinished") for t in tr), "n": len(tr),
                "op_counts": {}}
        for t in tr:
            for s in t["steps"][1:]:
                key = f"{s['op']}|{s['landmark']}"
                summ["op_counts"][key] = summ["op_counts"].get(key, 0) + 1
    ims = {im["id"]: im for im, _, _ in test}
    for c, t in enumerate(picks):
        show(t)
        t["geo"] = geometry(ims[t["id"]])
        if a.draw:
            path = config.out_dir() / f"op_case_{c}.png"
            render(t, t["geo"], path)
            print(f"  drawn: {path}")
    (config.out_dir() / "op_case.json").write_text(json.dumps({"cases": picks, "summary": summ}, default=float))


def add_args(ap):
    ap.add_argument("--id", default="", help="image id of a test image")
    ap.add_argument("--complaint", choices=P.CKS, help="with --id: only this complaint (default: all three)")
    ap.add_argument("--scan", type=int, default=120, help="without --id: how many cases to look through")
    ap.add_argument("--draw", action="store_true")
    ap.add_argument("--procs", type=int, default=6)
