"""Anatomical consistency check: does each detected landmark sit where the other 28 say it should?

The way a clinician traces a film: a point is suspect when it does not fit the outline the others draw, whatever the
detector's own confidence. A deterministic tool:
  shape model   generalized Procrustes + PCA (95% of the variance) of the senior landmarks of the training images of
                the tool set (all machines, or ART Plus only for the shift experiment)
  robust fit    the model (similarity transform + mode weights, ridge on the modes) fitted to the 29 detected points
                by iteratively reweighted least squares (Tukey weights), so an outlier gets weight ~0 and keeps its
                residual; residual e_n = detected - model point (mm, image axes), z_n = |e_n| / sigma_n, sigma_n =
                the RMS residual of the same fit on the senior points of the validation images (shape alone)
Writes <set>/shape.json {id: {landmark: {"pred": [x, y], "res": [dx, dy], "z": z}}} for the coarse points, and
reports how well z finds coarse errors > 2 / 4 mm against the heatmap spread and the view disagreement.

  cephlink tools shape --set all|art
"""
import json

import numpy as np

from cephlink import config

DATA = config.data_dir()


def auroc(y, s):
    y, s = np.asarray(y, bool), np.asarray(s, float)
    r = np.argsort(np.argsort(s)) + 1.0
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def to_c(p):
    return p[:, 0] + 1j * p[:, 1]


def align(src, dst, w=None):
    """Complex a, t with a * src + t ~ dst (weighted least squares)."""
    w = np.ones(len(src)) if w is None else w
    cs, cd = (w * src).sum() / w.sum(), (w * dst).sum() / w.sum()
    a = (w * np.conj(src - cs) * (dst - cd)).sum() / (w * np.abs(src - cs) ** 2).sum()
    return a, cd - a * cs


class Shape:
    def __init__(self, shapes, var=0.95):
        z = np.array([to_c(s) for s in shapes])
        z = z - z.mean(1, keepdims=True)
        z = z / np.linalg.norm(z, axis=1, keepdims=True)
        m = z[0]
        for _ in range(10):
            al = np.array([align(s, m)[0] * s for s in z])
            m = al.mean(0)
            m = (m - m.mean()) / np.linalg.norm(m - m.mean())
        al = np.array([(lambda a, t: a * s + t)(*align(s, m)) for s in z])
        X = np.concatenate([al.real, al.imag], 1)          # (N, 2K)
        self.mean = np.concatenate([m.real, m.imag])
        u, sv, vt = np.linalg.svd(X - self.mean, full_matrices=False)
        lam = sv ** 2 / (len(X) - 1)
        k = int(np.searchsorted(np.cumsum(lam) / lam.sum(), var) + 1)
        self.phi, self.lam, self.k = vt[:k].T, lam[:k], k
        res = (X - self.mean) - (X - self.mean) @ self.phi @ self.phi.T
        self.tau = float((res ** 2).mean())                   # unexplained variance per coordinate, model units
        self.K = len(m)

    def fit(self, p, iters=20, c=3.0, sigma=None):
        """Robust fit to points p (K, 2) mm -> model points (K, 2) mm and weights."""
        K = self.K
        zp = to_c(p)
        w = np.ones(K)
        b = np.zeros(self.k)
        sig = np.ones(K) if sigma is None else sigma
        for _ in range(iters):
            x = self.mean + self.phi @ b
            zx = x[:K] + 1j * x[K:]
            a, t = align(zx, zp, w)
            y = (zp - t) / a                                  # the points in model space
            yv = np.concatenate([y.real, y.imag]) - self.mean
            W = np.concatenate([w, w])
            A = self.phi.T @ (W[:, None] * self.phi) + np.diag(self.tau / self.lam)
            b = np.linalg.solve(A, self.phi.T @ (W * yv))
            x = self.mean + self.phi @ b
            model = a * (x[:K] + 1j * x[K:]) + t
            r = np.abs(zp - model) / sig
            s = np.median(r) / 0.6745 + 1e-9
            u = r / (c * s)
            w = np.where(u < 1, (1 - u ** 2) ** 2, 0.0) + 1e-6
        return np.stack([model.real, model.imag], 1), w


def add_args(ap):
    ap.add_argument("--set", choices=("all", "art"), default="all")


def main(a):
    meta = json.loads((DATA / "meta.json").read_text())
    names = list(meta[0]["senior"])
    S = {r["id"]: np.array([r["senior"][n] for n in names], float) for r in meta}
    train = [r for r in meta if r["split"] == "train" and (a.set == "all" or r["machine"] == "ART Plus")]
    val = [r for r in meta if r["split"] == "valid" and (a.set == "all" or r["machine"] == "ART Plus")]
    sm = Shape([S[r["id"]] for r in train])
    # sigma_n: residual of the same robust fit on the senior points of the validation images (shape alone)
    rv = np.array([np.linalg.norm(S[r["id"]] - sm.fit(S[r["id"]])[0], axis=1) for r in val])
    sigma = np.sqrt((rv ** 2).mean(0))
    print(f"[{a.set}] shape model from {len(train)} training images: {sm.k} modes; residual of the senior points "
          f"on {len(val)} validation images: median sigma {np.median(sigma):.2f} mm (min {sigma.min():.2f} "
          f"{names[int(sigma.argmin())]}, max {sigma.max():.2f} {names[int(sigma.argmax())]})")
    co = json.loads((DATA / a.set / "coarse.json").read_text())
    cu = json.loads((DATA / a.set / "coarse_unc.json").read_text())
    out = {}
    for r in meta:
        i = r["id"]
        p = np.array([co[i][n] for n in names], float)
        model, w = sm.fit(p, sigma=sigma)
        e = p - model
        out[i] = {n: {"pred": model[j].tolist(), "res": e[j].tolist(), "z": float(np.linalg.norm(e[j]) / sigma[j])}
                  for j, n in enumerate(names)}
    (DATA / a.set / "shape.json").write_text(json.dumps(out))
    used = ["A", "ANS", "B", "LIT", "Me", "N", "N_s", "Or", "Po", "Pog_s", "S", "Sn", "UIT"]
    groups = [("test, all machines", lambda r: r["split"] == "test")] if a.set == "all" else \
        [("ART Plus test", lambda r: r["machine"] == "ART Plus" and r["split"] == "test"),
         ("6 new machines", lambda r: r["machine"] != "ART Plus")]
    for lab, f in groups:
        rs = [r for r in meta if f(r)]
        for sel, nm in ((names, "29 landmarks"), (used, "13 read")):
            err = np.array([[np.linalg.norm(np.array(co[r["id"]][n]) - S[r["id"]][names.index(n)]) for n in sel]
                            for r in rs]).ravel()
            z = np.array([[out[r["id"]][n]["z"] for n in sel] for r in rs]).ravel()
            sp = np.array([[cu[r["id"]][n]["spread"] for n in sel] for r in rs]).ravel()
            tt = np.array([[np.sqrt(np.trace(cu[r["id"]][n]["tta_cov"])) for n in sel] for r in rs]).ravel()
            rk = lambda v: np.argsort(np.argsort(v)) / len(v)  # noqa: E731
            combo = np.maximum(rk(z), rk(sp))
            line = f"  {lab:20s} {nm:12s}"
            for thr in (2, 4, 10):
                y = err > thr
                if 0 < y.sum() < len(y):
                    line += (f" | >{thr} mm ({100 * y.mean():.1f}%): shape {auroc(y, z):.3f}, spread {auroc(y, sp):.3f}, "
                             f"views {auroc(y, tt):.3f}, max(shape, spread) {auroc(y, combo):.3f}")
            print(line)
        # gross errors the heatmap does not flag: share caught by the shape check
        err = np.array([[np.linalg.norm(np.array(co[r["id"]][n]) - S[r["id"]][names.index(n)]) for n in used]
                        for r in rs]).ravel()
        z = np.array([[out[r["id"]][n]["z"] for n in used] for r in rs]).ravel()
        sp = np.array([[cu[r["id"]][n]["spread"] for n in used] for r in rs]).ravel()
        g = err > 10
        quiet = g & (sp < np.quantile(sp, 0.8))
        print(f"  {lab:20s} errors > 10 mm on the 13 read: {g.sum()}; with a heatmap spread below its 80th percentile: "
              f"{quiet.sum()}, of them shape z > 3: {(quiet & (z > 3)).sum()}; false flags (z > 3, error < 2 mm): "
              f"{100 * np.mean(z[err < 2] > 3):.1f}% of good points")
