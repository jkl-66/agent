"""A real 3D zoom tool on PDDCA: re-locate one landmark in a local CT crop, starting from wherever the
coarse tool put it, and report the point with the heatmap's own covariance.

The 3D counterpart of the Aariz zoom (cephlink/tools/detector.py): a small 3D UNet on a 64 mm cube at 1 mm, one heatmap
channel per landmark (chin, condyle_R, condyle_L). Trained by 5-fold cross-validation over the 33 annotated cases,
so every case is zoomed by a model that never saw it. Training starts are the truth plus a jitter (mostly a few mm,
sometimes up to 20 mm) with random rotations and left-right mirroring; the tool never sees the coarse tools' errors.

  cephlink ct zoom prep             resample a 128 mm cube at 1 mm around every annotated landmark
  cephlink ct zoom train --fold K   train fold 0-4 (one GPU each: CUDA_VISIBLE_DEVICES)
  cephlink ct zoom test             zoom from every start, all folds -> outputs/pddca_zoom.json

Starts tested: the landmark programs with the automatic mask (ts) and with the manual mask (gt), the multi-atlas
median (atlas), and the truth moved 10 / 20 mm in a random direction (far10, far20: the zoom's reach).
Coordinates are the volume's (x, y, z) voxel axes times the spacing, in mm (RAS+: x right, y anterior, z up).
"""
import json
import math

import numpy as np

from cephlink import config

OUT = config.out_dir() / "pddca_zoom"  # cubes and model weights
NAMES = ("chin", "condyle_R", "condyle_L")
KEYS = {"P1": "chin", "P2": "condyle_R", "P3": "condyle_L"}
CUBE, CROP = 128, 64  # mm at 1 mm: the stored cube around the truth, the crop the model sees
FOLDS, SIGMA = 5, 1.5
HU_LO, HU_HI = -500.0, 2000.0


def fold_of(cases):
    rng = np.random.default_rng(0)
    order = rng.permutation(len(cases))
    return {cases[i]: int(k % FOLDS) for k, i in enumerate(order)}


def prep():
    from scipy.ndimage import map_coordinates

    import pddca_io as io
    OUT.mkdir(parents=True, exist_ok=True)
    cases = io.cases()
    cubes = np.zeros((len(cases), 3, CUBE, CUBE, CUBE), np.float16)
    meta = {"cases": cases, "spacing": [], "truth_mm": [], "fold": fold_of(cases)}
    g = np.arange(CUBE) - CUBE // 2
    for i, cid in enumerate(cases):
        vol, _, lm, sp = io.load(cid)
        vol = np.clip((vol.astype(np.float32) - HU_LO) / (HU_HI - HU_LO), 0, 1)
        meta["spacing"].append(sp.tolist())
        tm = {}
        for j, (key, name) in enumerate(KEYS.items()):
            c = lm[key] * sp
            tm[name] = c.tolist()
            X, Y, Z = np.meshgrid((c[0] + g) / sp[0], (c[1] + g) / sp[1], (c[2] + g) / sp[2], indexing="ij")
            cubes[i, j] = map_coordinates(vol, [X, Y, Z], order=1, cval=0.0).astype(np.float16)
        meta["truth_mm"].append(tm)
        print(cid, sp.round(2), flush=True)
    np.save(OUT / "cubes.npy", cubes)
    (OUT / "meta.json").write_text(json.dumps(meta))


def model():
    import torch.nn as nn

    def block(a, b):
        return nn.Sequential(nn.Conv3d(a, b, 3, padding=1), nn.InstanceNorm3d(b, affine=True), nn.LeakyReLU(0.01),
                             nn.Conv3d(b, b, 3, padding=1), nn.InstanceNorm3d(b, affine=True), nn.LeakyReLU(0.01))

    class UNet(nn.Module):
        def __init__(self, ch=(16, 32, 64, 128)):
            super().__init__()
            self.down = nn.ModuleList([block(1, ch[0])] + [block(ch[i], ch[i + 1]) for i in range(len(ch) - 1)])
            self.pool = nn.MaxPool3d(2)
            self.up = nn.ModuleList([nn.ConvTranspose3d(ch[i + 1], ch[i], 2, stride=2) for i in range(len(ch) - 1)])
            self.dec = nn.ModuleList([block(2 * ch[i], ch[i]) for i in range(len(ch) - 1)])
            self.head = nn.Conv3d(ch[0], 3, 1)

        def forward(self, x):
            skips = []
            for i, d in enumerate(self.down):
                x = d(x)
                if i < len(self.down) - 1:
                    skips.append(x)
                    x = self.pool(x)
            for i in reversed(range(len(self.up))):
                x = self.dec[i](torch_cat(self.up[i](x), skips[i]))
            return self.head(x)

    return UNet()


def torch_cat(a, b):
    import torch
    return torch.cat([a, b], 1)


def rotation(rng, deg):
    """A random rotation of at most `deg` degrees about a random axis (Rodrigues)."""
    ax = rng.normal(size=3)
    ax /= np.linalg.norm(ax)
    t = math.radians(rng.uniform(-deg, deg))
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


def sample(cubes_t, idx, A, o):
    """Crops of CROP^3 mm at 1 mm: crop point p (mm, centred) is cube point o + A p. cubes_t: (N*3, 1, C, C, C)."""
    import torch
    import torch.nn.functional as F
    dev = cubes_t.device
    p = torch.arange(CROP, device=dev, dtype=torch.float32) - CROP / 2 + 0.5
    P = torch.stack(torch.meshgrid(p, p, p, indexing="ij"), -1).reshape(-1, 3)  # (M, 3) crop mm, x y z
    A = torch.as_tensor(np.asarray(A), dtype=torch.float32, device=dev)
    o = torch.as_tensor(np.asarray(o), dtype=torch.float32, device=dev)
    q = o[:, None, :] + P[None] @ A.transpose(1, 2)  # (B, M, 3) cube mm
    n = (q + CUBE // 2) / (CUBE - 1) * 2 - 1  # cube index -> [-1, 1] (align_corners)
    grid = n[..., [2, 1, 0]].reshape(len(idx), CROP, CROP, CROP, 3)  # grid_sample wants (z, y, x) order -> (W, H, D)
    vol = cubes_t[torch.as_tensor(idx, device=dev)].float()
    return F.grid_sample(vol, grid, align_corners=True, padding_mode="zeros"), P


def train(fold, iters=4000, seed=0, batch=8):
    import torch
    torch.manual_seed(seed * 100 + fold)
    meta = json.loads((OUT / "meta.json").read_text())
    cubes = np.load(OUT / "cubes.npy", mmap_mode="r")
    tr = [i for i, c in enumerate(meta["cases"]) if meta["fold"][c] != fold]
    dev = torch.device("cuda")
    cubes_t = torch.from_numpy(np.ascontiguousarray(cubes[tr])).reshape(-1, 1, CUBE, CUBE, CUBE).to(dev)
    net = model().to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=iters, pct_start=0.05)
    scaler = torch.cuda.amp.GradScaler()
    rng = np.random.default_rng(fold + 1000 * seed)
    for it in range(iters):
        idx, A, o, ch = [], [], [], []
        for _ in range(batch):
            i, j = rng.integers(len(tr)), rng.integers(3)
            R = rotation(rng, 15)
            flip = rng.random() < 0.5
            Ai = R @ Fx if flip else R
            off = rng.normal(0, 3, 3) if rng.random() < 0.7 else rng.uniform(-20, 20, 3)
            idx.append(i * 3 + j)
            A.append(Ai)
            o.append(np.clip(off, -24, 24))
            ch.append(MIRROR[j] if flip else j)  # mirrored condyle_R looks like a condyle_L
        x, P = sample(cubes_t, idx, A, o)
        x = x * float(rng.uniform(0.9, 1.1)) + float(rng.uniform(-0.05, 0.05))
        At, ot = torch.tensor(np.array(A), dtype=torch.float32, device=dev), torch.tensor(np.array(o), dtype=torch.float32, device=dev)
        star = (-ot[:, None, :] @ At)[:, 0]  # truth in crop mm: A^T (-o)
        d2 = ((P[None] - star[:, None]) ** 2).sum(-1)
        target = torch.softmax(-d2 / (2 * SIGMA ** 2), 1)
        with torch.autocast("cuda", dtype=torch.float16):
            out = net(x)
        logit = out.float()[torch.arange(batch), torch.as_tensor(ch, device=dev)].reshape(batch, -1)
        loss = -(target * torch.log_softmax(logit, 1)).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if it % 200 == 0 or it == iters - 1:
            with torch.no_grad():
                pk = P[logit.argmax(1)]
                e = (pk - star).norm(dim=1).mean().item()
            print(f"fold {fold} it {it} loss {loss.item():.3f} argmax err {e:.2f} mm", flush=True)
    torch.save(net.state_dict(), OUT / (f"fold{fold}.pt" if seed == 0 else f"fold{fold}_s{seed}.pt"))


Fx = np.diag([-1.0, 1.0, 1.0])
MIRROR = {0: 0, 1: 2, 2: 1}  # channel of each landmark in a left-right mirrored crop


def readout(prob, P, rad=6.0):
    """Point = probability-weighted mean within `rad` mm of the peak; covariance of the same window (mm^2)."""
    k = int(prob.argmax())
    w = prob * (np.linalg.norm(P - P[k], axis=1) <= rad)
    w = w / w.sum()
    mu = w @ P
    d = P - mu
    cov = (w[:, None] * d).T @ d
    far = float(prob[np.linalg.norm(P - P[k], axis=1) > rad].sum())
    return mu, cov, far, float(prob[k])


def starts(meta):
    """{start kind: [case][landmark] offset of the start from the truth, mm}."""
    cases = meta["cases"]
    out = {}
    for kind, f in (("ts", "pddca_tsmask_kshot2_deepseek-flash.json"), ("gt", "pddca_gtmask_kshot2_deepseek-flash.json"),
                    ("nnlm", "pddca_nnlm_fold0.json")):  # nnlm: nnLandmark fold 0 (8 training cases), 25 held out
        if not (config.out_dir() / f).exists():
            print(f"skipping the starts of {f}: not in {config.out_dir()}")
            continue
        rows = {r["case"]: r for r in json.loads((config.out_dir() / f).read_text())}
        out[kind] = [[(rows[c][n + "_xyz"] if c in rows and rows[c].get(n + "_xyz") is not None else None)
                      for n in NAMES] for c in cases]
    at = json.loads((config.out_dir() / "pddca_atlas.json").read_text())
    out["atlas"] = []
    for i, c in enumerate(cases):
        sp = np.array(meta["spacing"][i])
        row = []
        for n in NAMES:
            ps = [np.array(v[n]) for k, v in at.items() if k.endswith(">" + c) and v.get(n) is not None]
            row.append(None if not ps else (np.median(ps, 0) * sp - np.array(meta["truth_mm"][i][n])).tolist())
        out["atlas"].append(row)
    rng = np.random.default_rng(1)
    for r in (10, 20):
        rows = []
        for _ in cases:
            u = rng.normal(size=(3, 3))
            rows.append((r * u / np.linalg.norm(u, axis=1, keepdims=True)).tolist())
        out[f"far{r}"] = rows
    return out


def test(variant="single"):
    """single: the seed-0 model of the case's fold; tta: plus its left-right mirrored crop; ens: every seed of the
    fold, each with the mirrored crop. Probabilities are averaged in the unmirrored crop."""
    import torch
    meta = json.loads((OUT / "meta.json").read_text())
    cubes = np.load(OUT / "cubes.npy", mmap_mode="r")
    S = starts(meta)
    dev = torch.device("cuda")
    res = {"cases": meta["cases"], "fold": meta["fold"], "spacing": meta["spacing"], "variant": variant, "starts": {}}
    nets = {}
    for f in range(FOLDS):
        files = [OUT / f"fold{f}.pt"] + (sorted(OUT.glob(f"fold{f}_s*.pt")) if variant == "ens" else [])
        nets[f] = []
        for p in files:
            net = model().to(dev)
            net.load_state_dict(torch.load(p, map_location=dev))
            nets[f].append(net.eval())
    mirrors = [False] if variant == "single" else [False, True]
    print(f"variant {variant}: {len(nets[0])} model(s) per fold, mirrored crop {len(mirrors) > 1}", flush=True)
    for kind, rows in S.items():
        out = []
        for i, c in enumerate(meta["cases"]):
            cube = torch.from_numpy(np.ascontiguousarray(cubes[i])).reshape(3, 1, CUBE, CUBE, CUBE).to(dev)
            row = {}
            for j, n in enumerate(NAMES):
                o = rows[i][j]
                if o is None:
                    row[n] = None
                    continue
                probs = []
                with torch.no_grad():
                    for m in mirrors:
                        x, P = sample(cube, [j], [Fx if m else np.eye(3)], [o])
                        for net in nets[meta["fold"][c]]:
                            pr = torch.softmax(net(x).float()[0, MIRROR[j] if m else j].reshape(-1), 0)
                            pr = pr.reshape(CROP, CROP, CROP)
                            probs.append(torch.flip(pr, [0]) if m else pr)  # mirrored crop point p is o + Fx p
                prob = torch.stack(probs).mean(0).reshape(-1).cpu().numpy()
                mu, cov, far, peak = readout(prob, P.cpu().numpy())
                e = np.asarray(o) + mu  # zoom point minus truth, mm
                row[n] = {"start": o, "start_err": float(np.linalg.norm(o)), "err_xyz": e.tolist(),
                          "err": float(np.linalg.norm(e)), "cov": cov.tolist(), "far": far, "peak": peak}
            out.append(row)
        res["starts"][kind] = out
        ok = [r[n] for r in out for n in NAMES if r[n] is not None]
        print(f"{kind:6s} n {len(ok):3d}  start {np.mean([x['start_err'] for x in ok]):5.2f} mm  zoom "
              f"{np.mean([x['err'] for x in ok]):5.2f} mm", flush=True)
    (config.out_dir() / ("pddca_zoom.json" if variant == "single" else f"pddca_zoom_{variant}.json")).write_text(
        json.dumps(res))


def add_args(ap):
    ap.add_argument("step", choices=("prep", "train", "test"))
    ap.add_argument("--fold", type=int, default=0, choices=range(FOLDS), help="train")
    ap.add_argument("--iters", type=int, default=4000, help="train")
    ap.add_argument("--seed", type=int, default=0, help="train")
    ap.add_argument("--variant", choices=("single", "tta", "ens"), default="single", help="test")


def main(a):
    if a.step == "prep":
        prep()
    elif a.step == "train":
        train(a.fold, a.iters, a.seed)
    else:
        test(a.variant)
