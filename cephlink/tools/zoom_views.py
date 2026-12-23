"""Optional: the zoom's own check: inference only, the trained zoom (cephlink/tools/detector.py) unchanged.

Tracing errors layer by layer shows that the agent's silent errors come with zoomed points outside the
zoom radius, and the zoom's uncertainty is only its heatmap after the start prior has multiplied it. Two checks that
need no labels, the way a clinician looks again:
  views   the same crop rotated by -8, -4, +4, +8 deg about the start point (cut from a larger crop, so no empty
          corners); the covariance of the 5 answers is the zoom's view disagreement (mm^2, image axes)
  again   a second round started from the first answer (crop and prior recentred): where it lands, its heatmap
          spread and covariance, and how far it moved from round 1

  cephlink tools zoom-views --set all|art      -> <set>/zoom_tta.json
"""
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from cephlink.tools.detector import ANGLES, DATA, heat_stats, norm01
from cephlink.tools.nets import CROP, MM, UNet, decode

BIG = 182  # crop cut before the rotation; CROP * sqrt(2) rounded up, so a rotated CROP window stays inside it


def big_crops(img, centers):
    """BIG x BIG crops whose pixel BIG // 2 is each centre (clamped into the image); returns crops and the centre px."""
    h, w = img.shape
    pad = np.pad(img, BIG)
    out, cs = [], []
    for c in centers:
        cx = int(np.clip(round(c[0] / MM), 0, w - 1))
        cy = int(np.clip(round(c[1] / MM), 0, h - 1))
        x0, y0 = cx - BIG // 2 + BIG, cy - BIG // 2 + BIG
        out.append(pad[y0:y0 + BIG, x0:x0 + BIG])
        cs.append((cx, cy))
    return np.stack(out), np.array(cs, float)


def theta(deg, dev):
    """affine_grid matrix: output pixel u (CROP) samples input pixel BIG // 2 + A (u - CROP // 2)."""
    r = np.radians(deg)
    A = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
    s = (CROP - 1) / (BIG - 1)
    t = 2 / (BIG - 1) * (BIG // 2 - A @ np.full(2, CROP // 2 - (CROP - 1) / 2)) - 1
    th = np.concatenate([s * A, t[:, None]], 1)
    return torch.tensor(th, dtype=torch.float32, device=dev), A


@torch.no_grad()
def answer(net, img, starts, deg, prior, dev):
    """Zoom from each start (mm, (x, y)), crop rotated by deg: points (K, 2) mm and the heatmap stats of channel j in
    crop j (in the rotated crop's axes, which only matters for deg != 0)."""
    k = len(starts)
    x, cs = big_crops(img, starts)
    xt = torch.from_numpy(x).float()[:, None].to(dev) / 255.0
    th, A = theta(deg, dev)
    grid = F.affine_grid(th[None].expand(k, 2, 3), (k, 1, CROP, CROP), align_corners=True)
    xr = F.grid_sample(xt, grid, align_corners=True)
    out = []
    for chunk in xr.split(16):
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(net(chunk))
    out = torch.cat(out)
    px = decode(out, prior)
    j = torch.arange(k, device=dev)
    u = px[j, j].cpu().numpy()                          # (K, 2) pixel in the rotated crop
    pts = (cs + (u - CROP // 2) @ A.T) * MM             # back to the image, mm
    stats = None
    if deg == 0:
        p = F.softmax(out.float().flatten(2), -1).view(out.shape) * prior
        p = p / p.flatten(2).sum(-1)[..., None, None]
        stats = heat_stats(p[j, j], px[j, j], MM)
    return pts, stats


def add_args(ap):
    ap.add_argument("--set", choices=("all", "art"), default="all")
    ap.add_argument("--prior-mm", type=float, default=4.0)
    ap.add_argument("--limit", type=int, default=0)


def main(a):
    dev = torch.device("cuda")
    meta = json.loads((DATA / "meta.json").read_text())
    names = list(meta[0]["senior"])
    k = len(names)
    net = UNet(k, (16, 32, 64, 128, 256)).to(dev)
    net.load_state_dict(torch.load(DATA / a.set / "zoom.pt", map_location=dev))
    net.eval()
    coarse = json.loads((DATA / a.set / "coarse.json").read_text())
    zoom = json.loads((DATA / a.set / "zoom.json").read_text())
    yy, xx = torch.meshgrid(torch.arange(CROP, device=dev).float(), torch.arange(CROP, device=dev).float(), indexing="ij")
    s = a.prior_mm / MM
    prior = torch.exp(-((xx - CROP // 2) ** 2 + (yy - CROP // 2) ** 2) / (2 * s * s))
    res, t0, check = {}, time.time(), []
    rows = meta[:a.limit] if a.limit else meta
    for c, r in enumerate(rows):
        i = r["id"]
        img = norm01(np.load(DATA / "img02" / f"{i}.npy"))
        starts = np.array([coarse[i][n] for n in names])
        views = []
        for deg in ANGLES:
            pts, _ = answer(net, img, starts, deg, prior, dev)
            views.append(pts)
        v = np.stack(views)                              # (5, K, 2)
        z1 = np.array([zoom[i][n] for n in names])
        check.append(np.abs(v[0] - z1).max())
        v[0] = z1  # the official answer (fp16 and batch size move the recomputed one by up to ~0.2 mm)
        z2, (conc, spread, cov) = answer(net, img, z1, 0.0, prior, dev)
        res[i] = {n: {"views": v[:, j].tolist(), "tta_cov": np.cov(v[:, j].T, bias=True).tolist(),
                      "z2": z2[j].tolist(), "z2_conc": float(conc[j]), "z2_spread": float(spread[j]),
                      "z2_cov": cov[j].cpu().numpy().tolist(), "moved": float(np.linalg.norm(z2[j] - z1[j]))}
                  for j, n in enumerate(names)}
        if (c + 1) % 100 == 0:
            print(f"{c + 1}/{len(rows)} images, {time.time() - t0:.0f} s; unrotated view vs zoom.json max "
                  f"{max(check):.4f} mm", flush=True)
    print(f"unrotated view reproduces zoom.json: max difference {max(check):.4f} mm over {len(check)} images")
    if not a.limit:
        tmp = DATA / a.set / "zoom_tta.json.tmp"
        tmp.write_text(json.dumps(res))
        tmp.rename(DATA / a.set / "zoom_tta.json")
        print(f"wrote {DATA / a.set / 'zoom_tta.json'}")
