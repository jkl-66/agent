"""Train the two 2D tools, the coarse detector (all landmarks at once) and the zoom (one landmark in a 25.6 mm crop),
and write their points and uncertainties for every image. Choices aimed at the shift between X-ray machines:

  same field of view  every image is placed at 1 mm per pixel, centred on a 320 mm
                      square canvas, so the skull has the same size whatever the machine and field of view
  same grey range     each image is stretched between its 1st and 99th percentile before either model sees it
  style augmentation  gamma, contrast, brightness, blur and noise during training
  uncertainty out     coarse: 5 views (original and rotated by -8, -4, +4, +8 deg) and the heatmap of the original;
                      zoom: its heatmap under the start prior. Written next to the points as <model>_unc.json:
                      {id: {landmark: {"conc", "spread", "cov", "tta_cov"}}}, mm and mm^2 in image axes (x toward
                      the face, y down): conc = probability within 3 mm of the peak, spread = root mean square
                      distance of the probability from the peak, cov = covariance of the probability within 6 mm of
                      the peak, tta_cov = covariance of the 5 views (coarse only).

  cephlink tools train --set all|art --model coarse|zoom
The zoom trains while the coarse model trains and waits for <set>/coarse.json before its inference.
"""
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from cephlink import config
from cephlink.tools.nets import CROP, MM, UNet, decode, gauss, loss_fn

DATA = config.data_dir()
S, MMC = 320, 1.0          # coarse canvas: 320 x 320 pixels at 1 mm per pixel
ANGLES = (0.0, -8.0, -4.0, 4.0, 8.0)


def norm01(img):
    lo, hi = np.percentile(img, [1, 99])
    return (np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1.0), 0, 1) * 255).astype(np.uint8)  # kept as uint8


def canvas(img):
    """img (0.2 mm per pixel, uint8) -> (S, S) canvas (0-1) at 1 mm per pixel and the offset (mm): canvas = mm + off."""
    t = torch.from_numpy(img).float()[None, None] / 255.0
    h, w = round(img.shape[0] * MM / MMC), round(img.shape[1] * MM / MMC)
    small = F.interpolate(t, size=(h, w), mode="area")[0, 0]
    out = torch.zeros(S, S)
    ox, oy = (S - w) // 2, (S - h) // 2
    xs, ys = max(ox, 0), max(oy, 0)           # where the image lands on the canvas
    xi, yi = max(-ox, 0), max(-oy, 0)         # where the canvas starts in the image
    ww, hh = min(w - xi, S - xs), min(h - yi, S - ys)
    out[ys:ys + hh, xs:xs + ww] = small[yi:yi + hh, xi:xi + ww]
    return out, np.array([ox * MMC, oy * MMC])


def affine(b, dev, gen, rot=10.0, scale=(0.85, 1.15), shift=40.0):
    """Random rotation, scale and shift on an S x S grid: (A, t) with input_pixel = A @ output_pixel + t."""
    ang = (torch.rand(b, device=dev, generator=gen) - 0.5) * np.radians(2 * rot)
    sc = scale[0] + (scale[1] - scale[0]) * torch.rand(b, device=dev, generator=gen)
    sh = (torch.rand(b, 2, device=dev, generator=gen) - 0.5) * 2 * shift
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    A = torch.stack([torch.stack([cos, -sin], -1), torch.stack([sin, cos], -1)], -2)
    c = torch.full((2,), (S - 1) / 2, device=dev)
    t = c - (A @ (c + sh)[..., None])[..., 0]
    return A, t


def warp(x, A, t):
    """Sample x (B, 1, S, S) at input = A @ output + t (pixels)."""
    s = 2 / (S - 1)
    tn = (A @ torch.ones(2, device=x.device)[None, :, None])[..., 0] + s * t - 1
    grid = F.affine_grid(torch.cat([A, tn[..., None]], -1), x.shape, align_corners=True)
    return F.grid_sample(x, grid, align_corners=True, padding_mode="zeros")


def style(x, gen):
    """Grey-level augmentation of a batch (B, 1, h, w) in 0-1: gamma, contrast, brightness, blur, noise."""
    b, dev = x.shape[0], x.device
    r = lambda *s: torch.rand(*s, device=dev, generator=gen)  # noqa: E731
    x = x.clamp(0, 1) ** torch.exp((r(b, 1, 1, 1) - 0.5) * 1.2)
    m = x.mean((2, 3), keepdim=True)
    x = (x - m) * (0.7 + 0.6 * r(b, 1, 1, 1)) + m + (r(b, 1, 1, 1) - 0.5) * 0.2
    blur = r(b) < 0.3
    if blur.any():
        sig = 0.5 + r(1).item()
        k = torch.exp(-torch.arange(-3, 4, device=dev).float() ** 2 / (2 * sig * sig))
        k = k / k.sum()
        y = F.conv2d(x[blur], k.view(1, 1, 1, 7), padding=(0, 3))
        x[blur] = F.conv2d(y, k.view(1, 1, 7, 1), padding=(3, 0))
    x = x + torch.randn(x.shape, device=dev, generator=gen) * (0.04 * r(b, 1, 1, 1))
    return x.clamp(0, 1)


@torch.no_grad()
def heat_stats(p, peak, mmpp):
    """p (K, h, w) probabilities, peak (K, 2) pixel (x, y) -> conc, spread (mm), cov (K, 2, 2) mm^2 within 6 mm."""
    k, h, w = p.shape
    dev = p.device
    ys = torch.arange(h, device=dev).float().view(1, h, 1)
    xs = torch.arange(w, device=dev).float().view(1, 1, w)
    dx = (xs - peak[:, 0, None, None]) * mmpp
    dy = (ys - peak[:, 1, None, None]) * mmpp
    d2 = dx ** 2 + dy ** 2
    conc = (p * (d2 <= 9)).flatten(1).sum(-1)
    spread = (p * d2).flatten(1).sum(-1).sqrt()
    win = (d2 <= 36).float() * p
    win = win / win.flatten(1).sum(-1).clamp_min(1e-12)[:, None, None]
    mx, my = (win * dx).flatten(1).sum(-1), (win * dy).flatten(1).sum(-1)
    cxx = (win * dx * dx).flatten(1).sum(-1) - mx * mx
    cyy = (win * dy * dy).flatten(1).sum(-1) - my * my
    cxy = (win * dx * dy).flatten(1).sum(-1) - mx * my
    cov = torch.stack([torch.stack([cxx, cxy], -1), torch.stack([cxy, cyy], -1)], -2)
    return conc, spread, cov


def crops(img, centers):
    """CROP x CROP crops around centers (mm, (x, y)), each centre first clamped into the image (a coarse point can
    land outside it on a new machine); returns the stack and each crop's corner in mm."""
    out, corners = [], []
    big = np.pad(img, CROP)
    h, w = img.shape
    for c in centers:
        cx = int(np.clip(round(c[0] / MM), 0, w - 1))
        cy = int(np.clip(round(c[1] / MM), 0, h - 1))
        x0, y0 = cx - CROP // 2, cy - CROP // 2
        out.append(big[y0 + CROP:y0 + 2 * CROP, x0 + CROP:x0 + 2 * CROP])
        corners.append((x0 * MM, y0 * MM))
    return np.stack(out), np.array(corners)


def load(names):
    meta = json.loads((DATA / "meta.json").read_text())
    imgs = {r["id"]: norm01(np.load(DATA / "img02" / f"{r['id']}.npy")) for r in meta}
    pts = {r["id"]: np.array([r["senior"][n] for n in names], float) for r in meta}
    return meta, imgs, pts


def train_ids(meta, set_):
    return [r["id"] for r in meta if r["split"] == "train" and (set_ == "all" or r["machine"] == "ART Plus")]


def train_coarse(a, names, meta, imgs, pts, dev):
    ids = train_ids(meta, a.set)
    cv = [canvas(imgs[i]) for i in ids]
    xs = (torch.stack([c for c, _ in cv])[:, None] * 255).to(torch.uint8)  # CPU
    ps = torch.tensor(np.stack([pts[i] / MMC + off / MMC for i, (_, off) in zip(ids, cv)]), dtype=torch.float32)
    net = UNet(len(names), (12, 24, 48, 96, 192)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=a.steps, pct_start=0.1)
    scaler = torch.cuda.amp.GradScaler()
    gen = torch.Generator(device=dev).manual_seed(0)
    t0 = time.time()
    for step in range(a.steps):
        idx = torch.randint(len(ids), (a.batch,), device=dev, generator=gen).cpu()
        A, t = affine(a.batch, dev, gen)
        x = style(warp(xs[idx].to(dev).float() / 255.0, A, t), gen)
        p = (ps[idx].to(dev) - t[:, None]) @ torch.linalg.inv(A).transpose(1, 2)
        mask = ((p >= 0) & (p < S)).all(-1).float()
        with torch.autocast("cuda", dtype=torch.float16):
            out = net(x)
        loss = loss_fn(out, gauss((S, S), p, 1.5, dev), mask)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % 500 == 0:
            print(f"step {step} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
    net.eval()
    rots = []
    for d in ANGLES:
        r = np.radians(d)
        A = torch.tensor([[[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]]], dtype=torch.float32, device=dev)
        c = torch.full((2,), (S - 1) / 2, device=dev)
        rots.append((A, c - A[0] @ c))
    res, unc = {}, {}
    with torch.no_grad():
        for r in meta:
            i = r["id"]
            x, off = canvas(imgs[i])
            x = x[None, None].to(dev)
            views = []
            for k, (A, t) in enumerate(rots):
                with torch.autocast("cuda", dtype=torch.float16):
                    out = net(warp(x, A, t[None]) if k else x)
                px = decode(out)[0]
                views.append(((px @ A[0].T) + t).cpu().numpy() * MMC - off)
                if k == 0:
                    p = F.softmax(out.float().flatten(2), -1).view(1, -1, S, S)[0]
                    conc, spread, cov = heat_stats(p, px, MMC)
            v = np.stack(views)
            res[i] = {n: v[0, j].tolist() for j, n in enumerate(names)}
            unc[i] = {n: {"conc": float(conc[j]), "spread": float(spread[j]), "cov": cov[j].cpu().numpy().tolist(),
                          "tta_cov": np.cov(v[:, j].T, bias=True).tolist()} for j, n in enumerate(names)}
    return net, res, unc


def train_zoom(a, names, meta, imgs, pts, dev):
    ids = train_ids(meta, a.set)
    k = len(names)
    net = UNet(k, (16, 32, 64, 128, 256)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=a.steps, pct_start=0.1)
    scaler = torch.cuda.amp.GradScaler()
    gen = torch.Generator(device=dev).manual_seed(0)
    rng = np.random.default_rng(0)
    t0 = time.time()
    for step in range(a.steps):
        batch, tgt = [], []
        for _ in range(a.batch):
            i = ids[rng.integers(len(ids))]
            c = pts[i][rng.integers(k)] + np.clip(rng.normal(0, 2.0, 2), -8, 8)
            x, corner = crops(imgs[i], [c])
            batch.append(x[0])
            tgt.append((pts[i] - corner[0]) / MM)
        x = style(torch.from_numpy(np.stack(batch)).float()[:, None].to(dev) / 255.0, gen)
        p = torch.tensor(np.stack(tgt), dtype=torch.float32, device=dev)
        mask = ((p[..., 0] >= 2) & (p[..., 0] < CROP - 2) & (p[..., 1] >= 2) & (p[..., 1] < CROP - 2)).float()
        with torch.autocast("cuda", dtype=torch.float16):
            out = net(x)
        loss = loss_fn(out, gauss((CROP, CROP), p, 2.0, dev), mask)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % 500 == 0:
            print(f"step {step} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
    net.eval()
    cfile = DATA / a.set / "coarse.json"
    while not cfile.exists():  # the coarse model of this set trains on another GPU
        time.sleep(30)
    coarse = json.loads(cfile.read_text())
    yy, xx = torch.meshgrid(torch.arange(CROP, device=dev).float(), torch.arange(CROP, device=dev).float(), indexing="ij")
    s = a.prior_mm / MM
    prior = torch.exp(-((xx - CROP // 2) ** 2 + (yy - CROP // 2) ** 2) / (2 * s * s))
    res, unc = {}, {}
    with torch.no_grad():
        for r in meta:
            i = r["id"]
            starts = np.array([coarse[i][n] for n in names])
            x, corners = crops(imgs[i], starts)
            xt = torch.from_numpy(x).float()[:, None].to(dev) / 255.0
            out = []
            for chunk in xt.split(8):
                with torch.autocast("cuda", dtype=torch.float16):
                    out.append(net(chunk))
            out = torch.cat(out)
            px = decode(out, prior).cpu().numpy()
            p = F.softmax(out.float().flatten(2), -1).view(out.shape) * prior
            p = p / p.flatten(2).sum(-1)[..., None, None]
            j = torch.arange(k, device=dev)
            pj = p[j, j]                                        # crop j, channel j
            conc, spread, cov = heat_stats(pj, torch.from_numpy(px[np.arange(k), np.arange(k)]).to(dev), MM)
            res[i] = {n: (px[j, j] * MM + corners[j]).tolist() for j, n in enumerate(names)}
            unc[i] = {n: {"conc": float(conc[j]), "spread": float(spread[j]), "cov": cov[j].cpu().numpy().tolist()}
                      for j, n in enumerate(names)}
    return net, res, unc


def report(meta, names, pts, pred, label):
    for split in ("valid", "test"):
        for grp in ("ART Plus", "other"):
            rs = [r for r in meta if r["split"] == split and ((r["machine"] == "ART Plus") == (grp == "ART Plus"))]
            e = np.array([[np.linalg.norm(np.array(pred[r["id"]][n]) - pts[r["id"]][k]) for k, n in enumerate(names)]
                          for r in rs])
            print(f"{label} {split} {grp:8s} n={len(rs):3d}  MRE {e.mean():.2f} mm  median {np.median(e):.2f}  "
                  f"SDR@2mm {100 * np.mean(e <= 2):.1f}%  SDR@4mm {100 * np.mean(e <= 4):.1f}%", flush=True)


def add_args(ap):
    ap.add_argument("--set", choices=("all", "art"), default="all")
    ap.add_argument("--model", choices=("coarse", "zoom"), default="coarse")
    ap.add_argument("--steps", type=int, default=7000)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--prior-mm", type=float, default=4.0)


def main(a):
    dev = torch.device("cuda")
    torch.manual_seed(0)
    names = list(json.loads((DATA / "meta.json").read_text())[0]["senior"])
    meta, imgs, pts = load(names)
    d = DATA / a.set
    d.mkdir(exist_ok=True)
    fn = train_coarse if a.model == "coarse" else train_zoom
    net, res, unc = fn(a, names, meta, imgs, pts, dev)
    torch.save(net.state_dict(), d / f"{a.model}.pt")
    (d / f"{a.model}_unc.json").write_text(json.dumps(unc))
    tmp = d / f"{a.model}.json.tmp"
    tmp.write_text(json.dumps(res))
    tmp.rename(d / f"{a.model}.json")  # last: the zoom waits for this file
    report(meta, names, pts, res, a.model)
