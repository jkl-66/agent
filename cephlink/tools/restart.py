"""Zoom restarted where the anatomy says the point should be. Inference only: the v2 zoom
(cephlink/tools/detector.py) started from the robust shape-model prediction of each landmark (cephlink/tools/shape_model.py)
instead of the coarse point. For a coarse point tens of mm off (mostly N_s on new machines) the zoom from the coarse
start cannot reach the true point (crop 25.6 mm, trained from starts within 8 mm); the shape prediction is within 8 mm
of it for 79% of those points.

  cephlink tools restart --set all|art     -> <set>/zoom_shape.json {id: {landmark: {"p", "start",
                                                          "conc", "spread", "cov"}}}
"""
import json
import time

import numpy as np
import torch

from cephlink.tools.detector import DATA, norm01
from cephlink.tools.nets import CROP, MM, UNet
from cephlink.tools.zoom_views import answer


def add_args(ap):
    ap.add_argument("--set", choices=("all", "art"), default="all")
    ap.add_argument("--prior-mm", type=float, default=4.0)


def main(a):
    dev = torch.device("cuda")
    meta = json.loads((DATA / "meta.json").read_text())
    names = list(meta[0]["senior"])
    net = UNet(len(names), (16, 32, 64, 128, 256)).to(dev)
    net.load_state_dict(torch.load(DATA / a.set / "zoom.pt", map_location=dev))
    net.eval()
    shape = json.loads((DATA / a.set / "shape.json").read_text())
    yy, xx = torch.meshgrid(torch.arange(CROP, device=dev).float(), torch.arange(CROP, device=dev).float(), indexing="ij")
    s = a.prior_mm / MM
    prior = torch.exp(-((xx - CROP // 2) ** 2 + (yy - CROP // 2) ** 2) / (2 * s * s))
    res, t0 = {}, time.time()
    for c, r in enumerate(meta):
        i = r["id"]
        img = norm01(np.load(DATA / "img02" / f"{i}.npy"))
        starts = np.array([shape[i][n]["pred"] for n in names])
        pts, (conc, spread, cov) = answer(net, img, starts, 0.0, prior, dev)
        res[i] = {n: {"p": pts[j].tolist(), "start": starts[j].tolist(), "conc": float(conc[j]),
                      "spread": float(spread[j]), "cov": cov[j].cpu().numpy().tolist()} for j, n in enumerate(names)}
        if (c + 1) % 200 == 0:
            print(f"{c + 1}/{len(meta)} images, {time.time() - t0:.0f} s", flush=True)
    tmp = DATA / a.set / "zoom_shape.json.tmp"
    tmp.write_text(json.dumps(res))
    tmp.rename(DATA / a.set / "zoom_shape.json")
    print(f"wrote {DATA / a.set / 'zoom_shape.json'}")
