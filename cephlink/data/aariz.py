"""Resample every Aariz cephalogram to 0.2 mm per pixel and collect its landmarks in mm.

Output in the data folder: img02/<id>.npy (uint8, rows = image y down, cols = image x toward the face), meta.json with, per
image: split, machine, pixel size, the original size, the senior and junior orthodontists' landmarks in mm (x toward
the face, y down, origin at the top-left corner), and the CVM stage.
Usage: cephlink data prep --raw <folder of the Aariz dataset>   (writes to the --data folder)
"""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from cephlink import config

MM = 0.2
NAMES = {  # Aariz title -> our name
    "Sella": "S", "Nasion": "N", "A-point": "A", "B-point": "B", "Orbitale": "Or", "Porion": "Po",
    "Anterior Nasal Spine": "ANS", "Posterior Nasal Spine": "PNS", "Menton": "Me", "Pogonion": "Pog",
    "Gnathion": "Gn", "Gonion": "Go", "Articulare": "Ar", "Condylion": "Co", "Ramus": "R", "Pronasale": "Pn",
    "Subnasale": "Sn", "Soft Tissue Nasion": "N_s", "Soft Tissue Pogonion": "Pog_s", "Labrale superius": "Ls",
    "Labrale inferius": "Li", "Upper Incisor Tip": "UIT", "Upper Incisor Apex": "UIA", "Lower Incisor Tip": "LIT",
    "Lower Incisor Apex": "LIA", "Upper Molar Cusp Tip": "UMT", "Lower Molar Cusp Tip": "LMT",
    "Upper 2nd PM Cusp Tip": "UPM", "Lower 2nd PM Cusp Tip": "LPM"}
LM = "Annotations/Cephalometric Landmarks"
# The machine table's pixel sizes do not fit four machines' images: with them the median
# S-N distance is 24.4 (Hyperion X5), 29.9 (Smart3D), 44.9 (Veraviewepocs 2D) and 118.2 mm (Rotograph EVO) against
# 72.2 (ART Plus), 73.4 and 70.8 (ProMax). Those images were resized; their pixel size is rescaled so that the median
# S-N matches ART Plus. The other three machines keep the table's value.
FIX = {"Hyperion X5": 72.2 / 24.4, "Smart3D": 72.2 / 29.9, "Veraviewepocs 2D": 72.2 / 44.9, "Rotograph EVO": 72.2 / 118.2}


def points(path, pix):
    d = json.load(open(path))
    return {NAMES[lm["title"]]: [float(lm["value"]["x"]) * pix, float(lm["value"]["y"]) * pix]
            for lm in d["landmarks"] if lm["title"] in NAMES}


def gray(path):
    """8-bit grey image. 16-bit files (two Hyperion X5 images) are stretched between their 0.5 and 99.5 percentiles:
    PIL's convert('L') clips them at 255 and leaves an almost white image."""
    im = Image.open(path)
    if im.mode.startswith("I"):
        a = np.asarray(im, np.float32)
        lo, hi = np.percentile(a, [0.5, 99.5])
        return Image.fromarray(np.clip((a - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)), True
    return im.convert("L"), False


def one(job):
    root, out, split, cid, pix, machine = job
    img = next((root / split / "Cephalograms").glob(cid + ".*"))
    im, was16 = gray(img)
    w, h = im.size
    # The pixel fix is for the resized images of a machine. Hyperion X5 also has full-resolution originals
    # (2112-2118 x 2234), for which the table's pixel size is right; its resized images were each resized
    # differently, so their scale is only right on average (scale_ok False).
    full = machine == "Hyperion X5" and w > 1500
    if not full:
        pix *= FIX.get(machine, 1.0)
    small = im.resize((round(w * pix / MM), round(h * pix / MM)), Image.LANCZOS)
    np.save(out / "img02" / f"{cid}.npy", np.asarray(small, np.uint8))
    rec = {"id": cid, "split": split, "machine": machine, "pix": pix, "size": [w, h], "was16": was16,
           "scale_ok": machine != "Hyperion X5" or full,
           "senior": points(root / split / LM / "Senior Orthodontists" / f"{cid}.json", pix),
           "junior": points(root / split / LM / "Junior Orthodontists" / f"{cid}.json", pix)}
    for who in ("senior", "junior"):  # two images have the upper and lower lip swapped, in both annotations
        p = rec[who]
        if "Ls" in p and "Li" in p and p["Ls"][1] > p["Li"][1]:
            p["Ls"], p["Li"] = p["Li"], p["Ls"]
            rec.setdefault("fixed", []).append(f"{who}: Ls/Li swapped")
    cvm = root / split / "Annotations/CVM Stages" / f"{cid}.json"
    if cvm.exists():
        rec["cvm"] = json.load(open(cvm))["cvm_stage"]["value"]
    return rec


def add_args(ap):
    ap.add_argument("--raw", required=True, help="the Aariz folder holding train/ valid/ test/ and cephalogram_machine_mappings.csv")
    ap.add_argument("--procs", type=int, default=8)


def main(a):
    root, out = Path(a.raw), config.data_dir()
    (out / "img02").mkdir(parents=True, exist_ok=True)
    jobs = []
    for r in csv.DictReader(open(root / "cephalogram_machine_mappings.csv")):
        split = {"Train": "train", "Valid": "valid", "Test": "test"}[r["mode"]]
        jobs.append((root, out, split, r["cephalogram_id"], float(r["pixel_size"]), r["machine"]))
    with config.Pool(a.procs) as p:
        recs = p.map(one, jobs, chunksize=8)
    recs = [r for r in recs if len(r["senior"]) == len(NAMES)]
    (out / "meta.json").write_text(json.dumps(recs))
    sizes = {}
    for r in recs:
        sizes.setdefault(r["machine"], set()).add(tuple(round(s * r["pix"]) for s in r["size"]))
    print(f"{len(recs)} of {len(jobs)} images with all {len(NAMES)} landmarks; 16-bit {sum(r['was16'] for r in recs)}; "
          f"scale only right on average {sum(not r['scale_ok'] for r in recs)}; label fixes "
          f"{[(r['id'], r['fixed']) for r in recs if 'fixed' in r]}")
    for m, s in sizes.items():
        print(f"  {m}: field of view (mm) {sorted(s)[:4]} ... {len(s)} distinct")
