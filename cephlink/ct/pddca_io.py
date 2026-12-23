"""Loading PDDCA-Lite. Arrays are indexed (x, y, z) in RAS+ voxel order: +x right, +y anterior, +z superior."""
import gzip
import json

import numpy as np
import SimpleITK as sitk

from cephlink import config

ROOT = config.pddca_dir()
LM = ROOT / "medvision" / "PDDCA" / "Landmarks"
MANDIBLE = 1
NAMES = {"P1": "chin", "P2": "condyle_R", "P3": "condyle_L"}


def cases():
    """Ids of the 33 cases that carry landmark annotations."""
    return sorted(f.name.split(".")[0] for f in LM.glob("*.json.gz"))


def landmarks(cid):
    """{P1..: voxel xyz} from the annotation file alone, without reading the image."""
    raw = json.load(gzip.open(LM / f"{cid}.json.gz", "rt"))
    lm = {}
    for key in ("slice_landmarks_x", "slice_landmarks_y", "slice_landmarks_z"):
        for entry in raw[key]:
            for name, p in entry["landmarks"].items():
                lm.setdefault(name, np.asarray(p, float))
    return lm


def load(cid):
    """(volume in HU, mandible mask or None, {name: voxel xyz}, spacing in mm)."""
    img = sitk.ReadImage(str(ROOT / "Images" / f"{cid}.nii.gz"))
    vol = sitk.GetArrayFromImage(img).transpose(2, 1, 0)
    mask = sitk.GetArrayFromImage(sitk.ReadImage(str(ROOT / "Masks" / f"{cid}.nii.gz"))).transpose(2, 1, 0)
    man = mask == MANDIBLE
    return vol, (man if man.any() else None), landmarks(cid), np.asarray(img.GetSpacing(), float)
