"""`cephlink status`: which steps have written their files, and the first one that has not."""
from cephlink import config

D, O = "data", "out"
STEPS = [
    ("preprocessed images", D, ["meta.json", "img02"], "cephlink data prep --raw <Aariz folder>"),
    ("coarse detector, all machines", D, ["all/coarse.json", "all/coarse_unc.json"], "cephlink tools train --set all --model coarse"),
    ("zoom, all machines", D, ["all/zoom.json", "all/zoom_unc.json"], "cephlink tools train --set all --model zoom"),
    ("shape model, all machines", D, ["all/shape.json"], "cephlink tools shape --set all"),
    ("restart, all machines", D, ["all/zoom_shape.json"], "cephlink tools restart --set all"),
    ("certificate, same distribution", O, ["cert_decision_same_all.json"], "cephlink cert decision --setting same"),
    ("operator order, same distribution", O, ["op_policy_same.json", "op_policy_same_model.pkl"], "cephlink ops train --setting same"),
    ("coarse detector, ART Plus only", D, ["art/coarse.json", "art/coarse_unc.json"], "cephlink tools train --set art --model coarse"),
    ("zoom, ART Plus only", D, ["art/zoom.json", "art/zoom_unc.json"], "cephlink tools train --set art --model zoom"),
    ("shape model, ART Plus only", D, ["art/shape.json"], "cephlink tools shape --set art"),
    ("restart, ART Plus only", D, ["art/zoom_shape.json"], "cephlink tools restart --set art"),
    ("operator order, new machines", O, ["op_policy_shift.json", "op_policy_shift_model.pkl"], "cephlink ops train --setting shift"),
    ("operators + site memory", O, ["op_online.json"], "cephlink ops online"),
]


def main():
    base = {D: config.data_dir(), O: config.out_dir()}
    print(f"data     {base[D]}\noutputs  {base[O]}\n")
    nxt = None
    for name, where, files, cmd in STEPS:
        done = all((base[where] / f).exists() for f in files)
        print(f"  [{'x' if done else ' '}] {name:35s} {cmd}")
        nxt = nxt or (None if done else cmd)
    print(f"\nnext: {nxt}" if nxt else "\nevery main step has run")
