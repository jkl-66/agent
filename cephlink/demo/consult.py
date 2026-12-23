"""A whole consultation on a synthetic patient, then the edits figure D is about.

Usage: cephlink demo consult
Synthetic landmarks only (cephlink/core/synthetic.py); tools, patient and clinician are simulated (cephlink/core/simulate.py).
"""
import numpy as np

from cephlink.core import synthetic as syn
from cephlink.core.consult import Action, Consultation
from cephlink.core.harness import OUTCOME_ZH
from cephlink.core.simulate import SimulatedSite


def show(c, since):
    """Log lines after position `since`, without the routine ones."""
    for state, kind, text in c.h.log[since:]:
        if kind == "decide" and text.startswith(("measure:", "hyp:")):
            continue
        print(f"  [{state:3d}] {kind:8s} {text}")
    return len(c.h.log)


def outcomes(c, keys):
    out = c.evaluate()
    for k in keys:
        o = out.get(k)
        if o is None:
            print(f"  {k:32s} （结论变了，这一项已不再需要）")
            continue
        print(f"  {k:32s} {o.claim.decision:34s} {OUTCOME_ZH[o.outcome]}  {o.reason}")


def add_args(ap):
    pass


def main(a):
    truth = syn.rigid(syn.deviated(5, syn.long_chin(12)), seed=1)
    rng = np.random.default_rng(0)
    detected = {k: v + rng.normal(0, 0.8, 3) for k, v in truth.items()}  # program output, about 1.4 mm off
    c = Consultation(detected, 2.0)  # 2 mm radius: a placeholder for the conformal bound of each landmark
    site = SimulatedSite(truth, target={"genio_vertical": 7.0, "genio_lateral": -4.0})
    mark = len(c.h.log)

    print("== 1. 病人：我觉得下巴太长了，而且下巴歪")
    c.say("我觉得下巴太长了，而且下巴歪")
    mark = len(c.h.log) - 1
    print(c.run(site))
    mark = show(c, mark)
    counts, cost = c.cost()
    print(f"  动作：{counts}，加权成本 {cost}")

    print("\n== 2. 病人改目标：颏部只想缩短 4 mm")
    c.set_target("genio_vertical", 4.0, note="病人看过预测后改主意")
    outcomes(c, ["concern:chin_long", "concern:asymmetry", "plan:target:genio_vertical", "plan:chin_height_ratio"])
    print(c.run(site))
    mark = show(c, mark)

    print("\n== 3. 医生改了一个本例结论没用到的点（鼻尖）")
    c.correct_landmark("Prn", truth["Prn"], 0.5, note="顺手修正")
    outcomes(c, ["concern:chin_long", "concern:asymmetry", "plan:side"])
    print(c.h.commit())
    mark = len(c.h.log)

    mean, sd = c.norm("chin_height_ratio")
    print("\n== 4a. 医生把唇颏高比的常模均值调高 0.01")
    c.set_norm("chin_height_ratio", mean + 0.01, sd, note="本地常模，小调整")
    outcomes(c, ["concern:chin_long", "plan:chin_height_ratio"])
    print(c.run(site))
    mark = len(c.h.log)

    print("\n== 4b. 再调到 +0.10：结论可能翻转，整条链从这里重新走")
    c.set_norm("chin_height_ratio", mean + 0.10, sd, note="本地常模，较大调整")
    outcomes(c, ["concern:chin_long", "plan:chin_height_ratio", "plan:basis:genio_vertical"])
    print(c.run(site))
    mark = show(c, mark)

    print("\n== 5. 等病人回答期间，医生改了颏下点：回答按过期状态给出，归档")
    req = c.open(Action("elicit_target", ("concern:asymmetry",), {"dof": "genio_lateral", "lo": -6.0, "hi": 0.0}))
    c.correct_landmark("Me", truth["Me"], 0.5, note="医生复核颏下点")
    print("  采用了吗：", c.deliver(req, -3.0))
    print(c.run(site))
    mark = show(c, mark)

    print("\n== 最终报告")
    print(c.report())
    counts, cost = c.cost()
    print(f"\n全部动作：{counts}，加权成本 {cost}")
