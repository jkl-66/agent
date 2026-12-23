"""Walk one synthetic patient through: words -> measurements -> zoom -> plan -> predicted outcome -> preference.

Synthetic landmarks and placeholder norms only: this shows the control flow, not accuracy.
Usage: cephlink demo preference
"""
import numpy as np

from cephlink.core import elicit, predict
from cephlink.core import synthetic as syn
from cephlink.core.concerns import HYPOTHESES, ground, parse
from cephlink.core.measures import MEASURES


def show(result):
    print(f"  状态: {result['status']}")
    for h in result["hypotheses"]:
        if h["state"] == "unmeasured":
            print(f"    - {h['meaning']}: 缺少点位，无法测量")
            continue
        print(f"    - {h['meaning']}: {h['state']}  得分 {h['score']:+.2f} SD（90% 区间 {h['lo']:+.2f} ~ {h['hi']:+.2f}）")
        for m, value, z in h["evidence"]:
            print(f"        {MEASURES[m].name} = {value:.1f}{MEASURES[m].unit}（{z:+.1f} SD）")
    if "zoom" in result:
        top = "、".join(f"{k}（{share:.0%}）" for k, share in result["zoom"][:3])
        print(f"  需要先精修的点: {top}")
    if "question" in result:
        print(f"  追问病人: {result['question']}")


def walk():
    said = "我觉得我下巴太长了"
    concern = parse(said)[0]
    print(f"病人说: “{said}”  ->  {concern}\n")

    print("病例 A：下颌整体前突 8 mm（合成），点位误差 0.5 mm")
    case = syn.rigid(syn.prognathic(8), seed=1)
    result = ground(concern, case, sigma=0.5)
    show(result)
    hyp = next(h for h in result["hypotheses"] if h["state"] == "yes")
    targets = [m for m, _ in HYPOTHESES[hyp["key"]].evidence]
    dof = hyp["dof"][0]
    aligned = predict.to_patient_frame(case)
    best, good = predict.suggest(aligned, dof, targets)
    print(f"  对应手术自由度: {dof}，几何上可行范围 {good[0]:+.1f} ~ {good[1]:+.1f} mm，最接近常模 {best:+.1f} mm")
    for row in predict.check(aligned, predict.plan_for(dof, best), targets):
        if row["verdict"]:
            lo, mid, hi = row["z_after"]
            print(f"    {MEASURES[row['measure']].name}: {row['z_before']:+.1f} SD -> {mid:+.1f} SD"
                  f"（{lo:+.1f} ~ {hi:+.1f}）  {row['verdict']}")
    rng = np.random.default_rng(0)
    wish = -6.5
    picked = elicit.coarse_to_fine(good[0], good[1], elicit.simulated_patient(wish, 0.5, rng), rounds=4)
    print(f"  模拟病人心里想要 {wish:+.1f} mm；4 次二选一后得到 {picked:+.1f} mm\n")

    print("病例 B：颏部垂直偏长 12 mm（合成）")
    case = syn.long_chin(12)
    print(" 点位误差 2 mm 时:")
    result = ground(concern, case, sigma=2.0)
    show(result)
    refined = {k: 0.3 if k in [n for n, _ in result["zoom"][:3]] else 2.0 for k in case}
    print(" 只精修这 3 个点到 0.3 mm 后:")
    show(ground(concern, case, sigma=refined))
    row = next(r for r in predict.check(case, predict.plan_for("genio_vertical", 12.0), ["chin_height_ratio"])
               if r["measure"] == "chin_height_ratio")
    lo, mid, hi = row["z_after"]
    print(f"  颏部垂直缩短的软组织跟随比例文献差异大，预测 {mid:+.1f} SD（{lo:+.1f} ~ {hi:+.1f}）: {row['verdict']}\n")

    print("病例 C：测量正常，但病人仍说下巴太长")
    show(ground(concern, syn.normal_case(), sigma=0.5))

    err = elicit.compare(rounds=5, jnd=1.0)
    print(f"\n同样问 5 次（2000 个模拟病人）: 逐步缩小 {err['coarse_to_fine']:.2f} mm，"
          f"随机再生成 {err['random_candidates']:.2f} mm")


def add_args(ap):
    pass


def main(a):
    walk()
