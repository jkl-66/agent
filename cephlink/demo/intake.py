"""How the keyword intake (cephlink.core.concerns.parse) handles complaints it was not written for.

Usage: cephlink demo intake
The phrasings below were made up by us, not collected from patients, and by the same hand that wrote the keyword
table; they only show the kind of failure to expect. Outcomes per phrasing:
  right     exactly the intended concerns
  asked     nothing recognized: the chain asks the patient to pick from the closed list (safe, one more question)
  partial   some of the intended concerns, none that was not meant
  wrong     a concern the patient did not mean
"""
from cephlink.core.concerns import parse

CASES = {
    "chin_long": ["我觉得我下巴太长了", "下巴有点长，显得脸很长", "脸的下半截太长", "下巴往下拖得很长", "我想把下巴缩短一点",
                  "侧面看下巴好长", "下巴比别人长一截", "下庭太长", "脸太长了，尤其是下巴这块", "下巴尖长尖长的"],
    "chin_short": ["下巴太短了", "我没有下巴", "下巴后缩，侧脸不好看", "下巴往后缩", "下巴短短的，像没发育", "想垫下巴",
                   "侧面看下巴缩进去了", "嘴凸，下巴没有", "下庭太短", "下巴小，脸显得圆"],
    "underbite": ["我是地包天", "下牙包着上牙", "下巴往前突", "下巴太突出了", "兜齿，咬东西不方便", "下巴前伸，像月牙脸",
                  "反颌", "侧面看下巴比鼻子还靠前", "下颌前突", "下巴翘得太厉害"],
    "asymmetry": ["我的脸是歪的", "下巴歪向一边", "脸两边不对称", "下巴偏左", "偏颌", "嘴巴和下巴都是歪的", "下巴长得有点歪",
                  "大小脸", "下巴不正", "拍照脸总是斜的"],
    "": ["鼻子太塌", "颧骨太高", "我想变好看一点", "下颌角太宽，脸方", "嘴唇太厚", "脸太大", "牙不齐", "眼睛一大一小"],
    "chin_long+asymmetry": ["下巴又长又歪"],
    "underbite+asymmetry": ["地包天，而且下巴歪"],
    "chin_short+asymmetry": ["下巴后缩，脸也不对称"],
    "chin_long+underbite": ["下巴太长还往前突"],
}


def outcome(want, got):
    if got == want:
        return "right"
    if not got:
        return "asked"
    return "partial" if got < want else "wrong"



def add_args(ap):
    pass


def main(a):
    total = {}
    for key, texts in CASES.items():
        want = set(filter(None, key.split("+")))
        res = [(t, set(parse(t))) for t in texts]
        kinds = [outcome(want, g) for _, g in res]
        for k in kinds:
            total.setdefault("in scope" if want else "out of scope", []).append(k)
        print(f"{key or 'out of scope':22s} " + ", ".join(f"{k} {kinds.count(k)}" for k in dict.fromkeys(kinds)))
        for (t, g), k in zip(res, kinds):
            if k in ("wrong", "partial"):
                print(f"    {k}: 「{t}」 -> {sorted(g)}")
    for scope, kinds in total.items():
        print(f"{scope}: {len(kinds)} phrasings; " + ", ".join(
            f"{k} {kinds.count(k)} ({100 * kinds.count(k) / len(kinds):.0f}%)" for k in ("right", "asked", "partial", "wrong")))
