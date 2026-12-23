"""Compile a landmark definition into a JSON landmark program with a language model (text-only requests).

Usage:
  cephlink ct compile NAME --show-prompt           print exactly what would be sent; calls nothing
  cephlink ct compile NAME [--out DIR] [--dev N] [--target MM] [--rounds R] [--variants K]

NAME must be in definitions/landmarks.json. The model is chosen by environment variables (see cephlink/ct/llm.py):
  CEPH_LLM_PROVIDER=openai_compatible CEPH_LLM_BASE_URL=https://api.deepseek.com CEPH_LLM_MODEL=... CEPH_LLM_API_KEY=...
  CEPH_LLM_PROVIDER=anthropic   (credentials from ANTHROPIC_API_KEY)
--dev N      run each attempt on the first N PDDCA development cases (manual mandible masks) and require a point on all
--cases FILE the same development cases from an .npz file (for a machine without the dataset)
--target MM  k-shot: also feed the aggregate error against the PDDCA reference points back until it is below MM
Without --target the result is zero-shot: reference points are used only to print the score, never sent.
Compiled programs go to --out (default programs/compiled/), not to programs/, until someone has reviewed them.
"""
import json
import sys
from pathlib import Path

from cephlink.config import DEFINITIONS, PROGRAMS
from cephlink.ct.compile import SYSTEM, Case, build_prompt, compile_landmark, evaluate, save
from cephlink.ct.llm import LLM, from_env
from cephlink.ct.program import independent_of, load_library

def add_args(ap):
    ap.add_argument("name")
    ap.add_argument("--show-prompt", action="store_true")
    ap.add_argument("--out", default=str(PROGRAMS / "compiled"))
    ap.add_argument("--dev", type=int, default=0)
    ap.add_argument("--cases")
    ap.add_argument("--offer", help="comma-separated existing landmarks the new program may refer to (default: all independent ones)")
    ap.add_argument("--replies", nargs="*", help="files holding the model's replies, one per round, instead of calling an API")
    ap.add_argument("--model-label", help="with --replies: who wrote them, recorded as the program's author")
    ap.add_argument("--target", type=float)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--variants", type=int, default=1)


def main(a):
    spec = json.loads((DEFINITIONS).read_text(encoding="utf-8"))[a.name]
    library = independent_of(load_library(PROGRAMS), a.name)
    if a.offer is not None:
        library = {k: v for k, v in library.items() if k in a.offer.split(",")}
    if a.show_prompt:
        print("=== system ===\n" + SYSTEM + "\n\n=== user ===\n" + build_prompt(a.name, spec["definition"], spec["structures"], library))
        sys.exit()

    cases = []
    if a.cases:
        import numpy as np
        z = np.load(a.cases)
        for i in range(int(z["n"])):
            shape = tuple(z[f"shape{i}"])
            man = np.unpackbits(z[f"mask{i}"])[: int(np.prod(shape))].reshape(shape).astype(bool)
            cases.append(Case({"mandible": man}, z[f"spacing{i}"], z[f"{spec['pddca']}_{i}"]))
    elif a.dev:
        from pddca_io import cases as pddca_cases, load
        for cid in pddca_cases()[: a.dev]:
            _, man, lm, sp = load(cid)
            cases.append(Case({"mandible": man}, sp, lm[spec["pddca"]]))
    if a.replies is not None:
        # Replies obtained outside this script (e.g. from an assistant session), one file per round.
        replies = [Path(f).read_text(encoding="utf-8") for f in a.replies]

        def scripted(system, user):
            if not replies:
                pending = Path(a.out) / f"{a.name}_pending.txt"
                pending.parent.mkdir(parents=True, exist_ok=True)
                pending.write_text("=== system ===\n" + system + "\n\n=== user ===\n" + user, encoding="utf-8")
                sys.exit(f"need one more reply; the request is in {pending}")
            return replies.pop(0)

        llm = LLM(scripted, a.model_label or "manual")
    else:
        llm = from_env(PROGRAMS / "_llm")
    sent_cases = [Case(c.structures, c.spacing, c.target if a.target is not None else None) for c in cases]
    for v in range(1, a.variants + 1):
        res = compile_landmark(a.name, spec["definition"], llm, spec["structures"], library, sent_cases,
                               a.rounds, a.target, variant=v if v > 1 else None)
        for i, att in enumerate(res.attempts, 1):
            print(f"variant {v} attempt {i}: {'ok' if not att['problems'] else att['problems']}")
        if res.program is None:
            print(f"variant {v}: no valid program")
            continue
        score = evaluate(res.program, cases, library) if cases else None
        path = save(res.program, a.out, llm.model, "k-shot" if a.target is not None else "zero-shot", score,
                    suffix=f"_v{v}" if a.variants > 1 else "")
        print(f"variant {v}: saved {path}  dev score {score}")
    print("requests sent to the model:", llm.calls, "(audit log: programs/_llm/audit.jsonl)")
