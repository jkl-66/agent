"""The `cephlink` command: `cephlink <group> <step> [options]`. Every step is one module with add_args and main."""
import argparse
import ast
import importlib
import os
import sys

GROUPS = {
    "demo": ("walk-throughs on synthetic patients, no data needed", {
        "consult": ("demo.consult", "a whole consultation: complaint, measurements, tools, plan, later edits"),
        "preference": ("demo.preference", "from the patient's words to a plan by pairwise choices"),
        "intake": ("demo.intake", "how the keyword intake handles 80 phrasings")}),
    "sim": ("simulated cases, no data needed", {
        "policies": ("sim.policies", "compare checking policies on simulated cases")}),
    "data": ("the dataset", {
        "prep": ("data.aariz", "Aariz -> 0.2 mm/pixel images and landmarks in mm")}),
    "tools": ("train and run the image tools", {
        "train": ("tools.detector", "train the coarse detector or the zoom (GPU)"),
        "shape": ("tools.shape_model", "fit the shape model, predict each landmark from the others"),
        "restart": ("tools.restart", "zoom again from the shape model's prediction (GPU)"),
        "zoom-views": ("tools.zoom_views", "optional: the zoom's agreement over rotated views (GPU)")}),
    "agent": ("the rule agent", {
        "eval": ("agent.evaluate", "the rule agent and its ablations on Aariz")}),
    "cert": ("the decision certificate", {
        "decision": ("certificate.decision", "S_dec and its quantile Q; everything below reads this"),
        "oracle": ("certificate.oracle", "the best any controller could do under the certificate"),
        "online": ("certificate.online", "site memory: Q corrected along the stream of new machines"),
        "path": ("certificate.path", "tighter score for one known controller"),
        "shape": ("certificate.shape", "learned radius shape"),
        "ablate": ("certificate.ablate", "which tools make wrong states reachable")}),
    "ops": ("operators and the order to call them in", {
        "list": ("operators.policy:list", "print the operators"),
        "train": ("operators.policy", "learn the order, compare it with the other policies"),
        "case": ("operators.case", "one case, step by step"),
        "rank": ("operators.policy:rank", "evaluate an order written by something else, e.g. an LLM"),
        "online": ("operators.online", "operators + site memory on new machines"),
        "rl": ("operators.rl", "closed-loop policy by fitted Q-iteration"),
        "rl-diagnose": ("operators.rl_eval", "is that policy weak at ordering or at stopping?")}),
    "ct": ("3D CT (PDDCA)", {
        "compile": ("ct.compile_cli", "landmark definition -> landmark program, with a language model (text only)"),
        "eval": ("ct.evaluate", "run the landmark programs on mandible masks"),
        "conformal": ("ct.conformal", "conformal radius of each program"),
        "atlas": ("ct.atlas", "atlas-registration baseline"),
        "zoom": ("ct.zoom", "3D zoom: prep / train / test")}),
}
EXTRA = {"torch": "tools", "PIL": "tools", "SimpleITK": "ct", "ants": "ct", "pandas": "ct", "scipy": "ct",
         "sklearn": "ops", "matplotlib": "ops"}


def usage(only=None):
    print("usage: cephlink [--data DIR] [--out-dir DIR] <group> <step> [options]\n")
    if only is None:
        print("  status        which steps have run, and the next command")
    for g, (text, steps) in GROUPS.items():
        if only in (None, g):
            print(f"\n  {g}: {text}")
            for c, (_, h) in steps.items():
                print(f"    {g + ' ' + c:18s} {h}")
    print("\noptions of a step:  cephlink <group> <step> --help")
    print("folders:            --data (CEPHLINK_DATA), --out-dir (CEPHLINK_OUT), CEPHLINK_PDDCA for `ct`")


def missing(e):
    name = (e.name or "").split(".")[0]
    if name not in EXTRA:
        raise e
    sys.exit(f"this step needs the package {name}: pip install -e '.[{EXTRA[name]}]'")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    for s in (sys.stdout, sys.stderr):  # a Windows console may not default to UTF-8
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    while argv and argv[0] in ("--data", "--out-dir"):
        if len(argv) < 2:
            sys.exit(f"{argv[0]} needs a folder")
        os.environ[{"--data": "CEPHLINK_DATA", "--out-dir": "CEPHLINK_OUT"}[argv[0]]] = os.path.abspath(argv[1])
        argv = argv[2:]
    if not argv or argv[0] in ("-h", "--help"):
        return usage()
    group, rest = argv[0], argv[1:]
    if group == "status":
        from cephlink import status
        return status.main()
    if group not in GROUPS:
        sys.exit(f"unknown group {group!r}; run `cephlink --help`")
    steps = GROUPS[group][1]
    if not rest or rest[0] in ("-h", "--help"):
        return usage(group)
    if rest[0] not in steps:
        sys.exit(f"unknown step {rest[0]!r}; {group} has: {', '.join(steps)}")
    os.environ.setdefault("OMP_NUM_THREADS", "1")  # the work is split over processes, not threads
    target, text = steps[rest[0]]
    name, _, variant = target.partition(":")
    try:
        mod = importlib.import_module(f"cephlink.{name}")
        ap = argparse.ArgumentParser(prog=f"cephlink {group} {rest[0]}", description=text, epilog=mod.__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
        tail = f"_{variant}" if variant else ""
        getattr(mod, "add_args" + tail)(ap)
        run = getattr(mod, "main" + tail, mod.main)
        run(ap.parse_args(rest[1:]))
    except ModuleNotFoundError as e:
        if {"-h", "--help"} & set(rest[1:]):  # still say what the step does
            path = os.path.join(os.path.dirname(__file__), *name.split(".")) + ".py"
            with open(path, encoding="utf-8") as f:
                print(ast.get_docstring(ast.parse(f.read())), end="\n\n")
        missing(e)
    except FileNotFoundError as e:
        sys.exit(f"missing file: {e.filename or e}\nrun `cephlink status` to see which step writes it")


if __name__ == "__main__":
    main()
