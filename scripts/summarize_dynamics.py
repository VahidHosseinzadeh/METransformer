"""One table from the scripts/eval_dynamics.py results of several runs.

    python -m scripts.summarize_dynamics runs/met_h6_tok_ms1 runs/met_h6_ms1 runs/tf_h6_ms1

For every run, every dynamics_eval*.json in it (the run's own head, offline heads, other test
data) gives rows per rollout arm: mean and median frame MSE and lost share (window MSE > 1e-2)
over the first H rollout frames, and for MET the share of slot paths exactly right after H
steps and the mean position error in px.
"""
import glob
import json
import os
import sys


def main():
    runs = sys.argv[1:]
    hs = None
    rows = []
    for run in runs:
        for path in sorted(glob.glob(os.path.join(run, "dynamics_eval*.json"))):
            r = json.load(open(path))
            tag = os.path.basename(path)[len("dynamics_eval"):-len(".json")].lstrip("_") or "own"
            avail = [h for h in (10, 20, 30) if f"mse_H{h}" in next(iter(r["arms"].values()))]
            hs = sorted(set(hs or []) | set(avail))
            for arm, v in r["arms"].items():
                rows.append((os.path.basename(os.path.normpath(run)), tag, arm, v))
    if not rows:
        sys.exit("no dynamics_eval*.json found")
    head = ["run", "eval", "rollout"]
    for h in hs:
        head += [f"MSE H{h}", f"median H{h}", f"lost H{h}"]
    head += [f"exact H{h}" for h in hs] + [f"px H{hs[-1]}"]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for run, tag, arm, v in rows:
        cells = [run, tag, arm]
        for h in hs:
            cells += ([f"{v[f'mse_H{h}']:.2e}", f"{v[f'mse_H{h}_median']:.1e}",
                       f"{100 * v[f'lost_H{h}']:.1f}%"] if f"mse_H{h}" in v else ["", "", ""])
        cells += [f"{100 * v[f'exact_H{h}']:.0f}%" if f"exact_H{h}" in v else "" for h in hs]
        cells += [f"{v[f'px_H{hs[-1]}']:.2f}" if f"px_H{hs[-1]}" in v else ""]
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
