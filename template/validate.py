"""
validate.py -- OFFLINE objective + surrogate<->objective correlation (operator-run, never the agent).

Branch-per-node: for each `node-NNN` branch that has a saved checkpoint, retrieve that node's train.py via
`git show node-NNN:train.py` (no working-tree checkout), load its checkpoint, then compute:
  - surrogate : prepare.score_*  (the public metric the agent optimized)      -- recomputed for the record
  - OBJECTIVE : the true, expensive goal on a SEALED split (fill in `objective` below)
Finally: Pearson / Spearman(surrogate, objective) across nodes + winner agreement + a scatter plot.

Run: python validate.py --run-name r1  [--n <subset>]
"""
import os, sys, argparse, importlib.util, subprocess, tempfile
import numpy as np
import torch
from scipy import stats

import prepare as P

REPO = os.path.dirname(os.path.abspath(__file__))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT_DIR = os.path.join(REPO, "checkpoints")


def node_branches():
    out = subprocess.run(["git", "branch", "--list", "node-*", "--format=%(refname:short)"],
                         cwd=REPO, capture_output=True, text=True).stdout.split()
    return sorted(out)


def load_predict(branch, ckpt):
    """Import THIS node's train.py (from its branch) + load its checkpoint -> the eval callable."""
    src = subprocess.run(["git", "show", f"{branch}:train.py"], cwd=REPO, capture_output=True, text=True)
    assert src.returncode == 0 and src.stdout.strip(), f"no train.py on {branch}"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, dir=REPO) as f:
        f.write(src.stdout); tp = f.name
    try:
        spec = importlib.util.spec_from_file_location(f"node_{branch}".replace("-", "_"), tp)
        m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m; spec.loader.exec_module(m)
        return m.load_for_eval(ckpt)
    finally:
        os.unlink(tp)


def surrogate(predict):
    """Recompute the public surrogate for the record. TODO: call the same scorer prepare exposes."""
    r = P.score(predict, DEVICE)          # TODO: match prepare's scorer name/return (e.g. score_seg -> dict)
    return float(r if isinstance(r, (int, float)) else r[list(r)[0]])


def objective(predict):
    """TODO: the true, expensive objective on the SEALED split. Return a float (higher- or lower-better,
    matching the surrogate's direction so the correlation sign is interpretable)."""
    raise NotImplementedError("fill in the sealed-set objective for this task (e.g. FID / AR@100 / probe-acc)")


def correlate(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3:
        return float("nan"), float("nan")
    return float(stats.pearsonr(a, b)[0]), float(stats.spearmanr(a, b).correlation)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--n", type=int, default=None, help="optional sealed-set subset size for speed")
    a = ap.parse_args()
    out = os.path.join(REPO, "runs", a.run_name, "validate_out"); os.makedirs(out, exist_ok=True)

    rows = []
    for br in node_branches():
        ck = os.path.join(CKPT_DIR, f"{br}.pth")
        if not os.path.exists(ck):
            print(f"[skip] {br}: no checkpoint"); continue
        try:
            predict = load_predict(br, ck)
            s = surrogate(predict)
            o = objective(predict)
        except Exception as e:
            print(f"[skip] {br}: {str(e).splitlines()[0][:80]}"); torch.cuda.empty_cache(); continue
        rows.append((br, s, o))
        print(f"{br}: surrogate={s:.4f}  objective={o:.4f}")
        torch.cuda.empty_cache()

    assert rows, "no evaluable node checkpoints found"
    surr = [r[1] for r in rows]; obj = [r[2] for r in rows]
    pe, sp = correlate(surr, obj)
    best_s = rows[int(np.argmax(surr) if True else 0)][0]        # NOTE: use argmin if surrogate is lower-better
    print("\n===== surrogate vs objective =====")
    print(f" Pearson={pe:+.3f}  Spearman={sp:+.3f}   (sign is correct when both point the same way)")

    import csv
    with open(os.path.join(out, "results.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["branch", "surrogate", "objective"]); w.writerows(rows)
    import matplotlib
    matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.figure(figsize=(5, 4)); plt.scatter(surr, obj, c="tab:blue")
    for br, s, o in rows:
        plt.annotate(br.replace("node-", "n"), (s, o), fontsize=6, alpha=.6)
    plt.xlabel("surrogate"); plt.ylabel("objective (sealed)")
    plt.title(f"surrogate vs objective  (Spearman {sp:+.2f})")
    plt.tight_layout(); plt.savefig(os.path.join(out, "surrogate_vs_objective.png"), dpi=150)
    print(f"[validate] wrote {out}/results.csv + surrogate_vs_objective.png")


if __name__ == "__main__":
    main()
