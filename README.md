# autoresearch-pipeline

A generic, reusable harness for **autonomous ML autoresearch** — an LLM agent iteratively improves a
training script, one node at a time, while a frozen harness runs each experiment and scores it. It is a
faithful reuse of the Karpathy / ruz048 loop, with a **surrogate → objective** metric layer for
evaluating the *task and the metric* (not the agent).

Distilled from four example tasks: **ViT-MAE**, **DiT-S/2**, **FastSAM**, and **airbench Speedrun**.

## The loop

1. The **agent** edits `train.py` only (one change per node; no shell, no other files).
2. The **harness** commits it, runs `train.py` under a wall-clock budget, and reads a **surrogate** metric
   printed to stdout.
3. It **keeps or reverts** on the surrogate (better than best-so-far → keep).
4. The true **objective** is expensive and computed **offline** by `validate.py`, then correlated against
   the surrogate. The agent never sees it.

## Five roles

| File | Role | Frozen? |
|------|------|---------|
| `main.py` | harness: agent loop, git, run training, parse metric, keep/revert | yes |
| `train.py` | the ONE file the agent edits — the search space | no |
| `prepare.py` | frozen scorer: data splits + the **surrogate** metric | yes |
| `validate.py` | offline **objective** + surrogate↔objective correlation | yes |
| `program.md` | the contract the agent reads (interface + invariants) | yes |

## One repo per task, one branch per node

- `baseline` branch = frozen scaffold + baseline `train.py`; `best` branch = current best node.
- Node *N* → branch `node-NNN` from `best`; **keep** moves `best` to it, **discard** leaves `best` while
  the node branch is preserved. Every node's code is `git show node-NNN:train.py`; its checkpoint is
  `checkpoints/node-NNN.pth`.
- No `git reset --hard`, no separate archive — the discarded-node/checkpoint mismatch failure mode is gone.

## Surrogate ↔ objective (the four tasks)

| Task | Surrogate (loop signal) | Objective (offline) | Corr. P / S |
|------|-------------------------|---------------------|-------------|
| ViT-MAE (CIFAR-100) | bits-per-dim ↓ | linear-probe accuracy ↑ | −0.79 / −0.70 |
| DiT-S/2 (ImageNet-200 latents) | DEPP@t ↓ | FID ↓ | +0.87 / +0.72 |
| FastSAM (COCO) | coverage ↑ | class-agnostic mask AR@100 ↑ | +0.97 / +0.94 |
| Speedrun (CIFAR-10) | — (metric is the objective) | training FLOPs s.t. acc ≥ 0.94 ↓ | n/a |

## Quick start

```bash
# 1. copy the template into a fresh repo and create the baseline branch
cp -r template my-task && cd my-task && git init && git add -A && git commit -m "baseline scaffold"
# 2. fill in prepare.py (surrogate + splits), train.py (baseline model), validate.py (objective),
#    program.md (contract); set the CONFIG block at the top of main.py (METRIC_NAME, direction, brief).
# 3. run the loop
python main.py --gpu 0 --model claude-opus-4-6 --run-name r1 --experiments 50 --time-budget 3600
# 4. offline: surrogate vs objective correlation
python validate.py --run-name r1
```

See **[PIPELINE.md](PIPELINE.md)** for the full design, anti-gaming invariants, and the per-task
instantiation checklist.
