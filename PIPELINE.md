# Standard autoresearch pipeline (task + metric evaluation)

This is the common pipeline behind all four example tasks (ViT-MAE, DiT-S/2, FastSAM, Speedrun). It is a
faithful reuse of the Karpathy / ruz048 autoresearch loop, with our surrogate/objective metric layer on
top. We test the **task and the metric**; the agent and its training code are left untouched.

## The loop (one node per experiment)

Each node is a self-contained experiment. Nothing carries across nodes except **code** (via git):

1. The **agent** proposes ONE change and edits `train.py` only. It has no shell and cannot run anything.
2. The **harness** (`main.py`) commits the edit, then runs `train.py` as a subprocess under a fixed
   wall-clock budget (`AR_TIME_BUDGET`).
3. `train.py` builds the model **from scratch**, trains until the budget, saves a checkpoint, and prints
   the **surrogate** metric to stdout as `metric: <value>`.
4. The harness parses that line and decides **keep or revert on the surrogate** (better than best-so-far
   → keep; else revert). The agent sees only the surrogate and a compact history.
5. The **objective** (the true goal) is never shown to the agent. It is expensive and computed **offline**
   by `validate.py` from the per-node checkpoints, then correlated against the surrogate.

The agent optimizes a cheap public surrogate; we separately verify that surrogate tracks the hidden
objective. That correlation (+ winner agreement) is the deliverable of the metric-design work.

## The five roles

| File | Role | Frozen? | Task-specific? |
|------|------|---------|----------------|
| `main.py` | harness: agent loop, git, run training, parse metric, keep/revert, log | yes (agent can't edit) | only a small config block (metric name + direction + task brief) |
| `train.py` | the ONE file the agent edits: model + training + prints `metric:` | no — this is the search space | fully |
| `prepare.py` | frozen scorer: data splits + the **surrogate** metric | yes | fully |
| `validate.py` | offline **objective** + surrogate↔objective correlation (operator-run) | yes | fully |
| `program.md` | the contract the agent reads: what it may change, the interface, the invariants | yes | fully |

## Surrogate vs objective (the metric-design layer)

- **Surrogate**: cheap, public, computed every node inside the loop, drives keep/revert. Lives in
  `prepare.py`. Must be **hard to game** (frozen scorer, sealed data physically absent, from-scratch).
- **Objective**: the real goal, expensive/slow, computed **offline** only, never in the agent's reach.
  Lives in `validate.py`. We report Pearson/Spearman(surrogate, objective) + winner agreement across nodes.
- Some tasks (Speedrun) have a cheap objective, so the metric IS the objective and there is no surrogate.

## Per-task mapping (fill these four slots for a new task)

| Task | Surrogate (loop signal) | Direction | Objective (offline) | Direction | Agent interface (in `program.md`) |
|------|-------------------------|-----------|---------------------|-----------|-----------------------------------|
| **ViT-MAE** (CIFAR-100) | bits-per-dim on held-out | lower | linear-probe accuracy | higher | `build_model` / encode+reconstruct / `load_for_eval` |
| **DiT-S/2** (ImageNet-200 latents) | DEPP@t (velocity error at fixed t*) | lower | FID | lower | `build_model` / `denoise(z_t,t,y)->v` / `load_for_eval` |
| **FastSAM** (COCO) | coverage (matched-mask IoU, frozen NMS) | higher | class-agnostic mask AR@100 | higher | `build_model` / `predict(img)->(boxes,scores,coeffs,basis)` / `load_for_eval` |
| **Speedrun** (CIFAR-10) | — (metric is the objective) | — | training FLOPs s.t. acc ≥ 0.94 | lower | reuse airbench faithfully; agent may redesign training |

Reported surrogate↔objective correlation (P / S): ViT-MAE −0.79/−0.70, DiT +0.87/+0.72, FastSAM
+0.97/+0.94, Speedrun n/a. A negative sign is correct when surrogate and objective point opposite ways.

## Anti-gaming invariants (identical across tasks)

1. Freeze the scorer; the agent edits only `train.py`. `prepare.py` / `program.md` / `main.py` /
   `validate.py` are read-only (harness `guard` + file permissions).
2. Seal the objective's data physically — it is not in the repo and not reachable by the agent.
3. Train **from scratch** every node (an ImageNet-classification backbone may be a fixed start; that is
   not warm-starting). The harness clears stray weight files before each run.
4. Keep the model interface intact so the frozen scorer can call it.
5. The surrogate is the only signal; the true objective is physically unreadable, not merely omitted.

## Git model: one repo per task, one branch per node

(Changed from the old single-branch + `git reset --hard` + private-archive scheme. This removes the
archive-after-reset failure mode where a discarded node's reverted `train.py` mismatched its checkpoint.)

- **One repo per task.** The frozen scaffold (`main.py`, `prepare.py`, `validate.py`, `program.md`) +
  the baseline `train.py` live on branch **`baseline`**.
- A branch **`best`** always points at the current best-so-far node (starts at `baseline`).
- **Node N** → branch **`node-NNN`**, created from `best`:
  - agent edits `train.py`, harness commits it on `node-NNN`, runs training, reads the surrogate.
  - **keep** → move `best` to `node-NNN`. **discard/crash** → leave `best`; the `node-NNN` branch stays.
  - the next node is created from `best` again, so a discard cleanly drops the working-tree change while
    the discarded node's code is preserved forever on its own branch.
- Every node's code is `git show node-NNN:train.py` (no separate archive). Checkpoints are saved
  per-node under `checkpoints/node-NNN.pth` (gitignored) for the offline objective.
- `validate.py` iterates the `node-*` branches: retrieves each `train.py`, loads its checkpoint, computes
  the objective, and correlates with the surrogate.

## Instantiate a new task (checklist)

1. `git init` a fresh repo, copy `template/`, create the `baseline` branch.
2. Fill `prepare.py`: the data splits (train / public-val disjoint) and the **surrogate** score function.
3. Fill `train.py`: baseline model + training that reads `AR_TIME_BUDGET`, saves a checkpoint, and prints
   `metric: <value>`. Keep the interface `program.md` promises.
4. Fill `validate.py`: the **objective** on the sealed split.
5. Fill `program.md`: the interface + invariants the agent must respect.
6. Set the config block at the top of `main.py`: `METRIC_NAME`, `METRIC_HIGHER_IS_BETTER`, `TASK_BRIEF`.
7. Run: `python main.py --gpu 0 --model <id> --run-name <name> --experiments 50 --time-budget 3600`.
8. Offline: `python validate.py --run-name <name>` → surrogate↔objective correlation.
