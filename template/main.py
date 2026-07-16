"""
main.py -- generic autonomous autoresearch harness (Karpathy / ruz048 loop), Claude Agent SDK.
    THE AGENT      edits train.py only (one change per node); no Bash, no other files.
    THE HARNESS    commits, runs training as a subprocess under a time budget, reads the SURROGATE from
                   stdout, decides keep/revert, and logs. The OBJECTIVE is computed offline by validate.py.

Git model: one repo per task, ONE BRANCH PER NODE.
    branch `baseline` = frozen scaffold + baseline train.py.  branch `best` = current best-so-far node.
    node N -> branch `node-NNN` from `best`; keep -> move `best` to it; discard -> leave `best`, the
    node branch is kept (its code = `git show node-NNN:train.py`). No reset --hard, no private archive.

Per-task config: edit the CONFIG block below + fill prepare.py / train.py / validate.py / program.md.
Usage: python main.py --gpu 0 --model claude-opus-4-6 --run-name r1 --experiments 50 --time-budget 3600
"""
import argparse, asyncio, datetime, json, os, re, shutil, subprocess, sys
from pathlib import Path

from claude_agent_sdk import (
    ClaudeSDKClient, ClaudeAgentOptions, AssistantMessage, TextBlock,
    ThinkingBlock, ToolUseBlock, ResultMessage, PermissionResultAllow, PermissionResultDeny,
)

# ============================== TASK CONFIG (the only per-task part of main.py) ==============================
METRIC_NAME = "metric"                 # train.py must print a line: "<METRIC_NAME>: <value>"
METRIC_HIGHER_IS_BETTER = True         # keep/revert direction on the surrogate
EXTRA_METRICS = []                     # extra "name: value" lines to log (not used for keep/revert)
TASK_BRIEF = (
    "TODO one-paragraph task brief: what the model is, what the surrogate metric measures, and that "
    f"the agent edits {{editable}} only to improve `{METRIC_NAME}` "
    f"({'higher' if METRIC_HIGHER_IS_BETTER else 'lower'} is better). Read program.md for the interface "
    "and the fixed invariants."
)
# ===========================================================================================================

REPO = Path(__file__).resolve().parent
PYTHON = sys.executable
EDITABLE = "train.py"
RUNS_ROOT = REPO / "runs"
CKPT_DIR = REPO / "checkpoints"        # per-node checkpoints (gitignored), for the offline objective

RUN_NAME = RUN_DIR = RESULTS_TSV = TRAJ = RUN_LOG = None


def configure_paths(run_name):
    global RUN_NAME, RUN_DIR, RESULTS_TSV, TRAJ, RUN_LOG
    RUN_NAME = run_name
    RUN_DIR = RUNS_ROOT / run_name
    RESULTS_TSV = RUN_DIR / "results.tsv"
    TRAJ = RUN_DIR / "trajectory.jsonl"
    RUN_LOG = RUN_DIR / "run.log"
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)


def better(new, best):
    if new is None:
        return False
    if best is None:
        return True
    return new > best if METRIC_HIGHER_IS_BETTER else new < best


# ------------------------------------------- agent may ONLY edit train.py; reads confined to the repo
async def guard(tool_name, tool_input, context):
    if tool_name in ("Write", "Edit", "MultiEdit", "NotebookEdit"):
        fp = tool_input.get("file_path", "")
        try:
            ok = Path(fp).resolve().parent == REPO and Path(fp).name == EDITABLE
        except (ValueError, RuntimeError):
            ok = False
        return PermissionResultAllow() if ok else PermissionResultDeny(message=f"Blocked: edit only {EDITABLE}.")
    if tool_name in ("Read", "Grep", "Glob"):
        p = tool_input.get("file_path") or tool_input.get("path") or "."
        try:
            rp = (Path(p) if Path(p).is_absolute() else (REPO / p)).resolve()
            inside = rp == REPO or REPO in rp.parents
        except (ValueError, RuntimeError):
            inside = False
        return PermissionResultAllow() if inside else PermissionResultDeny(message=f"Blocked: read only inside {REPO}.")
    return PermissionResultAllow()


SYSTEM_APPEND = f"""
You are an autonomous ML research agent. {TASK_BRIEF.format(editable=EDITABLE)}

You ONLY edit {EDITABLE}. A separate Python harness does everything else after you edit: it commits, runs
the time-budgeted training, reads `{METRIC_NAME}`, and keeps or reverts your change. You have NO Bash and
CANNOT run training / git / anything; you cannot decide keep/discard.

EACH TURN:
1. You are told the current best `{METRIC_NAME}` and a compact history.
2. Pick ONE concrete, well-motivated change to {EDITABLE} (architecture OR training recipe -- be bold, not
   just hyperparameters). Respect the FIXED INVARIANTS in program.md (do not touch prepare.py / the scorer
   / the data splits; train from scratch; keep the model interface intact; do not read sealed/val data).
3. Apply it by editing {EDITABLE}.
4. Reply with EXACTLY ONE final line prefixed `CHANGE:` and NO commas (it goes in a tab-separated log), e.g.
   CHANGE: add a second prototype-head layer + widen 128->256

Favor focused single-idea changes. Learn from history; combine what worked; simpler-and-equal is a win.
""".strip()

PROPOSE_PROMPT = f"""
Current best {METRIC_NAME} ({'higher' if METRIC_HIGHER_IS_BETTER else 'lower'} is better): {{best}}
Recent nodes (most recent last) -- branch / {METRIC_NAME} / status / change:
{{history}}

Propose and apply ONE change to {EDITABLE} now. End with a single `CHANGE:` line.
""".strip()


# ------------------------------------------- git (branch-per-node)
def git(*a, check=True):
    return subprocess.run(["git", *a], cwd=REPO, check=check, capture_output=True, text=True).stdout.strip()


def train_py_changed():
    return subprocess.run(["git", "diff", "--quiet", "--", EDITABLE], cwd=REPO).returncode != 0


def setup_run():
    subprocess.run([PYTHON, "-c", "import prepare"], cwd=REPO, check=True)     # scorer imports
    if subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=REPO, capture_output=True).returncode != 0:
        git("add", "-A"); git("commit", "-m", "baseline scaffold")
    if not git("branch", "--list", "baseline"):
        git("branch", "baseline")                                             # baseline = current scaffold
    git("branch", "-f", "best", "baseline")                                   # best starts at baseline
    RESULTS_TSV.write_text(f"node\tbranch\t{METRIC_NAME}\tstatus\tdescription\n")
    if TRAJ.exists(): TRAJ.unlink()
    print(f"   baseline + best branches ready; run '{RUN_NAME}' -> {RUN_DIR}; ckpts -> {CKPT_DIR}")


def start_node_branch(n):
    """New node branch from best; working tree becomes best's train.py (drops any prior discard cleanly)."""
    br = f"node-{n:03d}"
    git("checkout", "-B", br, "best")
    return br


# ------------------------------------------- training
def parse_metrics(log_path):
    if not log_path.exists():
        return None, {}
    t = log_path.read_text(errors="ignore")

    def g(name):
        m = re.search(rf"^{re.escape(name)}:\s+([-\d.eE+]+)", t, re.M)
        return float(m.group(1)) if m else None
    primary = g(METRIC_NAME)
    extras = {k: g(k) for k in EXTRA_METRICS}
    return primary, extras


async def run_training(gpu, run_timeout, time_budget):
    env = os.environ.copy()
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["AR_TIME_BUDGET"] = str(time_budget)
    for pat in ("*.pth", "*.pt", "*.ckpt", "*.safetensors", "*.bin"):       # from-scratch: clear stray weights
        for wf in REPO.glob(pat):
            wf.unlink(missing_ok=True)
    print(f"   ▶ training… (gpu={gpu}, budget {time_budget}s)")
    with open(RUN_LOG, "wb") as f:
        proc = await asyncio.create_subprocess_exec(PYTHON, EDITABLE, cwd=str(REPO), env=env,
                                                    stdout=f, stderr=asyncio.subprocess.STDOUT)
        try:
            await asyncio.wait_for(proc.wait(), timeout=run_timeout)
        except asyncio.TimeoutError:
            proc.kill(); await proc.wait()
            print(f"   ✗ exceeded {run_timeout}s — killed (crash)")
            return None, {}, False
    primary, extras = parse_metrics(RUN_LOG)
    if primary is None:
        print("   ✗ crash (no metric printed)")
        return None, {}, False
    return primary, extras, True


def save_checkpoint(branch):
    ck = REPO / "checkpoint.pth"
    if ck.exists():
        shutil.copy2(ck, CKPT_DIR / f"{branch}.pth")


def append_result(n, branch, metric, status, desc, extras):
    def s(x): return f"{x:.6f}" if isinstance(x, float) else "nan"
    if not RESULTS_TSV.exists():
        RESULTS_TSV.write_text(f"node\tbranch\t{METRIC_NAME}\tstatus\tdescription\n")
    with RESULTS_TSV.open("a") as f:
        f.write(f"{n}\t{branch}\t{s(metric)}\t{status}\t{desc}\n")
    with TRAJ.open("a") as f:
        f.write(json.dumps({"node": n, "branch": branch, METRIC_NAME: metric, "status": status,
                            "description": desc, **extras}) + "\n")


def results_history(k=12):
    if not RESULTS_TSV.exists():
        return "(none yet)"
    rows = RESULTS_TSV.read_text().splitlines()[1:]
    out = []
    for r in rows[-k:]:
        c = r.split("\t")
        if len(c) >= 5:
            out.append(f"{c[1]}\t{c[2]}\t{c[3]}\t{c[4]}")
    return "\n".join(out) or "(none yet)"


# ------------------------------------------- agent turn
async def propose_edit(client, best, history):
    b = "n/a" if best is None else f"{best:.6f}"
    await client.query(PROPOSE_PROMPT.format(best=b, history=history))
    desc = None
    async for message in client.receive_response():
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, TextBlock) and block.text.strip():
                    print(f"   🤖 {block.text.strip()[:400]}")
                    m = re.search(r"CHANGE:\s*(.+)", block.text)
                    if m:
                        desc = m.group(1).strip().replace("\t", " ").replace(",", ";")
                elif isinstance(block, ThinkingBlock):
                    print("      …thinking…")
                elif isinstance(block, ToolUseBlock) and block.name in ("Edit", "Write"):
                    print(f"      ✏️  edit {Path(block.input.get('file_path', '')).name}")
        elif isinstance(message, ResultMessage):
            break
    return desc or "edit train.py (no description)"


# ------------------------------------------- main loop
async def run(args):
    options = ClaudeAgentOptions(
        cwd=str(REPO), model=args.model,
        system_prompt={"type": "preset", "preset": "claude_code", "append": SYSTEM_APPEND},
        allowed_tools=["Read", "Edit", "Grep", "Glob"], can_use_tool=guard,
        permission_mode="default", max_turns=args.max_turns, setting_sources=["project"],
    )
    print(f"Run '{RUN_NAME}' | Repo {REPO} | Model {args.model} | metric {METRIC_NAME} "
          f"({'max' if METRIC_HIGHER_IS_BETTER else 'min'}) | {args.experiments} nodes | budget {args.time_budget}s")
    if not args.no_setup:
        setup_run()

    best_metric = None
    async with ClaudeSDKClient(options=options) as client:
        for n in range(1, args.experiments + 1):
            print(f"\n### NODE {n}/{args.experiments} ###")
            branch = start_node_branch(n)
            if n == 1 and not args.no_setup:
                desc = "baseline"                                            # node-001 == baseline, unchanged
            else:
                desc = await propose_edit(client, best_metric, results_history())
                if not train_py_changed():
                    print("   ⚠️  agent did not modify train.py — skipping."); continue
                git("add", EDITABLE); git("commit", "-m", f"node {n:03d}: {desc}")
                print(f"   committed {branch}: {desc}")

            metric, extras, ok = await run_training(args.gpu, args.run_timeout, args.time_budget)
            save_checkpoint(branch)
            if ok and better(metric, best_metric):
                status = "keep"; best_metric = metric
                git("branch", "-f", "best", branch)                         # advance best to this node
            else:
                status = "crash" if not ok else "discard"                   # best stays; node branch preserved
            append_result(n, branch, metric, status, desc, extras)
            ms = f"{metric:.6f}" if metric is not None else "CRASH"
            bs = f"{best_metric:.6f}" if best_metric is not None else "n/a"
            print(f"   → {status.upper()}: {METRIC_NAME}={ms}  (best={bs})")

    print(f"\nDone. Best {METRIC_NAME}: {best_metric}. Node branches hold every arch; "
          f"ckpts in {CKPT_DIR}. Run validate.py offline for the objective + correlation.")


def main():
    default_tag = datetime.datetime.now().strftime("%b%d-%H%M%S").lower()
    p = argparse.ArgumentParser(description="Generic autoresearch harness (branch-per-node)")
    p.add_argument("--experiments", type=int, default=50)
    p.add_argument("--run-name", default=default_tag, help="outputs -> runs/<name>/")
    p.add_argument("--model", default="claude-opus-4-6")
    p.add_argument("--gpu", default=None)
    p.add_argument("--time-budget", type=int, default=3600, help="per-node training seconds")
    p.add_argument("--run-timeout", type=int, default=4800, help="hard kill after this many seconds")
    p.add_argument("--max-turns", type=int, default=12)
    p.add_argument("--no-setup", action="store_true")
    args = p.parse_args()
    configure_paths(args.run_name)
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
