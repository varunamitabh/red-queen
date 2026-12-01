# Red Queen (working name)

A co-evolving, gaming-resistant evaluation loop for a vision-language-action policy
(SmolVLA on LIBERO / LIBERO-plus). Private work in progress. Nothing here is published.

## Status

| Part | State |
| --- | --- |
| Core logic (`redqueen/`): stats, monitor scores, conformal alarm, adversary, sealed exam | Written, unit-tested locally |
| HPC setup and smoke test | Working on the cluster: one offline SmolVLA episode in LIBERO-plus, 165 s at `n_action_steps=1` |
| Sealed exam manifest (`configs/exam_manifest.json`) | Built, hash `1c1c2fe5…`; commit it before round 0 |
| Calibration (`scripts/hpc/calibrate.sbatch`) | Ran: 0/20 at each of `n_action_steps` 10, 50, 1 (27 s, 16 s, 149 s per episode). 0/20 is under investigation, not a result |
| Diagnostic job (`scripts/hpc/diagnose.sbatch`) | Written |
| Rollout logging wrapper, validity gate, oracle | Not started |
| Any result | None yet |

## Laptop

```bash
pip install -e ".[dev]"
pytest -q
```

## Personal HPC Server Setup


```bash
export RQ_ROOT=/path/outside/home/redqueen      # add this line to ~/.bashrc
bash scripts/hpc/setup_login.sh                 # login node: conda env, lerobot, LIBERO-plus
bash scripts/hpc/download.sh                    # login node: checkpoint, backbone, assets
sbatch --account=<acct> --partition=<gpu partition> --gpus=1 \
  --export=ALL,RQ_ROOT=$RQ_ROOT scripts/hpc/smoke.sbatch
```

The smoke job checks headless rendering, the GPU, and one offline SmolVLA episode, and
prints how long it took.

## Calibration

```bash
sbatch --account=<acct> --partition=<gpu partition> --gpus=1 \
  --export=ALL,RQ_ROOT=$RQ_ROOT scripts/hpc/calibrate.sbatch
```

Runs the same 20 loop-pool variants at `n_action_steps` 10, 50 and 1 and prints
`RESULT` lines with successes and seconds per episode. It never touches the sealed tiers.

## Diagnosing the 0/20

LIBERO-plus builds each instruction from the file name, so most variants carry a suffix
such as `table 1` or `view 0 0 100 0 0 initstate 441` in the text the policy reads.
`scripts/hpc/diagnose.sbatch` showed that removing it takes easy LIBERO-Object variants
from 2/20 to 15/20. Every run now goes through `scripts/hpc/run_eval.py`, which cleans
instructions by default (`--raw-language` opts out). This is a deliberate deviation from
the LeRobot LIBERO-plus defaults and is recorded in every episode row (`clean_language`).

## Logged rollouts (next)

```bash
# 4-variant check of the logger first (about 3 minutes)
sbatch --account=<acct> --partition=<gpu partition> --gpus=1 \
  --export=ALL,RQ_ROOT=$RQ_ROOT,N=4,TAG=logcheck scripts/hpc/rollout.sbatch
# then the E0/E1 batch: 400 loop-pool variants over two array tasks
sbatch --account=<acct> --partition=<gpu partition> --gpus=1 --array=0-1 \
  --export=ALL,RQ_ROOT=$RQ_ROOT,N=400 scripts/hpc/rollout.sbatch
```

`python scripts/analyze_monitor.py <dir>` is E1: naive vs time-matched AUROC for each
score, against a timestep-only baseline. The baseline is normalized by the suite's step
limit, so it scores near 1.0 naively (failed episodes run longer) and 0.5 time-matched by
construction. A score that beats it naively but not time-matched has learned the clock.

`python scripts/check_logs.py <dir>` verifies a run's logs before trusting them:
K chunks per call, chunks that actually differ, features captured, state per step.

Each episode gets an `.npz` (K sampled action chunks per call, VLM features, actions,
simulator state, per-step predicate) and a row in `episodes.jsonl`. Success means the task
predicate held for 10 consecutive steps; scenarios already solved at reset, or with broken
physics, are marked invalid. `python scripts/summarize_rollouts.py <dir>` prints the table.

## Sealed exam

`python scripts/build_exam.py` writes `configs/exam_manifest.json` and its SHA-256.
Run it once, commit both files, and never rebuild after round 0 starts.
With the defaults (LIBERO-10, level 5 held out) it gives tiers A/B/C of 300/247/300
variants, 150 for validation and 665 in the loop pool.

`configs/task_classification.json` is copied unchanged from
sylvestf/LIBERO-plus at commit 4976dc3.
