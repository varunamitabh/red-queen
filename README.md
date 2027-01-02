# Red Queen

An evaluation loop for robot policies that is built so the score can only go up if the robot actually gets better.

> Status: in active development. The evaluator half is built and tested, and E2 has its first result: the adversary finds failures 1.13x as fast as uniform sampling, by finding the Language weakness. E1 has its first result too: one of three monitor scores predicts failure, weakly. See [where things stand](#where-things-stand).

## The idea in plain terms

Robot "foundation models" are now judged on public benchmarks. On the most popular one for table-top manipulation, LIBERO, the best models score 97 to 98%. Move the objects a little or reword the instruction, though, and the same models have been reported to drop close to 0%. The benchmark score stopped measuring skill once models could be tuned against a fixed test.

Red Queen treats evaluation as something that has to keep moving, like the Red Queen in *Through the Looking-Glass* who runs just to stay in place. Each round of the loop does five things:

1. Probe: an adversary searches over changes to the scene (object layout, lighting, robot start pose, instruction wording) for cases where the robot fails.
2. Sense: a monitor reads the policy's own outputs and tries to predict a failure before the episode ends.
3. Diagnose: failures are grouped by what was changed and how hard the change was.
4. Learn: the policy is fine-tuned on data from the places where it failed.
5. Certify: the new policy takes a sealed exam: a fixed set of scenarios chosen and hashed before the first round, which the adversary and the training never see.

The project's main claim, once there is data for it, will be a comparison: does data chosen by the loop improve the robot more than the same amount of data chosen at random? The sealed exam answers that, with confidence intervals.

```mermaid
flowchart LR
    A[Adversary<br/>picks hard scenarios] --> R[Rollouts<br/>policy + simulator]
    R --> O[Oracle<br/>ground-truth success]
    R --> M[Monitor<br/>predicts failure early]
    O --> F[Failure map]
    M --> F
    F --> L[Learner<br/>fine-tunes the policy]
    L --> A
    L -. finished policy only .-> X[(Sealed exam<br/>tiers A, B, C)]
```

The dashed arrow is the only way into the sealed exam, and nothing comes back out of it into the loop.

## Why this is hard to game

Any number that a system can push up without getting better will eventually be pushed up that way. So every metric in this repo comes with the cheapest way to inflate it and a check that would catch that. A few examples:

| How the number could be faked | The check |
| --- | --- |
| Failed episodes run until the time limit, so "a lot of time has passed" predicts failure without knowing anything about the robot. | Every failure detector is compared against a detector that only sees the clock, and scored again at matched elapsed time. |
| An adversary paid for failures learns to hide the object or put it out of reach. | A validity gate throws out unsolvable scenarios, and the adversary is only rewarded for valid failures. |
| Training on what the adversary found, then testing on the same scenarios. | Three sealed exam tiers that are disjoint by scenario, by difficulty level and by perturbation family. Its hash was committed to git before round 0. |
| LIBERO counts a task as solved on the first frame the goal is true, so knocking an object through the goal region counts. | "Stable success": the goal has to hold for 10 steps in a row. |
| Training the policy to lower its own failure score teaches it to look confident. | The monitor never enters a training loss. It only decides where to collect data. |

The full table, and the three deliberate cheats the project will plant to prove these checks work, are in [docs/DESIGN.md](docs/DESIGN.md#anti-gaming-design).

## Setup

| | |
| --- | --- |
| Policy | [SmolVLA](https://huggingface.co/HuggingFaceVLA/smolvla_libero), a small vision-language-action model; this LIBERO checkpoint holds 605M parameters |
| Simulator | [LIBERO-plus](https://github.com/sylvestf/LIBERO-plus): 10,030 perturbed variants of the LIBERO tasks across 7 perturbation families, each with a difficulty level |
| Framework | [LeRobot](https://github.com/huggingface/lerobot) for evaluation and fine-tuning, wrapped rather than forked |
| Compute | One 24 GB GPU per job on a SLURM cluster; the core logic and tests run on a laptop |
| Cost | No paid services. All models, data and code are public. |

## Where things stand

| Part | State |
| --- | --- |
| Core library: statistics, monitor scores, conformal alarm, adversary, sealed exam | Done, unit-tested (`pytest -q`) |
| Cluster environment and offline smoke test | Done. One SmolVLA episode in LIBERO-plus runs end to end on a compute node with no internet. |
| Sealed exam | Built and committed: tiers A/B/C of 300/247/300 scenarios, 150 for validation, 665 for the loop. SHA-256 `1c1c2fe5…` |
| Rollout logging, stable-success oracle, validity gate | Done, with a log checker that verifies each run |
| E1: can the policy's own outputs predict failure? | Done for the three untrained scores, one rollout on each of 663 scenarios. Inconsistency predicts failure at matched time (AUROC 0.622, 95% 0.559 to 0.698); disagreement and feature drift are inconclusive. As an alarm it is weak: it catches 21% of failures at 11% false alarms. See [RESULTS](docs/RESULTS.md). |
| E2: does the adversary find more failures than uniform sampling? | Done, one search of 200 episodes per arm: 1.13x the failures of uniform sampling (95% 1.06 to 1.22). It gets there by finding the Language weakness; nothing finer is shown. See [RESULTS](docs/RESULTS.md). |
| E0: does the checkpoint reproduce published numbers? | Run once, not settled: 66.0% first-frame success over the four original suites (95% 58.5 to 73.3, 400 episodes). That is below the paper's 87.3%, which belongs to a differently built model, and in line with one user's 72.5% for this checkpoint; the interval reaches below 62.5%, the line under which our setup would be suspect. See [RESULTS](docs/RESULTS.md). |
| E3 (fine-tuning rounds), E4 (planted cheats) | Planned |

### Findings so far

The first calibration run scored 0 out of 20 on LIBERO-10 variants, at every re-planning rate tried. Before treating that as a result, a diagnostic job looked for a setup bug, and found one.

LIBERO-plus builds each task's instruction from its file name, so for most variants the robot is told something like *"turn on the stove and put the moka pot on it table 1"* or *"... view 0 0 100 0 0 initstate 441"*. Removing that suffix changed the outcome a lot:

| Run (20 episodes each) | Success | 95% interval |
| --- | --- | --- |
| Easy LIBERO-Object variants, instruction as shipped | 2/20 | 3% to 30% |
| Same variants, suffix removed | 15/20 | 53% to 89% |
| LIBERO-10 long-horizon variants, suffix removed | 4/20 | 8% to 42% |

Every run now cleans instructions by default. This departs from the LeRobot LIBERO-plus defaults, so each logged episode records whether cleaning was on. Twenty episodes per arm is small, so treat these as a direction rather than a measurement. Details are in [docs/RESULTS.md](docs/RESULTS.md).

## Repository layout

```
redqueen/            the library (pure numpy except lerobot_hooks.py)
  scenarios.py       scenarios and cells read from LIBERO-plus metadata
  exam.py            sealed exam builder, hash, leak guard, query ledger
  adversary.py       Thompson-sampling adversary and the uniform baseline
  splits.py          the splits that may be rolled out; sealed tiers raise
  oracle.py          stable success, the validity gate, the irrecoverable-failure and lift rules
  recorder.py        per-episode logs (.npz) and the episodes.jsonl index
  lerobot_hooks.py   in-process patches to LeRobot for logging and K-sample chunks
  monitor.py         failure scores, naive vs time-matched AUROC
  scores.py          per-step score series from a logged episode
  conformal.py       alarm threshold with a false-alarm guarantee, lead time
  stats.py           Wilson intervals, McNemar, AUROC, bootstrap lift
  language.py        instruction cleaning for LIBERO-plus
  pairing.py         pairing two runs of the same scenarios
  assets.py          LIBERO-plus asset pack extraction
configs/             sealed exam manifest + hash, LIBERO-plus task metadata
scripts/             analysis and sampling tools that run anywhere
scripts/hpc/         cluster setup and SLURM job scripts
tests/               unit tests (no simulator needed)
docs/                design, implementation notes, results log
```

## Running it

On a laptop, the library needs Python 3.10+ and numpy; the tests also need pytest and torch (the hook tests import it, D-08):

```bash
pip install -e ".[dev]"
pytest -q
```

The simulator needs Linux and a GPU. On a SLURM cluster, pick a storage directory outside your home folder (the environment, weights and caches take tens of GB), then run the setup once on a login node with internet access:

```bash
export RQ_ROOT=/path/to/project/storage/redqueen
bash scripts/hpc/setup_login.sh     # conda env, LeRobot, LIBERO-plus
bash scripts/hpc/download.sh        # policy checkpoint, backbone, simulator assets
```

Jobs then run fully offline on compute nodes. Add your own account and partition flags:

```bash
# smoke test: rendering, GPU, one episode
sbatch --gpus=1 --export=ALL,RQ_ROOT=$RQ_ROOT scripts/hpc/smoke.sbatch

# logged rollouts: 400 loop-pool scenarios split over two array tasks (N=all takes all 663 usable ones)
sbatch --gpus=1 --array=0-1 --export=ALL,RQ_ROOT=$RQ_ROOT,NSHARDS=2,N=400 scripts/hpc/rollout.sbatch

# E2: adversary vs uniform sampling, 10 rounds of 20 episodes per arm
sbatch --gpus=1 --export=ALL,RQ_ROOT=$RQ_ROOT,ROUNDS=10,BATCH=20 scripts/hpc/search.sbatch
```

To analyse a finished run:

```bash
python scripts/check_logs.py <run dir>          # are the logs complete?
python scripts/summarize_rollouts.py <run dir>  # success by family and level
python scripts/analyze_monitor.py <run dir>     # E1: headline AUROC and verdict, baselines, held-out alarm
python scripts/analyze_time.py <run dir>        # E1: stalled failures, warning before step 350, elapsed time
python scripts/analyze_lead.py <run dir> --map <map file>  # E1: lead time and recovery time
python scripts/analyze_starts.py <run dir> --map <start map>  # E1, or one E2 arm: did the scenes start as labelled?
python scripts/analyze_search.py <search dir>  # E2: adversary lift over uniform sampling
```

The E1 run is a proving run of 16 scenarios, sampled both with K=4 and with K=1, then all 663 with K=4. Run the analysis after each (`source scripts/hpc/env.sh` sets `RQ_OUT`):

```bash
source scripts/hpc/env.sh

# proving run; add your account and partition flags
sbatch --gpus=1 --array=0-1 --export=ALL,RQ_ROOT=$RQ_ROOT,NSHARDS=2,N=16,TAG=e1_prove scripts/hpc/rollout.sbatch
sbatch --gpus=1 --array=0-1 --export=ALL,RQ_ROOT=$RQ_ROOT,NSHARDS=2,N=16,K=1,TAG=e1_prove_k1 scripts/hpc/rollout.sbatch

# when both have finished
python scripts/analyze_monitor.py $RQ_OUT/rollouts/e1_prove
python scripts/analyze_time.py $RQ_OUT/rollouts/e1_prove
python scripts/analyze_time.py $RQ_OUT/rollouts/e1_prove_k1    # elapsed time without the monitor's samples

# full run
sbatch --gpus=1 --array=0-1 --export=ALL,RQ_ROOT=$RQ_ROOT,NSHARDS=2,N=all,TAG=e1_full scripts/hpc/rollout.sbatch

# when it has finished
python scripts/analyze_monitor.py $RQ_OUT/rollouts/e1_full
python scripts/analyze_time.py $RQ_OUT/rollouts/e1_full
```

Lead time needs to know which columns of the logged state hold each scenario's goal objects. On a cluster node (LIBERO-plus, no GPU), build that map once, then analyse; the map script refuses a file that already exists:

```bash
python scripts/hpc/map_objects.py $RQ_OUT/rollouts/e1_full --out $RQ_OUT/maps/e1_full_objects.jsonl
python scripts/analyze_lead.py $RQ_OUT/rollouts/e1_full --map $RQ_OUT/maps/e1_full_objects.jsonl
```

The start-scene check asks whether objects dropped at the reset and which pose the arm started in (rules fixed before the run, PLAN T10). On a cluster node (LIBERO-plus and LeRobot, no GPU) build the start map once, then analyse the E1 run and each E2 arm with it; neither needs new rollouts:

```bash
python scripts/hpc/map_starts.py $RQ_OUT/rollouts/e1_full --out $RQ_OUT/maps/e1_full_starts.jsonl
python scripts/analyze_starts.py $RQ_OUT/rollouts/e1_full --map $RQ_OUT/maps/e1_full_starts.jsonl
python scripts/analyze_starts.py $RQ_OUT/search/t3_full/uniform --map $RQ_OUT/maps/e1_full_starts.jsonl
python scripts/analyze_starts.py $RQ_OUT/search/t3_full/adversary --map $RQ_OUT/maps/e1_full_starts.jsonl
```

`analyze_time.py` only describes; nothing it prints is part of the E1 verdict. The K=1 log is for elapsed time, not for the monitor. A search run has two arms that can share scenarios, so give it one arm's directory at a time.

[docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md) explains every script and the episode log format.

## Documentation

- [docs/DESIGN.md](docs/DESIGN.md): the reasoning behind the project, the anti-gaming table, the five experiments and the plan.
- [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md): how the code is organised, what each part does, and where it differs from the design.
- [docs/RESULTS.md](docs/RESULTS.md): a dated log of every run and what it showed.
- [docs/ENGINEERING.md](docs/ENGINEERING.md): the rules every change follows, and the review checklist. [docs/PLAN.md](docs/PLAN.md) and [PROGRESS.md](PROGRESS.md) track the work in progress.

## Credits

Built on [LeRobot](https://github.com/huggingface/lerobot), [SmolVLA](https://huggingface.co/HuggingFaceVLA/smolvla_libero), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and [LIBERO-plus](https://github.com/sylvestf/LIBERO-plus). `configs/task_classification.json` is copied unchanged from LIBERO-plus at commit `4976dc3`. Related work that shaped the design is listed in [docs/DESIGN.md](docs/DESIGN.md#related-work).
