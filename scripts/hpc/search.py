"""E2: does the adversary find more valid failures than uniform sampling, on the same budget?

  python scripts/hpc/search.py --rounds 10 --batch 20 --out DIR [--arms adversary uniform]

--seed seeds the two samplers; --eval-seed is the --seed every `lerobot-eval` call gets. The scenarios with
defective instruction text (redqueen.splits.DEFECTIVE) are in neither arm's pool.

Both arms run the same policy over the same loop pool, with the same per-round budget, in
one process. Rounds alternate between the arms rather than running one arm to completion,
so a job that dies early still leaves the comparison balanced.

Only the adversary sees outcomes: after each round its Thompson sampler is updated with
(valid, failed) per scenario, and a scenario the validity gate rejects counts as reward 0,
exactly like a success. Uniform sampling ignores outcomes entirely, which is the point -
it is the budget-matched control for the lift measurement.

The sealed tiers are unreachable from here: scenarios come from redqueen.splits, which
refuses any split but loop_pool and validation.

Each round calls lerobot-eval in-process, so the policy is rebuilt per round (about 40 s).
Keep --batch large enough that this stays a few percent of the round's cost.
"""
import argparse
import json
import sys
import time
from importlib.metadata import entry_points
from pathlib import Path

from redqueen.adversary import ThompsonAdversary, UniformSampler
from redqueen.recorder import EpisodeRecorder
from redqueen.search_checks import match_round_rows, refuse_existing_runs
from redqueen.splits import DEFECTIVE, drop_defective, load_split

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True, help="run directory; one subdirectory per arm")
ap.add_argument("--rounds", type=int, default=10)
ap.add_argument("--batch", type=int, default=20, help="episodes per arm per round")
ap.add_argument("--arms", nargs="+", default=["adversary", "uniform"],
                choices=["adversary", "uniform"])
ap.add_argument("--seed", type=int, default=0, help="seed of the two samplers")
ap.add_argument("--eval-seed", type=int, default=1000, help="lerobot-eval --seed, the same in every call")
ap.add_argument("--split", default="loop_pool", help="loop_pool or validation; tiers are refused")
ap.add_argument("--suite", default="libero_10")
ap.add_argument("--levels", nargs="+", type=int)
ap.add_argument("--families", nargs="+")
ap.add_argument("--policy-path", default="HuggingFaceVLA/smolvla_libero")
ap.add_argument("--nas", type=int, default=10, help="policy n_action_steps")
ap.add_argument("--k-samples", type=int, default=4)
ap.add_argument("--stable-steps", type=int, default=10)
ap.add_argument("--raw-language", action="store_true")
a = ap.parse_args()
refuse_existing_runs(a.out, a.arms)

if not a.raw_language:
    from redqueen.language import rewrite_libero_tasks

    print(f"clean-language: rewrote {rewrite_libero_tasks()} instructions", flush=True)

pool = [s for s in load_split(a.split) if s.suite == a.suite]
pool, defective = drop_defective(pool, a.suite, a.split)  # before the filters, which may leave these ids out
for s in defective:
    print(f"excluded {s.key} (registry index {s.registry_index}): {DEFECTIVE[s.key]}", flush=True)
if a.levels:
    pool = [s for s in pool if s.level in a.levels]
if a.families:
    pool = [s for s in pool if s.family in a.families]
if len(pool) < a.rounds * a.batch:
    raise SystemExit(
        f"pool has {len(pool)} scenarios but the run needs {a.rounds * a.batch} per arm; "
        "samplers draw without replacement, so lower --rounds or --batch")
print(f"pool: {len(pool)} scenarios, {len({s.cell for s in pool})} cells", flush=True)
print(f"seeds: samplers {a.seed}, lerobot-eval {a.eval_seed}", flush=True)

from redqueen.lerobot_hooks import install, set_recorder  # noqa: E402  (after the task rewrite)

root = Path(a.out)
meta = {"experiment": "E2", "split": a.split, "suite": a.suite, "seed": a.seed, "eval_seed": a.eval_seed,
        "k_samples": a.k_samples, "stable_steps": a.stable_steps,
        "clean_language": not a.raw_language, "original_language": False, "original_tasks": False,
        "n_action_steps": a.nas,
        "rounds": a.rounds, "batch": a.batch, "pool_size": len(pool)}
arms = {}
for name in a.arms:
    cls = ThompsonAdversary if name == "adversary" else UniformSampler
    rec = EpisodeRecorder(root / name, {**meta, "arm": name}, hold=a.stable_steps)
    arms[name] = {"sampler": cls(pool, seed=a.seed), "rec": rec, "seen": 0}
(root / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

install(next(iter(arms.values()))["rec"], k_samples=a.k_samples)
(eval_entry,) = [e for e in entry_points(group="console_scripts") if e.name == "lerobot-eval"]
lerobot_eval = eval_entry.load()


def run(ids: list[int], out_dir: Path, rec: EpisodeRecorder) -> None:
    args = [
        f"--policy.path={a.policy_path}",
        f"--policy.n_action_steps={a.nas}",
        "--env.type=libero_plus",
        f"--env.task={a.suite}",
        "--env.task_ids=[" + ",".join(str(i) for i in ids) + "]",
        "--eval.n_episodes=1",
        "--eval.batch_size=1",
        "--eval.use_async_envs=false",
        f"--seed={a.eval_seed}",
    ]
    rec.run_meta["lerobot_args"] = " ".join(args)  # on every row of this round, as run_eval.py logs it
    sys.argv = ["lerobot-eval", *args, f"--output_dir={out_dir}"]
    lerobot_eval()


def collect(arm: dict) -> list[dict]:
    """New episode rows since the last round, flushing the round's final episode first."""
    arm["rec"].finish()
    path = Path(arm["rec"].dir) / "episodes.jsonl"
    rows = [json.loads(line) for line in open(path)] if path.exists() else []
    new, arm["seen"] = rows[arm["seen"]:], len(rows)
    return new


for r in range(a.rounds):
    for name, arm in arms.items():
        batch = arm["sampler"].propose(a.batch)
        if not batch:
            print(f"round {r} {name}: pool exhausted", flush=True)
            continue
        arm["rec"].run_meta["round"] = r
        set_recorder(arm["rec"])
        t0 = time.time()
        run([s.registry_index for s in batch], Path(a.out) / name / f"lerobot/round{r}", arm["rec"])
        rows = collect(arm)
        # Mis-attributed outcomes would quietly corrupt the adversary's posterior.
        for row, scenario in zip(rows, match_round_rows(batch, rows, f"round {r} {name}"), strict=True):
            arm["sampler"].update(scenario.key, valid=row["valid"], failed=not row["success"])
        st = arm["sampler"]
        print(f"round {r} {name}: {st.valid_failures()} valid failures in "
              f"{st.failing_cells()} cells, {time.time() - t0:.0f}s", flush=True)
    for name, arm in arms.items():
        (root / name / "sampler_stats.json").write_text(json.dumps(
            {f"{c.family}|L{c.level}": vars(s) for c, s in arm["sampler"].stats.items()}, indent=2) + "\n")

for arm in arms.values():
    arm["rec"].finish()
print("done. analyse with: python scripts/analyze_search.py " + str(root), flush=True)
