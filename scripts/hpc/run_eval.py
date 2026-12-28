"""lerobot-eval with the Red Queen protocol applied in-process.

  python scripts/hpc/run_eval.py [--raw-language | --original-language] [--original-tasks] [--log-dir DIR]
                                 [--k-samples 4] [--stable-steps 10] [--run-tag TAG] [--experiment NAME]
                                 <lerobot-eval arguments>

Defaults, and why:
* Instructions are cleaned. LIBERO-plus builds most instructions from file names and leaves
  the perturbation suffix in ("... table 1", "... view 0 0 100 0 0 initstate 441"); with it,
  SmolVLA scored 2/20 on easy LIBERO-Object variants, without it 15/20. --raw-language opts out.
* Language Instructions variants keep their reworded text. --original-language gives them their base
  task's instruction instead (T2); it needs cleaning, so it is refused with --raw-language.
* --original-tasks (E0) registers the 10 original LIBERO tasks of the suite named by --env.task= in place
  of its variants. It is refused with --original-language (there is no variant to reword), and with --log-dir
  it needs --policy.n_action_steps=, which every row then records.
* Environments run in-process (--eval.use_async_envs=false) so the patches reach them.
* With --log-dir: one env at a time (--eval.batch_size=1), stable success over --stable-steps
  steps replaces LIBERO's first-frame success, K action chunks are sampled per policy call,
  and every episode is written to DIR/episodes/ and DIR/episodes.jsonl.
* A --seed=N given to lerobot-eval is recorded on every row as eval_seed. --experiment NAME is recorded
  too; check_logs.py requires the seed on rows marked E1. A --policy.n_action_steps=N is recorded as
  n_action_steps.
"""
import argparse
import json
import sys
from importlib.metadata import entry_points

ap = argparse.ArgumentParser(add_help=False)
ap.add_argument("--raw-language", action="store_true")
ap.add_argument("--original-language", action="store_true")
ap.add_argument("--original-tasks", action="store_true")
ap.add_argument("--log-dir")
ap.add_argument("--k-samples", type=int, default=4)
ap.add_argument("--stable-steps", type=int, default=10)
ap.add_argument("--run-tag", default="")
ap.add_argument("--experiment")
ours, args = ap.parse_known_args()
if ours.original_language and ours.raw_language:
    ap.error("--original-language cannot be combined with --raw-language")
if ours.original_language and ours.original_tasks:
    ap.error("--original-language cannot be combined with --original-tasks")


def _set(flag: str, value: str) -> None:
    global args
    args = [a for a in args if not a.startswith(flag + "=")] + [f"{flag}={value}"]


_set("--eval.use_async_envs", "false")

if ours.original_tasks:
    from redqueen.originals import register_original_tasks

    suites = [a.removeprefix("--env.task=") for a in args if a.startswith("--env.task=")]
    if len(suites) != 1:
        ap.error("--original-tasks needs exactly one --env.task=<suite>")
    if ours.log_dir and not any(a.startswith("--policy.n_action_steps=") for a in args):
        ap.error("--original-tasks with --log-dir needs --policy.n_action_steps=, which every row records")
    register_original_tasks(suites[0])
    print(f"original-tasks: {suites[0]} holds its original tasks in place of its variants", flush=True)

if not ours.raw_language:
    from redqueen.language import rewrite_libero_tasks

    changed = rewrite_libero_tasks(original_language=ours.original_language)
    note = " (Language variants get their base instruction)" if ours.original_language else ""
    print(f"clean-language: rewrote {changed} instructions{note}", flush=True)

if ours.log_dir:
    from redqueen.lerobot_hooks import install
    from redqueen.recorder import EpisodeRecorder

    _set("--eval.batch_size", "1")
    meta = {"run_tag": ours.run_tag, "k_samples": ours.k_samples, "stable_steps": ours.stable_steps,
            "clean_language": not ours.raw_language, "original_language": ours.original_language,
            "original_tasks": ours.original_tasks,
            "lerobot_args": " ".join(a for a in args if not a.startswith("--output_dir"))}
    if ours.experiment:
        meta["experiment"] = ours.experiment
    for a in args:
        if a.startswith("--seed="):
            meta["eval_seed"] = int(a.removeprefix("--seed="))
        if a.startswith("--policy.n_action_steps="):
            meta["n_action_steps"] = int(a.removeprefix("--policy.n_action_steps="))
    rec = EpisodeRecorder(ours.log_dir, meta, hold=ours.stable_steps)
    install(rec, k_samples=ours.k_samples)
    print("red-queen logging:", json.dumps(meta), flush=True)

(main,) = [e for e in entry_points(group="console_scripts") if e.name == "lerobot-eval"]
sys.argv = ["lerobot-eval", *args]
try:
    code = main.load()()
finally:
    if ours.log_dir:
        rec.finish()
sys.exit(code)
