"""lerobot-eval with the Red Queen protocol applied in-process.

  python scripts/hpc/run_eval.py [--raw-language] [--log-dir DIR] [--k-samples 4]
                                 [--stable-steps 10] [--run-tag TAG] <lerobot-eval arguments>

Defaults, and why:
* Instructions are cleaned. LIBERO-plus builds most instructions from file names and leaves
  the perturbation suffix in ("... table 1", "... view 0 0 100 0 0 initstate 441"); with it,
  SmolVLA scored 2/20 on easy LIBERO-Object variants, without it 15/20. --raw-language opts out.
* Environments run in-process (--eval.use_async_envs=false) so the patches reach them.
* With --log-dir: one env at a time (--eval.batch_size=1), stable success over --stable-steps
  steps replaces LIBERO's first-frame success, K action chunks are sampled per policy call,
  and every episode is written to DIR/episodes/ and DIR/episodes.jsonl.
"""
import argparse
import json
import sys
from importlib.metadata import entry_points

ap = argparse.ArgumentParser(add_help=False)
ap.add_argument("--raw-language", action="store_true")
ap.add_argument("--log-dir")
ap.add_argument("--k-samples", type=int, default=4)
ap.add_argument("--stable-steps", type=int, default=10)
ap.add_argument("--run-tag", default="")
ours, args = ap.parse_known_args()


def _set(flag: str, value: str) -> None:
    global args
    args = [a for a in args if not a.startswith(flag + "=")] + [f"{flag}={value}"]


_set("--eval.use_async_envs", "false")

if not ours.raw_language:
    import libero.libero.benchmark as bench

    from redqueen.language import clean_instruction

    changed = 0
    for tasks in bench.task_maps.values():
        for name, task in list(tasks.items()):
            text = clean_instruction(name)
            if text is not None and text != task.language:
                tasks[name] = task._replace(language=text)
                changed += 1
    print(f"clean-language: rewrote {changed} instructions", flush=True)

if ours.log_dir:
    from redqueen.lerobot_hooks import install
    from redqueen.recorder import EpisodeRecorder

    _set("--eval.batch_size", "1")
    meta = {"run_tag": ours.run_tag, "k_samples": ours.k_samples, "stable_steps": ours.stable_steps,
            "clean_language": not ours.raw_language,
            "lerobot_args": " ".join(a for a in args if not a.startswith("--output_dir"))}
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
