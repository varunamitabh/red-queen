#!/usr/bin/env bash
# T1: do the logging hooks change the success rate? Runs the same scenarios twice, without and then
# with the hooks, and compares them pair by pair (scripts/compare_hooks.py).
#   sbatch <account/partition/GPU flags> --export=ALL,RQ_ROOT=$RQ_ROOT,N=100 scripts/hpc/hook_check.sbatch
# Env vars: N (loop-pool variants, default 100), SAMPLE_SEED (which variants are drawn, default 1, so not
# the SEED=0 draw already studied), EVAL_SEED (lerobot-eval --seed, the same in both arms, default 1000),
# TAG (run name). The rest of the protocol is fixed below.
# Everything goes to $RQ_OUT/hook_check/$TAG; if that exists, a timestamp is appended.
# Budget: 2 x N episodes at about 31 s plus two model loads, under 2 h for N=100.
#SBATCH --job-name=rq-hookcheck
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
export RQ_OFFLINE=1
source scripts/hpc/env.sh

N=${N:-100}; SAMPLE_SEED=${SAMPLE_SEED:-1}; EVAL_SEED=${EVAL_SEED:-1000}
NAS=10; K=4; STABLE_STEPS=10
TAG=${TAG:-n${N}_ss${SAMPLE_SEED}_es${EVAL_SEED}}
DIR="$RQ_OUT/hook_check/$TAG"
[ -e "$DIR" ] && DIR="$DIR.$(date +%s)"
mkdir -p "$RQ_OUT/hook_check"
mkdir "$DIR"   # without -p: fails rather than share a directory with another run

COMMIT=$(git rev-parse HEAD)
CHANGED=$(git status --porcelain --untracked-files=no)
LEROBOT=$(git -C "$RQ_SRC/lerobot" rev-parse HEAD)
{
  echo "run dir: $DIR"
  echo "submit dir: $(pwd -P)"   # physical, like the import path compare_hooks.py prints
  echo "commit: $COMMIT"
  echo "uncommitted changes to tracked files: ${CHANGED:-none}"
  echo "lerobot commit: $LEROBOT"
  echo "n requested: $N"
  echo "sample seed: $SAMPLE_SEED"
  echo "eval seed: $EVAL_SEED"
  echo "n_action_steps: $NAS"
  echo "K (hooked arm): $K"
  echo "stable steps (hooked arm): $STABLE_STEPS"
} > "$DIR/run.txt"
cat "$DIR/run.txt"

# Drawn once. Both arms and the analysis read this file, never the sampler again.
python scripts/sample_ids.py --split loop_pool --n "$N" --seed "$SAMPLE_SEED" > "$DIR/ids.json"
IDS=$(cat "$DIR/ids.json")
NIDS=$(tr -d '[]' < "$DIR/ids.json" | tr ',' '\n' | grep -c .) || true  # grep -c exits 1 when it counts 0
[ "$NIDS" = "$N" ] || { echo "the sampler returned $NIDS ids, asked for N=$N" >&2; exit 1; }

run() {  # arm name, then run_eval.py's own flags; both arms get exactly the flags written here
  local arm=$1; shift
  mkdir "$DIR/$arm"
  SECONDS=0
  python scripts/hpc/run_eval.py "$@" \
    --policy.path=HuggingFaceVLA/smolvla_libero \
    --policy.n_action_steps="$NAS" \
    --env.type=libero_plus \
    --env.task=libero_10 \
    --env.task_ids="$IDS" \
    --eval.batch_size=1 \
    --eval.n_episodes=1 \
    --seed="$EVAL_SEED" \
    --output_dir="$DIR/$arm/lerobot" > "$DIR/$arm/eval.log" 2>&1 || { tail -60 "$DIR/$arm/eval.log"; exit 1; }
  echo "$arm arm done, wall=${SECONDS}s"
  # For the reader: cleaning must be on in both arms, the hooks only in the hooked one.
  grep -E "^(clean-language|red-queen logging)" "$DIR/$arm/eval.log" | sed "s/^/$arm: /" || true  # absence shows in the output
}
run unhooked
run hooked --log-dir "$DIR/hooked" --k-samples "$K" --stable-steps "$STABLE_STEPS" --run-tag "$(basename "$DIR")"

# The analysis runs even if the log check fails; either failure fails the job.
FAILED=""
python scripts/check_logs.py "$DIR/hooked" > "$DIR/check_logs.txt" 2>&1 || FAILED="check_logs.py"
sed -n '/^checked /,$p' "$DIR/check_logs.txt"   # episodes checked, verdict and any problem lines
[ -z "$FAILED" ] || tail -20 "$DIR/check_logs.txt"   # a traceback, if it died before the verdict
python scripts/compare_hooks.py "$DIR" > "$DIR/compare.txt" 2>&1 || FAILED="$FAILED compare_hooks.py"
cat "$DIR/compare.txt"
[ -z "$FAILED" ] || { echo "FAILED: $FAILED ($DIR)" >&2; exit 1; }
echo "job OK: $DIR"
