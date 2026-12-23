#!/usr/bin/env bash
# T2: does rewording the instruction cost success? Runs the same Language Instructions scenarios twice, with
# the reworded text and with the base task's original text, and compares them (scripts/compare_language.py).
#   sbatch <account/partition/GPU flags> --export=ALL,RQ_ROOT=$RQ_ROOT,N=60 scripts/hpc/language_check.sbatch
# Env vars: N (scenarios per arm, a multiple of 10, default 60), SAMPLE_SEED (which variants are drawn,
# default 1), EVAL_SEED (lerobot-eval --seed, the same in both arms, default 1000), TAG (run name).
# The rest of the protocol is fixed below. Both arms are hooked.
# Everything goes to $RQ_OUT/language_check/$TAG; if that exists, a timestamp is appended.
# Budget: 2 x N episodes at about 31 s plus two model loads, about 1 h 15 min for N=60.
#SBATCH --job-name=rq-langcheck
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
export RQ_OFFLINE=1
source scripts/hpc/env.sh

N=${N:-60}; SAMPLE_SEED=${SAMPLE_SEED:-1}; EVAL_SEED=${EVAL_SEED:-1000}
NAS=10; K=4; STABLE_STEPS=10
TAG=${TAG:-n${N}_ss${SAMPLE_SEED}_es${EVAL_SEED}}

# Drawn once, before any directory exists, so a refused N leaves nothing behind.
IDS=$(python scripts/language_ids.py --n "$N" --seed "$SAMPLE_SEED")
NIDS=$(echo "$IDS" | tr -d '[]' | tr ',' '\n' | grep -c .) || true  # grep -c exits 1 when it counts 0
[ "$NIDS" = "$N" ] || { echo "the draw returned $NIDS ids, asked for N=$N" >&2; exit 1; }

DIR="$RQ_OUT/language_check/$TAG"
[ -e "$DIR" ] && DIR="$DIR.$(date +%s)"
mkdir -p "$RQ_OUT/language_check"
mkdir "$DIR"   # without -p: fails rather than share a directory with another run
echo "$IDS" > "$DIR/ids.json"   # both arms ran exactly this list; the analysis checks it

COMMIT=$(git rev-parse HEAD)
CHANGED=$(git status --porcelain --untracked-files=no)
LEROBOT=$(git -C "$RQ_SRC/lerobot" rev-parse HEAD)
{
  echo "run dir: $DIR"
  echo "submit dir: $(pwd -P)"   # physical, like the import path compare_language.py prints
  echo "commit: $COMMIT"
  echo "uncommitted changes to tracked files: ${CHANGED:-none}"
  echo "lerobot commit: $LEROBOT"
  echo "n requested: $N"
  echo "sample seed: $SAMPLE_SEED"
  echo "eval seed: $EVAL_SEED"
  echo "n_action_steps: $NAS"
  echo "K: $K"
  echo "stable steps: $STABLE_STEPS"
} > "$DIR/run.txt"
cat "$DIR/run.txt"

run() {  # arm name, then the arm's own run_eval.py flag if any; everything else is the same in both
  local arm=$1; shift
  mkdir "$DIR/$arm"
  SECONDS=0
  python scripts/hpc/run_eval.py "$@" \
    --log-dir "$DIR/$arm" --k-samples "$K" --stable-steps "$STABLE_STEPS" --run-tag "$(basename "$DIR")" \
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
  # For the reader: which text each arm was given, and that the hooks were on in both.
  grep -E "^(clean-language|red-queen logging)" "$DIR/$arm/eval.log" | sed "s/^/$arm: /" || true  # absence shows in the output
}
run reworded
run original --original-language

# The analysis runs even if a log check fails; any failure fails the job.
FAILED=""
for arm in reworded original; do
  python scripts/check_logs.py "$DIR/$arm" > "$DIR/check_logs_$arm.txt" 2>&1 || FAILED="$FAILED check_logs.py($arm)"
  echo "$arm log check:"
  sed -n '/^checked /,$p' "$DIR/check_logs_$arm.txt"   # episodes checked, verdict and any problem lines
  case "$FAILED" in *"($arm)"*) tail -20 "$DIR/check_logs_$arm.txt";; esac   # a traceback, if it died early
done
python scripts/compare_language.py "$DIR" > "$DIR/compare.txt" 2>&1 || FAILED="$FAILED compare_language.py"
cat "$DIR/compare.txt"
[ -z "$FAILED" ] || { echo "FAILED:$FAILED ($DIR)" >&2; exit 1; }
echo "job OK: $DIR"
