#!/usr/bin/env bash
# Logged rollouts (the input to E0 and E1). Splits the drawn variants across NSHARDS shards.
#   sbatch <account/partition/GPU flags> --array=0-1 --export=ALL,RQ_ROOT=$RQ_ROOT,NSHARDS=2,N=all,TAG=<name> \
#          scripts/hpc/rollout.sbatch
# Env vars: NSHARDS (shards in the whole run; required for a job array, 1 without one), SPLIT (loop_pool|validation),
#           N (variants over all shards, or "all"; more than can be drawn stops the job; the scenarios with defective
#           instructions are never drawn),
#           SEED (sample seed, default 0), EVAL_SEED (lerobot-eval --seed, default 1000),
#           NAS (n_action_steps, default 10), K (chunks sampled per call, default 4), TAG (run name).
# Array task i runs shard i and writes $RQ_OUT/rollouts/$TAG/shard<i>/: episodes.jsonl, ids.json, variants.tsv,
# run.txt (commit and settings). A shard never resumes and never writes into an existing directory. To run one shard
# again, move its directory out of $RQ_OUT/rollouts/$TAG and resubmit --array=<i> with the same settings and commit.
#SBATCH --job-name=rq-roll
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%A_%a.out
set -euo pipefail
export RQ_OFFLINE=1
source scripts/hpc/env.sh

SPLIT=${SPLIT:-loop_pool}; N=${N:-400}; SEED=${SEED:-0}; NAS=${NAS:-10}; K=${K:-4}; EVAL_SEED=${EVAL_SEED:-1000}
STABLE_STEPS=10
TAG=${TAG:-${SPLIT}_n${N}_s${SEED}_nas${NAS}_k${K}}

die() { echo "$*" >&2; exit 1; }
# Never SLURM_ARRAY_TASK_COUNT: it counts the tasks of this submission, so one resubmitted shard would see 1.
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
  : "${NSHARDS:?set NSHARDS to the number of shards in the whole run}"
elif [ "${NSHARDS:-1}" != 1 ]; then
  die "NSHARDS=$NSHARDS without a job array would run shard 0 only: submit with --array"
fi
I=${SLURM_ARRAY_TASK_ID:-0}; NSHARDS=${NSHARDS:-1}
[[ $NSHARDS =~ ^[1-9][0-9]*$ ]] || die "NSHARDS=$NSHARDS is not a positive integer"
[ "$I" -lt "$NSHARDS" ] || die "shard $I is outside NSHARDS=$NSHARDS"
DIR="$RQ_OUT/rollouts/$TAG/shard$I"
[ ! -e "$DIR" ] || die "$DIR exists: move it out of $RQ_OUT/rollouts/$TAG (every episodes.jsonl there is pooled)" \
  "or choose another TAG"

SAMPLE=(--split "$SPLIT" --seed "$SEED" --shard "$I/$NSHARDS" --drop-defective)
if [ "$N" = all ]; then SAMPLE+=(--n-all); else SAMPLE+=(--n "$N"); fi
IDS=$(python scripts/sample_ids.py "${SAMPLE[@]}")   # lists the dropped ids on stderr
NIDS=$(tr -d '[]' <<< "$IDS" | tr ',' '\n' | grep -c .) || true  # grep -c exits 1 when it counts 0
[ "$NIDS" -gt 0 ] || die "shard $I of $NSHARDS has no variants (N=$N)"
COMMIT=$(git rev-parse HEAD)
CHANGED=$(git status --porcelain --untracked-files=no)
LEROBOT=$(git -C "$RQ_SRC/lerobot" rev-parse HEAD)

mkdir -p "$RQ_OUT/rollouts/$TAG"
mkdir "$DIR"   # without -p: fails rather than share a directory with another run
echo "$IDS" > "$DIR/ids.json"
{
  echo "run dir: $DIR"
  echo "submit dir: $(pwd -P)"
  echo "commit: $COMMIT"
  echo "uncommitted changes to tracked files: ${CHANGED:-none}"
  echo "lerobot commit: $LEROBOT"
  echo "split: $SPLIT"
  echo "n requested: $N"
  echo "shard: $I of $NSHARDS"
  echo "variants in this shard: $NIDS"
  echo "sample seed: $SEED"
  echo "eval seed: $EVAL_SEED"
  echo "n_action_steps: $NAS"
  echo "K: $K"
  echo "stable steps: $STABLE_STEPS"
} > "$DIR/run.txt"
cat "$DIR/run.txt"
python scripts/sample_ids.py "${SAMPLE[@]}" --table > "$DIR/variants.tsv"

SECONDS=0
python scripts/hpc/run_eval.py --log-dir "$DIR" --k-samples "$K" --stable-steps "$STABLE_STEPS" --run-tag "$TAG" \
  --experiment E1 \
  --policy.path=HuggingFaceVLA/smolvla_libero \
  --policy.n_action_steps="$NAS" \
  --env.type=libero_plus \
  --env.task=libero_10 \
  --env.task_ids="$IDS" \
  --eval.n_episodes=1 \
  --seed="$EVAL_SEED" \
  --output_dir="$DIR/lerobot" > "$DIR/eval.log" 2>&1 || { tail -60 "$DIR/eval.log"; exit 1; }
echo "wall=${SECONDS}s"
grep -m2 "clean-language\|red-queen logging" "$DIR/eval.log" || true  # banner lines are informational; absence is not an error
python scripts/check_logs.py "$DIR"   # a failed check fails the job (set -e)
python scripts/summarize_rollouts.py "$DIR"
