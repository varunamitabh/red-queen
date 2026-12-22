#!/usr/bin/env bash
# Logged rollouts (the input to E0 and E1). Splits the selected variants across a job array.
#   sbatch <account/partition/GPU flags> --array=0-1 --export=ALL,RQ_ROOT=$RQ_ROOT,SPLIT=loop_pool,N=400 \
#          scripts/hpc/rollout.sbatch
# Env vars: SPLIT (loop_pool|validation), N (variants, or "all"), SEED (sample seed, default 0),
#           NAS (n_action_steps, default 10), K (chunks sampled per call, default 4), TAG (run name).
# Each array task writes $RQ_OUT/rollouts/$TAG/shard<i>/episodes.jsonl and resumes nothing:
# resubmitting a shard starts it over in a fresh directory.
#SBATCH --job-name=rq-roll
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%A_%a.out
set -euo pipefail
export RQ_OFFLINE=1
source scripts/hpc/env.sh

SPLIT=${SPLIT:-loop_pool}; N=${N:-400}; SEED=${SEED:-0}; NAS=${NAS:-10}; K=${K:-4}
TAG=${TAG:-${SPLIT}_n${N}_s${SEED}_nas${NAS}_k${K}}
I=${SLURM_ARRAY_TASK_ID:-0}; NS=${SLURM_ARRAY_TASK_COUNT:-1}
SAMPLE=(--split "$SPLIT" --seed "$SEED" --shard "$I/$NS")
if [ "$N" = all ]; then SAMPLE+=(--n-all); else SAMPLE+=(--n "$N"); fi
IDS=$(python scripts/sample_ids.py "${SAMPLE[@]}")
DIR="$RQ_OUT/rollouts/$TAG/shard$I"
[ -e "$DIR/episodes.jsonl" ] && DIR="$DIR.$(date +%s)"
mkdir -p "$DIR"
echo "shard $I/$NS: $(echo "$IDS" | tr -cd ',' | wc -c | awk '{print $1+1}') variants -> $DIR"
python scripts/sample_ids.py "${SAMPLE[@]}" --table > "$DIR/variants.tsv"

SECONDS=0
python scripts/hpc/run_eval.py --log-dir "$DIR" --k-samples "$K" --run-tag "$TAG" \
  --policy.path=HuggingFaceVLA/smolvla_libero \
  --policy.n_action_steps="$NAS" \
  --env.type=libero_plus \
  --env.task=libero_10 \
  --env.task_ids="$IDS" \
  --eval.n_episodes=1 \
  --output_dir="$DIR/lerobot" > "$DIR/eval.log" 2>&1 || { tail -60 "$DIR/eval.log"; exit 1; }
echo "wall=${SECONDS}s"
grep -m2 "clean-language\|red-queen logging" "$DIR/eval.log" || true  # banner lines are informational; absence is not an error
python scripts/check_logs.py "$DIR"   # a failed check fails the job (set -e)
python scripts/summarize_rollouts.py "$DIR"
