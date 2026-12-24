#!/usr/bin/env bash
# E2: adversary vs uniform sampling on the same episode budget.
#   sbatch <account/partition/GPU flags> --export=ALL,RQ_ROOT=$RQ_ROOT,ROUNDS=10,BATCH=20 \
#          scripts/hpc/search.sbatch
# Env vars: ROUNDS (default 10), BATCH (episodes per arm per round, default 20),
#           SEED (the samplers, 0), EVAL_SEED (lerobot-eval --seed, the same in every call, 1000),
#           NAS (n_action_steps, 10), K (chunks per call, 4), TAG (run name), SUITE (libero_10),
#           ARMS ("adversary uniform").
# Budget: ROUNDS x BATCH episodes per arm, so 10 x 20 is 400 episodes in all, about 3 h at
# 27 s per episode plus one policy build per round per arm.
#SBATCH --job-name=rq-search
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
export RQ_OFFLINE=1
source scripts/hpc/env.sh

ROUNDS=${ROUNDS:-10}; BATCH=${BATCH:-20}; SEED=${SEED:-0}; NAS=${NAS:-10}; K=${K:-4}
EVAL_SEED=${EVAL_SEED:-1000}
SUITE=${SUITE:-libero_10}; ARMS=${ARMS:-"adversary uniform"}
TAG=${TAG:-e2_r${ROUNDS}_b${BATCH}_s${SEED}_nas${NAS}}
DIR="$RQ_OUT/search/$TAG"
[ -e "$DIR/meta.json" ] && DIR="$DIR.$(date +%s)"   # never write into a finished run
mkdir -p "$DIR"
echo "E2: $ROUNDS rounds x $BATCH episodes per arm ($ARMS) -> $DIR"

SECONDS=0
# shellcheck disable=SC2086  # ARMS is a deliberate word list
python scripts/hpc/search.py --out "$DIR" --rounds "$ROUNDS" --batch "$BATCH" \
  --seed "$SEED" --eval-seed "$EVAL_SEED" --suite "$SUITE" --arms $ARMS \
  --nas "$NAS" --k-samples "$K" > "$DIR/search.log" 2>&1 \
  || { tail -60 "$DIR/search.log"; exit 1; }
echo "wall=${SECONDS}s"
grep -E "^(excluded|pool|seeds|round|clean-language)" "$DIR/search.log" || true  # banner lines are informational; absence is not an error

# Every arm is checked and the analysis always runs, then a failed check fails the job.
FAILED_ARMS=""
for ARM in $ARMS; do python scripts/check_logs.py "$DIR/$ARM" || FAILED_ARMS="$FAILED_ARMS $ARM"; done
python scripts/analyze_search.py "$DIR"
[ -z "$FAILED_ARMS" ] || { echo "check_logs.py failed for:$FAILED_ARMS ($DIR)" >&2; exit 1; }
