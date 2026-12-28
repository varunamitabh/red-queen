#!/usr/bin/env bash
# E0: does our setup reproduce the published SmolVLA numbers? (PLAN T6, D-13) The 40 original LIBERO tasks inside
# LIBERO-plus, hooks on, K=4, lerobot-eval --seed 1000. Eight array tasks, one arm and one suite each:
#   0-3  arm P: replan after every action (n_action_steps 1), 10 episodes per task
#   4-7  arm R: replan every 10 actions (n_action_steps 10), 30 episodes per task
#   within each arm: libero_spatial, libero_object, libero_goal, libero_10
#   sbatch <account/partition/GPU flags> --array=0-7 --export=ALL,RQ_ROOT=$RQ_ROOT scripts/hpc/e0.sbatch
# Env vars: N (episodes per task, replacing both 10 and 30; the trial uses 2),
#           TAG (run name; default e0, or e0_n$N when N is set).
# The rest of the protocol is fixed below. Episode i of a task starts from its stored start state i.
# Array task i writes $RQ_OUT/e0/$TAG/<arm>/<suite>/: episodes.jsonl, run.txt, eval.log. It never resumes and never
# writes into an existing directory. To run one again, move its directory away and resubmit --array=<i>.
# Longest task (arm P, libero_10): about 5 h if every episode fails (estimate).
#SBATCH --job-name=rq-e0
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%A_%a.out
set -euo pipefail
export RQ_OFFLINE=1
source scripts/hpc/env.sh

die() { echo "$*" >&2; exit 1; }
I=${SLURM_ARRAY_TASK_ID:?submit as a job array: --array=0-7}
[ "$I" -lt 8 ] || die "array task $I: e0.sbatch has tasks 0 to 7"
SUITES=(libero_spatial libero_object libero_goal libero_10)
SUITE=${SUITES[$((I % 4))]}
if [ "$I" -lt 4 ]; then ARM=P; NAS=1; EPISODES=10; else ARM=R; NAS=10; EPISODES=30; fi
EPISODES=${N:-$EPISODES}
[[ $EPISODES =~ ^[1-9][0-9]*$ ]] || die "N=$EPISODES is not a positive integer"
K=4; STABLE_STEPS=10; EVAL_SEED=1000
TAG=${TAG:-e0${N:+_n$N}}
DIR="$RQ_OUT/e0/$TAG/$ARM/$SUITE"
[ ! -e "$DIR" ] || die "$DIR exists: move it away or choose another TAG"
COMMIT=$(git rev-parse HEAD)
CHANGED=$(git status --porcelain --untracked-files=no)
LEROBOT=$(git -C "$RQ_SRC/lerobot" rev-parse HEAD)
LIBERO_PLUS=$(git -C "$RQ_SRC/LIBERO-plus" rev-parse HEAD)

mkdir -p "$RQ_OUT/e0/$TAG/$ARM"
mkdir "$DIR"   # without -p: fails rather than share a directory with another run
{
  echo "run dir: $DIR"
  echo "submit dir: $(pwd -P)"
  echo "commit: $COMMIT"
  echo "uncommitted changes to tracked files: ${CHANGED:-none}"
  echo "lerobot commit: $LEROBOT"
  echo "libero-plus commit: $LIBERO_PLUS"
  echo "arm: $ARM"
  echo "suite: $SUITE"
  echo "episodes per task: $EPISODES"
  echo "n_action_steps: $NAS"
  echo "K: $K"
  echo "stable steps: $STABLE_STEPS"
  echo "eval seed: $EVAL_SEED"
} > "$DIR/run.txt"
cat "$DIR/run.txt"

SECONDS=0
python scripts/hpc/run_eval.py --original-tasks --log-dir "$DIR" --k-samples "$K" --stable-steps "$STABLE_STEPS" \
  --run-tag "$TAG" --experiment E0 \
  --policy.path=HuggingFaceVLA/smolvla_libero \
  --policy.n_action_steps="$NAS" \
  --env.type=libero_plus \
  --env.task="$SUITE" \
  --env.task_ids="[0,1,2,3,4,5,6,7,8,9]" \
  --eval.batch_size=1 \
  --eval.n_episodes="$EPISODES" \
  --seed="$EVAL_SEED" \
  --output_dir="$DIR/lerobot" > "$DIR/eval.log" 2>&1 || { tail -60 "$DIR/eval.log"; exit 1; }
echo "wall=${SECONDS}s"
grep -E "^(original-tasks|clean-language|red-queen logging)" "$DIR/eval.log" || true  # banners, for the reader
python scripts/check_logs.py "$DIR"   # a failed check fails the job (set -e)
echo "job OK: $DIR"
