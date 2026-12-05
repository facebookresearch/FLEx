#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

# Submit a file of run_eval.py commands to Slurm as a job array, one task per
# line. Deliberately generic: only portable sbatch options are used, and every
# resource knob is an environment variable with a conservative default.
#
#   bash scripts/launch/submit.sh runs.txt
#   GPUS=2 TIME=08:00:00 PARTITION=gpu bash scripts/launch/submit.sh runs.txt
#   DRYRUN=1 bash scripts/launch/submit.sh runs.txt
#
# Generate the command file with scripts/launch/make_runs.py, or write it by
# hand — one complete shell command per line, blank lines and # ignored.
#
# To run without Slurm, just execute the file:
#   bash runs.txt           # sequentially
#   parallel -j4 < runs.txt
set -euo pipefail

RUNS="${1:?usage: submit.sh <runs-file>}"
[ -f "$RUNS" ] || { echo "no such file: $RUNS" >&2; exit 1; }

FLEX_ROOT="${FLEX_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"

# --- resources (override any of these) ---------------------------------------
JOB_NAME="${JOB_NAME:-flex}"
GPUS="${GPUS:-1}"                  # GPUs per task; must be >= --tp in the command
CPUS="${CPUS:-8}"
MEM="${MEM:-64G}"
TIME="${TIME:-24:00:00}"
LOG_DIR="${LOG_DIR:-$FLEX_ROOT/logs}"
MAX_PARALLEL="${MAX_PARALLEL:-}"   # e.g. 8 to cap concurrent array tasks

# Site-specific; unset means "do not pass the flag", which is right on
# clusters that have no partitions, no accounting, or no QOS tiers.
PARTITION="${PARTITION:-}"
ACCOUNT="${ACCOUNT:-${SLURM_ACCOUNT:-}}"
QOS="${QOS:-}"

# How GPUs are requested varies by site: most clusters take --gpus-per-task,
# older ones only understand --gres=gpu:N. Set GPU_FLAG to override.
GPU_FLAG="${GPU_FLAG:---gpus-per-task=$GPUS}"

mkdir -p "$LOG_DIR"

# Strip blanks and comments so array indices line up with real commands.
# Stage under LOG_DIR, not mktemp's default: compute nodes have to read this
# after the job is dequeued, and /tmp is node-local on most clusters. The
# staged copy must also outlive the queued array, so it is not cleaned up here.
WORK="$(mktemp -d "$LOG_DIR/submit.XXXXXX")"
grep -vE '^\s*(#|$)' "$RUNS" > "$WORK/runs"
N=$(wc -l < "$WORK/runs")
[ "$N" -gt 0 ] || { echo "no commands in $RUNS" >&2; exit 1; }

RUNNER="$WORK/runner.sh"
cat > "$RUNNER" <<RUNNER_EOF
#!/usr/bin/env bash
set -euo pipefail
source "$FLEX_ROOT/scripts/launch/activate_env.sh"
CMD=\$(sed -n "\${SLURM_ARRAY_TASK_ID}p" "$WORK/runs")
echo "[task \${SLURM_ARRAY_TASK_ID}/$N] \$CMD"
eval "\$CMD"
RUNNER_EOF
chmod +x "$RUNNER"

ARRAY="1-$N"
[ -n "$MAX_PARALLEL" ] && ARRAY="$ARRAY%$MAX_PARALLEL"

args=(
  --job-name="$JOB_NAME"
  --array="$ARRAY"
  --cpus-per-task="$CPUS"
  --mem="$MEM"
  --time="$TIME"
  --output="$LOG_DIR/${JOB_NAME}-%A_%a.out"
  --error="$LOG_DIR/${JOB_NAME}-%A_%a.err"
)
[ -n "$GPU_FLAG"  ] && args+=("$GPU_FLAG")
[ -n "$PARTITION" ] && args+=(--partition="$PARTITION")
[ -n "$ACCOUNT"   ] && args+=(--account="$ACCOUNT")
[ -n "$QOS"       ] && args+=(--qos="$QOS")

if [ "${DRYRUN:-0}" = "1" ]; then
  echo "sbatch ${args[*]} $RUNNER"
  echo "-- $N tasks, first command:"
  head -1 "$WORK/runs"
  exit 0
fi

sbatch "${args[@]}" "$RUNNER"
echo "submitted $N tasks; logs in $LOG_DIR"
