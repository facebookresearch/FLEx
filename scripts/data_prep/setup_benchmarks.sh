#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

# Fetch the two benchmark repositories that IFBench and LiveCodeBench need.
#
# These are not vendored and not pip-installable: both graders are imported by
# path, so the checkouts have to exist on disk.
#
#   IFBench         clone only.  The problems ship inside the repo
#                   (data/IFBench_test.jsonl) and the constraint checkers come
#                   from the same tree (instructions_registry).
#   LiveCodeBench   clone AND a dataset download.  The repo provides the
#                   grader (lcb_runner); the problems come from the
#                   livecodebench/code_generation_lite dataset on HuggingFace.
#
# Both are pinned to the revisions the published results were produced with.
# Grading is sensitive to these: IFBench's checkers decide what counts as
# following an instruction, and lcb_runner decides what counts as a passing
# program. A later revision can silently shift scores.
#
# Usage:
#   bash scripts/data_prep/setup_benchmarks.sh
#   IFBENCH_DIR=/shared/IFBench LCB_DIR=/shared/LiveCodeBench bash ...
set -euo pipefail

FLEX_ROOT="${FLEX_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
IFBENCH_DIR="${IFBENCH_DIR:-$FLEX_ROOT/IFBench}"
LCB_DIR="${LCB_DIR:-$FLEX_ROOT/LiveCodeBench}"

IFBENCH_URL="https://github.com/allenai/IFBench.git"
IFBENCH_REV="1091c4c3de6c1f6ed12c012ed68f11ea450b0117"   # 2026-05-04
LCB_URL="https://github.com/LiveCodeBench/LiveCodeBench.git"
LCB_REV="28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24"       # 2025-07-15

clone_at() {  # $1=url $2=dir $3=rev $4=label
  local url="$1" dir="$2" rev="$3" label="$4"
  if [ -d "$dir/.git" ]; then
    local have
    have="$(git -C "$dir" rev-parse HEAD)"
    if [ "$have" = "$rev" ]; then
      echo "[$label] already at $rev"
      return
    fi
    echo "[$label] $dir is at $have, pinning to $rev"
    git -C "$dir" fetch --quiet origin "$rev" || git -C "$dir" fetch --quiet origin
    git -C "$dir" checkout --quiet "$rev"
    return
  fi
  echo "[$label] cloning $url -> $dir"
  git clone --quiet "$url" "$dir"
  git -C "$dir" checkout --quiet "$rev"
  echo "[$label] pinned to $rev"
}

# Use the interpreter the project runs under, not whatever `python` resolves to.
PYTHON="${PYTHON:-$([ -x "$FLEX_ROOT/venv/bin/python" ] && echo "$FLEX_ROOT/venv/bin/python" || echo python3)}"

clone_at "$IFBENCH_URL" "$IFBENCH_DIR" "$IFBENCH_REV" IFBench
clone_at "$LCB_URL"     "$LCB_DIR"     "$LCB_REV"     LiveCodeBench

# IFBench's constraint checkers pull in nltk and friends. They are imported
# lazily at grading time, so a missing one does not surface until after a full
# generation pass -- install them up front. Not in requirements.txt because the
# list belongs to the pinned IFBench revision, not to FLEx.
if [ -f "$IFBENCH_DIR/requirements.txt" ]; then
  echo "[IFBench] installing grader dependencies (via $PYTHON)"
  "$PYTHON" -m pip install --quiet -r "$IFBENCH_DIR/requirements.txt"
else
  echo "[IFBench] WARNING: no requirements.txt at $IFBENCH_DIR; the grader may" >&2
  echo "[IFBench]          fail at import time on a missing dependency." >&2
fi

# LiveCodeBench problems live on the Hub, not in the repo.
echo "[LiveCodeBench] fetching code_generation_lite (via $PYTHON)"
if ! "$PYTHON" - <<'PY'
import sys
try:
    from huggingface_hub import snapshot_download
    p = snapshot_download("livecodebench/code_generation_lite", repo_type="dataset")
    print(f"[LiveCodeBench] dataset at {p}")
except Exception as e:
    print(f"[LiveCodeBench] download failed: {type(e).__name__}: {e}", file=sys.stderr)
    sys.exit(1)
PY
then
  cat >&2 <<'MSG'

[LiveCodeBench] Could not fetch the dataset. The clones above are fine; only
the problem set is missing. Common causes: no network egress, or a HuggingFace
token is required. Fetch it on a machine with access and point at it with:

    export HF_HOME=/path/to/huggingface      # cache root, or
    export LCB_CACHE_DIR=/path/to/snapshot   # a specific snapshot directory

then re-run  python scripts/data_prep/build_lcb_v6.py
MSG
  exit 1
fi

echo
echo "Done. Now build the evaluation sets:"
echo "  python scripts/data_prep/prep_ifbench.py     # -> data/ifbench_test.jsonl"
echo "  python scripts/data_prep/build_lcb_v6.py     # -> data/livecodebench_v6_1055.jsonl"
