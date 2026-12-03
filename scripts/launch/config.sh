#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

# Paths and site settings, all environment-overridable.
# Write a .env at the repo root (git-ignored) to set any of them persistently.

if [ -z "${FLEX_ROOT:-}" ]; then
  FLEX_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fi
export FLEX_ROOT

[ -f "$FLEX_ROOT/.env" ] && . "$FLEX_ROOT/.env"

export MODELS_DIR="${MODELS_DIR:-$FLEX_ROOT/models}"
export DATA_DIR="${DATA_DIR:-$FLEX_ROOT/data}"
export LOGS_DIR="${LOGS_DIR:-$FLEX_ROOT/logs}"
export RESULTS_ROOT="${RESULTS_ROOT:-$FLEX_ROOT/results}"

# Upstream benchmark checkouts; both graders import from these by path.
export IFBENCH_DIR="${IFBENCH_DIR:-$FLEX_ROOT/IFBench}"
export LCB_DIR="${LCB_DIR:-$FLEX_ROOT/LiveCodeBench}"

export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
