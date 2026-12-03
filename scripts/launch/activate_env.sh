#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

# Source before running anything that imports vllm or torch.
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

VENV="${VENV:-$FLEX_ROOT/venv}"
[ -f "$VENV/bin/activate" ] && source "$VENV/bin/activate"

# vllm 0.23 is built against cu13 while torch is cu128, so the cu13 runtime
# libraries have to be on the loader path explicitly.
for d in "$VENV"/lib/python*/site-packages/nvidia/cu13/lib; do
    [ -d "$d" ] && export LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"
done

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false

# Required for reproducibility: the logits processor derives its per-step
# sampling seed from hash() of the pair id, and Python randomises string
# hashes per process unless this is pinned.
export PYTHONHASHSEED=0

if [ "${1:-}" = "--check" ]; then
    python -c "
import torch, vllm, transformers
print(f'torch        {torch.__version__} (cuda {torch.version.cuda})')
print(f'vllm         {vllm.__version__}')
print(f'transformers {transformers.__version__}')
print(f'cuda         {torch.cuda.is_available()}')
"
fi
