#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

# Source before running anything that imports vllm or torch.
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

# Optional: conda, uv or an already-active venv work too.
VENV="${VENV:-$FLEX_ROOT/venv}"
[ -f "$VENV/bin/activate" ] && source "$VENV/bin/activate"

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false

# Belt and braces. FLEx seeds with blake2b, so it does not need this.
export PYTHONHASHSEED=0

if [ "${1:-}" = "--check" ]; then
    python -c "
import torch, vllm, transformers
print(f'torch        {torch.__version__} (cuda {torch.version.cuda})')
print(f'vllm         {vllm.__version__}')
print(f'transformers {transformers.__version__}')
print(f'cuda         {torch.cuda.is_available()}')
# vllm 0.23.0 is built for CUDA 13. A CUDA 12 torch (e.g. the +cu128 wheel)
# imports and runs, but generation is ~3.7x slower, so say so loudly.
if not (torch.version.cuda or '').startswith('13.'):
    print(f'WARNING: torch is built for CUDA {torch.version.cuda} but vllm '
          f'{vllm.__version__} is built for CUDA 13; generation will be ~3.7x slower. '
          'Fix: pip uninstall -y torch torchvision torchaudio && pip install -r requirements.txt')
"
fi
