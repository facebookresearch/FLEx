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

# vllm 0.23 is built against cu13 while torch is cu128, so the cu13 runtime
# libraries have to be on the loader path explicitly.
_sp="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])' 2>/dev/null || true)"
if [ -n "$_sp" ] && [ -d "$_sp/nvidia/cu13/lib" ]; then
    export LD_LIBRARY_PATH="$_sp/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}"
elif [ -n "$_sp" ]; then
    echo "[activate_env] note: no nvidia/cu13/lib under $_sp -- if vllm fails with" >&2
    echo "[activate_env]       ImportError: libcudart.so.13, install the cu13 runtime" >&2
    echo "[activate_env]       into this interpreter or set LD_LIBRARY_PATH by hand." >&2
fi
unset _sp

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
"
fi
