#!/bin/sh
# Local Python entry point. Reuse PyTorch's OpenMP on macOS without changing the OS.
set -eu
PART_B_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PART_B_PYTHON="$PART_B_ROOT/.venv/bin/python"
if [ "$(uname -s)" = Darwin ]; then
    PART_B_TORCH_LIB=$("$PART_B_PYTHON" -c 'import importlib.util; from pathlib import Path; print(Path(importlib.util.find_spec("torch").origin).parent / "lib")')
    export DYLD_LIBRARY_PATH="$PART_B_TORCH_LIB${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/part-b-matplotlib}"
export SKB_DATA_DIRECTORY="${SKB_DATA_DIRECTORY:-$PART_B_ROOT/data_cache/skrub}"
export TABPFN_MODEL_CACHE_DIR="${TABPFN_MODEL_CACHE_DIR:-$PART_B_ROOT/data_cache/tabpfn}"
export HF_HOME="${HF_HOME:-$PART_B_ROOT/data_cache/huggingface}"
export TABPFN_NO_BROWSER=1
exec "$PART_B_PYTHON" "$@"
