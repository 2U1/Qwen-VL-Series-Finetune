#!/usr/bin/env bash
# Optional first argument is a local processor directory. No model weights are downloaded.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
python -m pytest -q tests
if (( $# )); then
    python tests/processor_smoke.py "$@"
fi
