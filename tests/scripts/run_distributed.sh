#!/usr/bin/env bash
# Default to two CPU processes. Pass --zero3 for two visible CUDA devices.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
if [[ "${1:-}" == --zero3 ]]; then
    exec torchrun --standalone --nproc-per-node 2 tests/distributed_smoke.py "$@"
fi
if [[ "$(uname -s)" == Darwin ]]; then
    export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo0}"
fi
exec python tests/distributed_smoke.py "$@"
