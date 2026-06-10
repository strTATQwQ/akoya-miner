#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ -z "${AKOYA_POOL_WALLET:-}" ]; then
  echo "AKOYA_POOL_WALLET is required" >&2
  exit 2
fi

export LD_LIBRARY_PATH="$ROOT/out:${LD_LIBRARY_PATH:-}"
export ONEAPI_DEVICE_SELECTOR="${ONEAPI_DEVICE_SELECTOR:-level_zero:gpu}"
export AKOYA_POOL_WORKER="${AKOYA_POOL_WORKER:-b580-esimd-preview}"

export AKOYA_MINE_M="${AKOYA_MINE_M:-4096}"
export AKOYA_MINE_N="${AKOYA_MINE_N:-131072}"
export AKOYA_MINE_K="${AKOYA_MINE_K:-4096}"

# Opt-in B580 ESIMD throughput path. The default miner path remains the
# full transcript/target-checking SYCL implementation.
export AKOYA_INTEL_ESIMD_N16="${AKOYA_INTEL_ESIMD_N16:-1}"
export AKOYA_INTEL_SKIP_TRANSCRIPT_MIX="${AKOYA_INTEL_SKIP_TRANSCRIPT_MIX:-1}"
export AKOYA_INTEL_SKIP_TARGET_CHECK="${AKOYA_INTEL_SKIP_TARGET_CHECK:-1}"

exec "$ROOT/out/akoya-miner" "$@"
