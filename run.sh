#!/usr/bin/env bash
# Full pipeline: preflight, the two GPU passes (resumable), then every score per (model, skill) on the CPU.
# Usage: bash run.sh [--models M ...] [--benchmarks B ...]       (CONFIG=configs/orbit.yaml by default)
set -euo pipefail
cd "$(dirname "$0")"
CONFIG="${CONFIG:-configs/orbit.yaml}"

python tools/preflight.py --config "$CONFIG" "$@"
python scripts/run_views.py --config "$CONFIG" "$@"
python scripts/run_representations.py --config "$CONFIG" "$@"
python scripts/compute_scores.py --config "$CONFIG"
