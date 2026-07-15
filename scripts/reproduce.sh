#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-python3}"

"$PYTHON" -m src.train
"$PYTHON" -m src.export_header
"$PYTHON" -m src.benchmark
"$PYTHON" -m src.replay_gameplay --sessions 5
"$PYTHON" -m unittest discover -s tests -v
"$PYTHON" scripts/verify_results.py

echo "Reproduction complete. Metrics are in models/metrics/."
