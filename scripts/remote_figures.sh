#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export MPLBACKEND=Agg
python3 scripts/figures.py --bundle results/figures.tar.gz
base64 -w 200 results/figures.tar.gz
