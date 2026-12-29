#!/usr/bin/env bash
# Runs the tests and the three experiments from the repository root.
set -euo pipefail
cd "$(dirname "$0")"
python -m pytest
python -m exp.exp1_coefficients
python -m exp.exp2_monte_carlo
python -m exp.exp3_stationary
