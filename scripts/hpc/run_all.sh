#!/usr/bin/env bash
# Run both datasets end-to-end on the H100 and save result tables + logs.
# Usage:  bash scripts/hpc/run_all.sh
# Assumes setup_env.sh, prepare_twitter.py and prepare_fakeddit.py have been run.
set -euo pipefail

cd "$(dirname "$0")/../.."          # repo root

# shellcheck disable=SC1091
source .venv/bin/activate

mkdir -p results

EPOCHS="${EPOCHS:-5}"               # H100 is fast; 5 is a sane default. Override: EPOCHS=8 bash ...
BATCH="${BATCH:-32}"

TWITTER_ROOT="${TWITTER_ROOT:-data/twitter/image-verification-corpus/mediaeval2016}"
FAKEDDIT_ROOT="${FAKEDDIT_ROOT:-data/fakeddit}"
FK_NTRAIN="${FK_NTRAIN:-20000}"
FK_NTEST="${FK_NTEST:-5000}"

echo "================ TWITTER ================"
python -m src.train --dataset twitter --root "$TWITTER_ROOT" \
    --epochs "$EPOCHS" --batch-size "$BATCH" \
    --out results/twitter_results.csv 2>&1 | tee results/twitter_run.log

echo "================ FAKEDDIT ================"
python -m src.train --dataset fakeddit --root "$FAKEDDIT_ROOT" \
    --n-train "$FK_NTRAIN" --n-test "$FK_NTEST" \
    --epochs "$EPOCHS" --batch-size "$BATCH" \
    --out results/fakeddit_results.csv 2>&1 | tee results/fakeddit_run.log

echo ""
echo "DONE. Result tables:"
echo "  results/twitter_results.csv   (+ results/twitter_run.log)"
echo "  results/fakeddit_results.csv  (+ results/fakeddit_run.log)"
