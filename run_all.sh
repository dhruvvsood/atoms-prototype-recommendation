#!/usr/bin/env bash
# Runs the whole prototype end to end. Needs the provided files in data/.
set -e
cd "$(dirname "$0")"
if [ ! -f data/train_impressions.csv ] || [ ! -f data/evaluate.py ]; then
  echo "Copy the assignment's data files (train_impressions.csv, evaluate.py, common.py, ...) into data/ first." >&2
  exit 1
fi
python3 data/baseline_popularity.py                       # the baseline to beat
python3 src/formula.py                                    # v1: transparent formula, no training
python3 src/model.py                                      # v2: LightGBM ranker (about 10 s)
echo "--- baseline";  python3 data/evaluate.py --split val --rankings data/baseline_val_rankings.csv
echo "--- formula";   python3 data/evaluate.py --split val --rankings out/formula_val_rankings.csv
echo "--- model";     python3 data/evaluate.py --split val --rankings out/val_rankings.csv
python3 src/checks.py                                     # submission + leakage + beats-baseline checks
cp out/rankings_test.csv rankings_test.csv
echo "Done. Submit rankings_test.csv"
