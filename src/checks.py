"""Sanity checks before submitting. Run after model.py and formula.py.

  python3 src/checks.py

1. rankings_test.csv covers every test slate pair exactly once, with numeric scores.
2. No code in src/ reads test labels (we do not have them, and must not tune on test).
3. Time order: validation features use only days 0-23; test features only days 0-26.
4. The model and the formula beat the popularity baseline on validation (official evaluate.py).
"""
import json
import os
import subprocess
import sys

import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
D, OUT, SRC = (os.path.join(ROOT, x) for x in ("data", "out", "src"))
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name}{'  ' + detail if detail else ''}")


# 1. submission file
t = pd.read_csv(os.path.join(OUT, "rankings_test.csv"))
s = pd.read_csv(os.path.join(D, "test_slates.csv"))
m = s.merge(t, on=["session_id", "game_id"], how="left")
check("columns are session_id,game_id,score", list(t.columns) == ["session_id", "game_id", "score"])
check("every test slate pair is ranked", m.score.notna().all(), f"{m.score.isna().sum()} missing of {len(s)}")
check("no duplicate pairs", not t.duplicated(["session_id", "game_id"]).any())
check("no extra pairs", len(t) == len(s), f"{len(t)} rows vs {len(s)} slate rows")

# 2. never touch test labels
hits = [f for f in os.listdir(SRC) if f.endswith(".py") and f != "checks.py"
        and "test_labels" in open(os.path.join(SRC, f)).read()]
check("no script reads test labels", not hits, ", ".join(hits))

# 3. time order of the history each split is allowed to use
tr = pd.read_csv(os.path.join(D, "train_impressions.csv"))
ve = pd.read_csv(os.path.join(D, "val_events.csv"))
check("validation history ends before validation days", tr.day.max() < ve.day.min(), f"train max day {tr.day.max()}")
src = open(os.path.join(SRC, "model.py")).read()
check("validation features are built from train only", "build(tr, vp, vs, 24)" in src)

# 4. beat the baseline (official scorer)
def score(path):
    r = subprocess.run([sys.executable, os.path.join(D, "evaluate.py"), "--split", "val", "--rankings", path],
                       capture_output=True, text=True, check=True)
    return json.loads(r.stdout)["ndcg@5"]

base = score(os.path.join(D, "baseline_val_rankings.csv"))
for name, f in [("LightGBM ranker", "val_rankings.csv"), ("v1 formula", "formula_val_rankings.csv")]:
    v = score(os.path.join(OUT, f))
    check(f"{name} beats popularity", v > base, f"{v:.4f} vs {base:.4f} ({(v / base - 1) * 100:+.0f}%)")

print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
