"""v1 ranker: a transparent hand-written formula. No training.

  python3 src/formula.py                      # default weights
  python3 src/formula.py --taste 15 --session 0.5 --overreach 0.15

score = quality rank + taste * (family + mechanic affinity)
        + session * (same family / mechanic played well in the first 3 games)
        - overreach * (how far the game's difficulty is above the player's skill)

Writes out/formula_val_rankings.csv and out/formula_test_rankings.csv.
"""
import argparse
import os

import pandas as pd

from features import load, build, D

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out") + os.sep
os.makedirs(OUT, exist_ok=True)


def score(X, a):
    return (X.pop_gain.rank(pct=True)                                        # game quality, as a 0-1 rank
            + a.taste * (X.aff_family.fillna(0) + X.aff_mechanic.fillna(0))  # long-term taste
            + a.session * X.pre_good_family + 0.6 * a.session * X.pre_good_mechanic  # in-session mood
            - a.overreach * X.overreach.clip(lower=0))                       # too hard for this player


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--taste", type=float, default=15.0, help="weight on family/mechanic taste")
    p.add_argument("--session", type=float, default=0.5, help="weight on the first-3-games signal")
    p.add_argument("--overreach", type=float, default=0.15, help="penalty per difficulty step above skill")
    a = p.parse_args()

    tr, ve = load("train_impressions.csv"), load("val_events.csv")
    VA = build(tr, load("val_prefix.csv"), pd.read_csv(D + "val_slates.csv"), 24)
    VA["score"] = score(VA, a)
    VA[["session_id", "game_id", "score"]].to_csv(OUT + "formula_val_rankings.csv", index=False)

    TE = build(pd.concat([tr, ve]), load("test_prefix.csv"), pd.read_csv(D + "test_slates.csv"), 27)
    TE["score"] = score(TE, a)
    TE[["session_id", "game_id", "score"]].round(6).to_csv(OUT + "formula_test_rankings.csv", index=False)
    print("wrote out/formula_val_rankings.csv and out/formula_test_rankings.csv")
