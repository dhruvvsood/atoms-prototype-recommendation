"""Train a session-aware LambdaRank model and write val/test rankings.

  python3 src/model.py            # prints validation NDCG@5 + ablations, writes rankings csvs

Training data = pseudo-tasks rebuilt from the logs exactly like the real task:
sessions with >= 7 impressions, first 3 = prefix, rest = slate, history = everything before the fold.
"""
import os
import numpy as np
import pandas as pd
import lightgbm as lgb
from features import load, build, D

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out") + os.sep
os.makedirs(OUT, exist_ok=True)


def tasks(events):
    e = events.sort_values(["session_id", "position"])
    n = e.groupby("session_id").position.transform("size")
    e = e[n >= 7]
    pre = e[e.position <= 3]
    sl = e[e.position > 3]
    return pre, sl


def fold(hist, events, now_day):
    pre, sl = tasks(events)
    X = build(hist, pre, sl[["session_id", "user_id", "game_id"]], now_day)
    X = X.merge(sl[["session_id", "game_id", "rel"]].drop_duplicates(["session_id", "game_id"]), on=["session_id", "game_id"])
    return X


def ndcg(df, score_col, k=5):
    out = []
    for _, d in df.groupby("session_id"):
        gains = 2.0 ** d.rel.values - 1
        if gains.max() == 0:
            continue
        order = np.argsort(-d[score_col].values, kind="stable")
        disc = 1 / np.log2(np.arange(2, k + 2))
        dcg = (gains[order][:k] * disc[: min(k, len(d))]).sum()
        idcg = (np.sort(gains)[::-1][:k] * disc[: min(k, len(d))]).sum()
        out.append(dcg / idcg)
    return np.mean(out)


DROP = {"session_id", "user_id", "game_id", "rel", "added_day", "last_day"}

PARAMS = dict(objective="lambdarank", metric="ndcg", eval_at=[5], learning_rate=0.03,
              num_leaves=7, min_data_in_leaf=60, feature_fraction=0.7, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=5.0, verbose=-1, seed=7)


def fit(train, feats, rounds=150):
    train = train.sort_values("session_id")
    grp = train.groupby("session_id", sort=False).size().values
    ds = lgb.Dataset(train[feats], label=train.rel, group=grp, categorical_feature=[f for f in feats if str(train[f].dtype) == "category"])
    return lgb.train(PARAMS, ds, num_boost_round=rounds)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Train the LambdaRank ranker and write rankings.")
    ap.add_argument("--rounds", type=int, default=150, help="number of boosting rounds (trees)")
    ap.add_argument("--lr", type=float, default=0.03, help="learning rate")
    ap.add_argument("--leaves", type=int, default=7, help="max leaves per tree (model size)")
    ap.add_argument("--seed", type=int, default=7, help="random seed")
    ap.add_argument("--ablate", action="store_true", help="also retrain without each feature group")
    args = ap.parse_args()
    PARAMS.update(learning_rate=args.lr, num_leaves=args.leaves, seed=args.seed)
    _fit = fit
    fit = lambda t, f: _fit(t, f, rounds=args.rounds)

    tr = load("train_impressions.csv")
    ve = load("val_events.csv")

    # training folds inside the train window (time-ordered, history strictly earlier)
    folds = [fold(tr[tr.day < c], tr[(tr.day >= c) & (tr.day < c + w)], c) for c, w in [(8, 4), (12, 4), (16, 4), (20, 4)]]
    TR = pd.concat(folds, ignore_index=True)

    # validation: history = all train, prefix/slates = official files
    vp = load("val_prefix.csv")
    vs = pd.read_csv(D + "val_slates.csv")
    vl = pd.read_csv(D + "val_labels.csv")
    VA = build(tr, vp, vs, 24).merge(vl.rename(columns={"relevance": "rel"}), on=["session_id", "game_id"])

    feats = [c for c in TR.columns if c not in DROP]
    model = fit(TR, feats)
    VA["score"] = model.predict(VA[feats])
    VA["pop"] = VA.pop_good
    TR["score"] = model.predict(TR[feats])
    print(f"train-folds NDCG@5={ndcg(TR,'score'):.4f}  (a much higher number than val would mean overfitting)")
    print(f"val NDCG@5  model={ndcg(VA,'score'):.4f}  popularity(our impl)={ndcg(VA,'pop'):.4f}")

    imp = pd.Series(model.feature_importance("gain"), index=feats).sort_values(ascending=False)
    print("top features:\n", (imp / imp.sum()).head(20).round(3).to_string())

    VA[["session_id", "game_id", "score"]].to_csv(OUT + "val_rankings.csv", index=False)

    if args.ablate:
        groups = {
            "no_prefix(in-session)": [f for f in feats if f.startswith("pre_") or f.startswith("diff_vs_pre")],
            "no_skill_fit": ["skill", "overreach"],
            "no_repeat_history": ["seen", "max_rel", "played", "days_since_seen"],
            "no_social": ["friends_good", "friends_good_share", "friends_challenged", "n_friends"],
            "no_quality_vs_appeal": ["quality_given_tap", "tap_rate"],
            "no_user_affinity": [f for f in feats if f.startswith("aff_")],
            "no_cf": ["cf_sim"],
        }
        for name, drop in groups.items():
            f2 = [f for f in feats if f not in drop]
            m2 = fit(TR, f2)
            VA["s2"] = m2.predict(VA[f2])
            print(f"  ablation {name:26s} NDCG@5={ndcg(VA,'s2'):.4f}")

    # ---- test: learn from train + val, add a fold built from val events -------------
    hist_all = pd.concat([tr, ve], ignore_index=True)
    TR2 = pd.concat(folds + [fold(tr, ve, 24)], ignore_index=True)
    model2 = fit(TR2, feats)
    tp = load("test_prefix.csv")
    ts = pd.read_csv(D + "test_slates.csv")
    TE = build(hist_all, tp, ts, 27)
    TE["score"] = model2.predict(TE[feats])
    TE[["session_id", "game_id", "score"]].round(6).to_csv(OUT + "rankings_test.csv", index=False)
    print("wrote", OUT + "val_rankings.csv", OUT + "rankings_test.csv", len(TE), "rows")
