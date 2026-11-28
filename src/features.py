"""Feature builder for the Atoms slate-ranking task.

Every feature for a (session, game) pair is computed only from
  (a) `hist`: impressions strictly before the evaluated period, and
  (b) the session's own 3-impression prefix (the in-session evidence),
so the same code builds training pseudo-tasks and real val/test features without leakage.
"""
import numpy as np
import pandas as pd

import os
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data") + os.sep
GAMES = pd.read_csv(D + "games.csv")
FRIENDS = pd.read_csv(D + "friends.csv")
FRIENDS = pd.concat([FRIENDS, FRIENDS.rename(columns={"user_id": "friend_id", "friend_id": "user_id"})])
ATTRS = ["family", "mechanic", "pace", "theme", "art_style"]


def relevance(df):
    played = (df.play_now >= 1) & (df.play_seconds.fillna(0) >= 20)
    social = (df.replays > 0) | (df.shared > 0) | (df.challenged > 0)
    return np.where(~played, 0, np.where(social, 3, np.where(df.completed > 0, 2, 1)))


def load(name):
    df = pd.read_csv(D + name).drop_duplicates()  # ~1% exact duplicate rows in the logs
    df["rel"] = relevance(df)
    df["gain"] = 2.0 ** df.rel - 1
    # a tap followed by <5 s of play is mostly an accidental tap, not a judgement on the game
    df["accidental"] = (df.play_now == 1) & (df.play_seconds.fillna(99) < 5)
    return df


def build(hist, prefix, slates, now_day):
    """Return one row per (session_id, game_id) in `slates` with model features."""
    g = GAMES.set_index("game_id")
    h = hist.merge(GAMES[["game_id"] + ATTRS + ["difficulty"]], on="game_id")
    glob = h.gain.mean()

    # ---- game-level (population) features -------------------------------------------
    gs = h.groupby("game_id").agg(n_imp=("rel", "size"), taps=("play_now", "sum"),
                                  gain_sum=("gain", "sum"), good=("rel", lambda r: (r >= 1).sum()))
    k = 20
    gs["pop_good"] = (gs.good + k * (h.rel >= 1).mean()) / (gs.n_imp + k)          # = baseline idea
    gs["pop_gain"] = (gs.gain_sum + k * glob) / (gs.n_imp + k)
    gs["tap_rate"] = (gs.taps + k * h.play_now.mean()) / (gs.n_imp + k)            # preview appeal
    tapped = h[(h.play_now == 1) & ~h.accidental]
    q = tapped.groupby("game_id").agg(nt=("gain", "size"), qs=("gain", "sum"))
    qprior = tapped.gain.mean()
    q["quality_given_tap"] = (q.qs + 10 * qprior) / (q.nt + 10)                    # play quality
    gs = gs.join(q[["quality_given_tap"]])

    # content prior for cold games: mean quality of games sharing mechanic / difficulty
    gq = gs.join(g)[["quality_given_tap", "pop_gain", "mechanic", "difficulty", "family"]]
    mech_prior = gq.groupby("mechanic").pop_gain.mean()
    diff_prior = gq.groupby("difficulty").quality_given_tap.mean()

    # ---- user-level features --------------------------------------------------------
    skill = h.groupby("user_id").score_percentile.mean()
    u_n = h.groupby("user_id").size()
    u_gain = h.groupby("user_id").gain.mean()

    def affinity(col, k=8):
        # user's smoothed gain on attribute value, minus the user's overall mean (taste, not activity)
        a = h.groupby(["user_id", col]).gain.agg(["sum", "size"])
        prior = h.groupby(col).gain.mean()
        a = a.join(prior.rename("p"), on=col)
        a["v"] = (a["sum"] + k * a.p) / (a["size"] + k)
        a = a.join(u_gain.rename("um"), on="user_id")
        return (a.v - a.p).rename(f"aff_{col}")

    affs = {c: affinity(c) for c in ATTRS}

    # repeat history of this user with this exact game
    ug = h.groupby(["user_id", "game_id"]).agg(seen=("rel", "size"), max_rel=("rel", "max"),
                                                 played=("play_now", "max"),
                                                 last_day=("day", "max"))

    # friends who had a good play of the game (social proof) — normalised by friend count
    good = h[h.rel >= 1][["user_id", "game_id"]].drop_duplicates()
    fg = FRIENDS.merge(good.rename(columns={"user_id": "friend_id"}), on="friend_id")
    fg = fg.groupby(["user_id", "game_id"]).size().rename("friends_good")
    nfr = FRIENDS.groupby("user_id").size().rename("n_friends")
    chal = h[h.challenged > 0][["user_id", "game_id"]].drop_duplicates()
    fc = FRIENDS.merge(chal.rename(columns={"user_id": "friend_id"}), on="friend_id")
    fc = fc.groupby(["user_id", "game_id"]).size().rename("friends_challenged")

    # item-item co-enjoyment (collaborative signal): games enjoyed by the same users
    likes = h[h.rel >= 2][["user_id", "game_id"]].drop_duplicates()
    m = likes.merge(likes, on="user_id")
    m = m[m.game_id_x != m.game_id_y]
    co = m.groupby(["game_id_x", "game_id_y"]).size().rename("co")
    cnt = likes.groupby("game_id").size()
    co = co.reset_index()
    co["sim"] = co.co / np.sqrt(co.game_id_x.map(cnt) * co.game_id_y.map(cnt))
    user_likes = likes.groupby("user_id").game_id.apply(set)

    # ---- assemble -------------------------------------------------------------------
    X = slates[["session_id", "user_id", "game_id"]].copy()
    X = X.join(g[["difficulty", "editorial_stars", "has_leaderboard", "typical_session_sec", "added_day"] + ATTRS], on="game_id")
    X["game_age"] = now_day - X.added_day
    X = X.join(gs[["n_imp", "pop_good", "pop_gain", "tap_rate", "quality_given_tap"]], on="game_id")
    X["n_imp"] = X.n_imp.fillna(0)
    X["is_cold_game"] = (X.n_imp < 30).astype(int)
    X["mech_prior"] = X.mechanic.map(mech_prior)
    X["diff_prior"] = X.difficulty.map(diff_prior)
    X["pop_gain"] = X.pop_gain.fillna(X.mech_prior)
    X["quality_given_tap"] = X.quality_given_tap.fillna(X.diff_prior)
    X["skill"] = X.user_id.map(skill)
    X["u_hist_n"] = X.user_id.map(u_n).fillna(0)
    # skill-difficulty fit: positive = game probably too hard for this player
    X["overreach"] = X.difficulty - (X.skill.fillna(skill.median()) - 20) / 15
    for c in ATTRS:
        X = X.join(affs[c], on=["user_id", c])
    X = X.join(ug, on=["user_id", "game_id"])
    X["seen"] = X.seen.fillna(0)
    X["max_rel"] = X.max_rel.fillna(-1)
    X["days_since_seen"] = now_day - X.last_day
    X = X.join(fg, on=["user_id", "game_id"]).join(nfr, on="user_id").join(fc, on=["user_id", "game_id"])
    X["friends_good"] = X.friends_good.fillna(0)
    X["friends_good_share"] = X.friends_good / X.n_friends.fillna(1)
    X["friends_challenged"] = X.friends_challenged.fillna(0)

    # CF score: max / mean similarity of candidate to games this user loved
    sim_lookup = co.set_index(["game_id_x", "game_id_y"]).sim
    simd = {}
    for (a, b), s in sim_lookup.items():
        simd.setdefault(a, {})[b] = s

    def cf(row):
        L = user_likes.get(row.user_id)
        if not L:
            return np.nan
        d = simd.get(row.game_id, {})
        vals = [d.get(x, 0.0) for x in L]
        return np.mean(vals)
    X["cf_sim"] = X[["user_id", "game_id"]].apply(cf, axis=1)

    # ---- in-session (prefix) features: the player's mood right now ------------------
    p = prefix.merge(GAMES[["game_id"] + ATTRS + ["difficulty"]], on="game_id")
    p["good"] = p.rel >= 1
    p["quit"] = (p.play_now == 1) & (p.rel == 0) & ~p.accidental
    p["skipped"] = p.play_now == 0
    p["fast_swipe"] = (p.play_now == 0) & (p.watch_ms.fillna(3000) < 2000)
    sess = p.groupby("session_id").agg(pre_taps=("play_now", "sum"), pre_good=("good", "sum"),
                                       pre_gain=("gain", "sum"), pre_watch=("watch_ms", "mean"),
                                       pre_quit=("quit", "sum"), pre_diff_good=("difficulty", lambda d: np.nan))
    gd = p[p.good].groupby("session_id").difficulty.mean().rename("pre_good_diff")
    qd = p[p.quit].groupby("session_id").difficulty.mean().rename("pre_quit_diff")
    X = X.join(sess.drop(columns="pre_diff_good"), on="session_id").join(gd, on="session_id").join(qd, on="session_id")
    X["diff_vs_pre_good"] = X.difficulty - X.pre_good_diff
    X["diff_vs_pre_quit"] = X.difficulty - X.pre_quit_diff
    for c in ["family", "mechanic", "pace"]:
        for flag in ["good", "quit", "skipped", "fast_swipe"]:
            s = p[p[flag]][["session_id", c]].drop_duplicates().assign(v=1)
            X = X.merge(s.rename(columns={"v": f"pre_{flag}_{c}"}), on=["session_id", c], how="left")
            X[f"pre_{flag}_{c}"] = X[f"pre_{flag}_{c}"].fillna(0)
        w = p.groupby(["session_id", c]).watch_ms.mean().rename(f"pre_watch_{c}")
        X = X.join(w, on=["session_id", c])
    # same game appeared in prefix (rare, but possible)
    X = X.merge(p[["session_id", "game_id", "rel"]].rename(columns={"rel": "pre_same_game_rel"}),
                on=["session_id", "game_id"], how="left")
    for c in ATTRS:
        X[c] = X[c].astype("category")
    return X


FEATURES = None  # filled by model.py
