"""Robustness: 5 seeds, bootstrap confidence interval vs baseline, scores by player history.

  python3 src/robustness.py   (takes a few minutes)
"""
import numpy as np, pandas as pd
import model as M
from features import load, build, D
tr=load("train_impressions.csv")
folds=[M.fold(tr[tr.day<c],tr[(tr.day>=c)&(tr.day<c+4)],c) for c in [8,12,16,20]]
TR=pd.concat(folds,ignore_index=True)
vp=load("val_prefix.csv"); vs=pd.read_csv(D+"val_slates.csv"); vl=pd.read_csv(D+"val_labels.csv")
VA=build(tr,vp,vs,24).merge(vl.rename(columns={"relevance":"rel"}),on=["session_id","game_id"])
feats=[c for c in TR.columns if c not in M.DROP]
scores=[]
for s in [1,2,3,4,5]:
    M.PARAMS["seed"]=s; m=M.fit(TR,feats); VA[f"s{s}"]=m.predict(VA[feats]); scores.append(M.ndcg(VA,f"s{s}"))
print("seed NDCG@5", np.round(scores,4), "mean", round(np.mean(scores),4), "sd", round(np.std(scores),4))
VA["score"]=VA[[f"s{s}" for s in range(1,6)]].mean(axis=1)
# simple transparent heuristic for comparison
VA["heur"]=VA.pop_gain.rank(pct=True)+1.5*(VA.aff_family.fillna(0)+VA.aff_mechanic.fillna(0))*10+0.5*VA.pre_good_family+0.3*VA.pre_good_mechanic-0.15*VA.overreach.clip(lower=0)
def per_session(df,col,k=5):
    r={}
    for sid,d in df.groupby("session_id"):
        gains=2.0**d.rel.values-1
        if gains.max()==0: continue
        o=np.argsort(-d[col].values,kind="stable"); disc=1/np.log2(np.arange(2,k+2))[:min(k,len(d))]
        r[sid]=(gains[o][:k]*disc).sum()/(np.sort(gains)[::-1][:k]*disc).sum()
    return pd.Series(r)
a=per_session(VA,"score"); b=per_session(VA,"pop_good"); h=per_session(VA,"heur")
print("ensemble",a.mean().round(4),"heuristic",h.mean().round(4),"pop",b.mean().round(4))
d=(a-b).values; bs=[np.random.default_rng(i).choice(d,len(d)).mean() for i in range(2000)]
print("model-pop diff",d.mean().round(4),"95% CI",np.percentile(bs,[2.5,97.5]).round(4), "sessions where model worse", (d<0).mean().round(3))
# segments
sess=VA.groupby("session_id").agg(uh=("u_hist_n","first"),pre_good=("pre_good","first"),n=("rel","size"),cold_in=("is_cold_game","max"),skill=("skill","first"))
S=pd.DataFrame({"model":a,"pop":b}).join(sess)
S["hist_bucket"]=pd.cut(S.uh,[-1,0,30,150,10**6],labels=["no history","<30 imps","30-150","150+"])
print(S.groupby("hist_bucket",observed=True)[["model","pop"]].agg(["mean","size"]).round(3))
print(S.groupby("pre_good")[["model","pop"]].agg(["mean","size"]).round(3))
S["slate_size"]=pd.cut(S.n,[0,6,10,20,60])
print(S.groupby("slate_size",observed=True)[["model","pop"]].mean().round(3))
print("cold games in val slates: share",VA.is_cold_game.mean().round(3),"mean rel cold vs warm",VA.groupby("is_cold_game").rel.mean().round(3).to_dict())
VA["rk"]=VA.groupby("session_id").score.rank(ascending=False)
print("mean rank pct of cold games (model)", (VA.groupby("session_id").score.rank(pct=True,ascending=False)[VA.is_cold_game==1]).mean().round(3))
# does tap-appeal mislead: games with high tap_rate but low quality
VA["appeal_trap"]=(VA.tap_rate.rank(pct=True)>.7)&(VA.quality_given_tap.rank(pct=True)<.3)
print("appeal-trap games rel",VA.groupby("appeal_trap").rel.mean().round(3).to_dict(), "share in pop top5", VA[VA.groupby('session_id').pop_good.rank(ascending=False)<=5].appeal_trap.mean().round(3), "share in model top5", VA[VA.rk<=5].appeal_trap.mean().round(3))
# label noise: rel>=1 but accidental? + missing play_seconds among taps in val prefix
print("val prefix taps with missing play_seconds", ((vp.play_now==1)&vp.play_seconds.isna()).sum(), "of", (vp.play_now==1).sum())
VA[["session_id","game_id","score"]].to_csv(M.OUT+"val_rankings_ens.csv",index=False)
