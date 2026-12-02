"""Fit pairwise transport preferences with a fixed Causilo Light support and four unseen anchors."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/lightpfn_d02"))
from run import DESIGN, model_factory, load_manifest
sys.path.insert(0, str(ROOT))
from scored_context_incumbent import load


def odds(p):
    return logit(np.clip(p.astype(float), .001, .999))


def pair_frame(x, left, right):
    a = x.iloc[left].reset_index(drop=True).add_prefix("left_")
    b = x.iloc[right].reset_index(drop=True).add_prefix("right_")
    return pd.concat([a,b],axis=1)


def bt(wins, anchor_logits):
    low = np.full(len(wins),-16.)
    high = -low
    for _ in range(44):
        middle = (low+high)/2
        target = expit(middle[:,None] - anchor_logits).mean(1) < wins.mean(1)
        low, high = np.where(target,middle,low), np.where(target,high,middle)
    return (low+high)/2


def stats(p, y, parent):
    right = (p >= .5) == y
    original = (parent >= .5) == y
    return dict(rows=len(y),correct=int(right.sum()),fixed=int((right & ~original).sum()),harmed=int((~right & original).sum()),
                auroc=float(roc_auc_score(y,p)), log_loss=float(-np.log(np.where(y,p,1-p).clip(1e-8)).mean()))


def run():
    torch.set_num_threads(2)
    x,y,g,ids = load_manifest()
    official_ids,truth,champ,known,later=load()
    np.testing.assert_array_equal(ids,official_ids)
    np.testing.assert_array_equal(y,truth)
    with np.load(DESIGN/"design.npz") as z:
        np.testing.assert_array_equal(ids,z["ids"])
        fold,reserved=z["folds"][0,:len(y)],z["reserved"][:len(y)]
    rng=np.random.default_rng(81403)
    eligible=np.flatnonzero(~reserved & (fold!=0))
    fold0=np.flatnonzero(~reserved & (fold==0) & known)
    order=rng.permutation(np.unique(g[fold0]))
    splits=np.array_split(order,3)
    anchor_pool,cal,early=[fold0[np.isin(g[fold0],o)] for o in splits]
    late=np.flatnonzero(later)
    groups=[eligible,anchor_pool,cal,early,late]
    for i,a in enumerate(groups):
        assert all(not np.isin(g[a],g[b]).any() for b in groups[i+1:])
    pos=rng.choice(eligible[y[eligible]==1],1024,replace=False)
    neg=rng.choice(eligible[y[eligible]==0],1024,replace=False)
    while np.any(g[pos]==g[neg]):
        rng.shuffle(neg)
    bank=rng.permutation(np.r_[pos,neg])
    ordinary=model_factory("causilo")()
    ordinary.fit(x.iloc[bank],y[bank])
    all_queries=np.r_[cal,early,late]
    candidates=np.r_[anchor_pool,all_queries]
    single=np.full(len(ids),np.nan)
    single[candidates]=ordinary.predict_proba(x.iloc[candidates])[:,1]
    sorted_pool=anchor_pool[np.argsort(single[anchor_pool])]
    anchors=sorted_pool[np.rint(np.array([.15,.38,.62,.85])*(len(sorted_pool)-1)).astype(int)]
    assert len(np.unique(g[anchors]))==len(anchors)
    side=rng.integers(0,2,len(pos)).astype(bool)
    a,b=np.where(side,pos,neg),np.where(side,neg,pos)
    # Provide both orders in a randomized sequence, sharing exactly the 2048 passengers with the pointwise model.
    a,b=np.r_[a,b],np.r_[b,a]
    shuffle=rng.permutation(len(a))
    a,b=a[shuffle],b[shuffle]
    assert (y[a]!=y[b]).all()
    duel=model_factory("causilo")()
    duel.fit(pair_frame(x,a,b),y[a])
    observed=np.empty((len(all_queries),len(anchors)))
    swap_error=[]
    for j,anchor in enumerate(anchors):
        repeat=np.full(len(all_queries),anchor)
        left=duel.predict_proba(pair_frame(x,all_queries,repeat))[:,1]
        right=duel.predict_proba(pair_frame(x,repeat,all_queries))[:,1]
        observed[:,j]=expit((odds(left)-odds(right))/2)
        swap_error.append(float(np.mean(np.abs(left-(1-right)))))
        print("anchor",j,"bidirectional query rows",len(all_queries),"signed-swap error",swap_error[-1],flush=True)
    anchor_scores=odds(single[anchors])
    qscore=bt(observed,anchor_scores)
    ordinary_score=odds(single[all_queries])
    calibrator=LogisticRegression(C=1,max_iter=300)
    scores={"pair_uncalibrated":expit(qscore),"ordinary_native":single[all_queries],"champion":champ[all_queries]}
    for key,raw in [("pair",qscore),("ordinary",ordinary_score)]:
        calibrator.fit(raw[:len(cal),None], y[cal])
        scores[key]=calibrator.predict_proba(raw[:,None])[:,1]
    scores["pair_transfer_to_champion"]=expit(odds(champ[all_queries]) + .5*(odds(scores["pair"])-odds(scores["ordinary"])))
    results={}
    for name,idx in [("early",np.arange(len(cal),len(cal)+len(early))),
                     ("later",np.arange(len(cal)+len(early),len(all_queries)))]:
        rows=all_queries[idx]
        target=y[rows,None]
        opposing=(target != y[anchors])
        duel_truth=np.broadcast_to(target,opposing.shape)[opposing]
        direct=expit(ordinary_score[idx,None]-anchor_scores[None])
        pair_measures={}
        for key,prob in [("pairwise_queries",observed[idx]),("ordinary_logit_difference",direct)]:
            p=prob[opposing]
            pair_measures[key]=dict(discordant_pairs=len(p), correct=int(((p>=.5)==duel_truth).sum()),
                                    auroc=float(roc_auc_score(duel_truth,p)))
        results[name]=dict(ranking=pair_measures,passenger={k:stats(p[idx],y[rows],champ[rows]) for k,p in scores.items()})
    report=dict(reference=59257434,support_passengers=2048,opposite_label_pairs=1024,ordered_training_rows=2048,calibration_rows=len(cal),
                anchor_pool=len(anchor_pool),anchors=ids[anchors].tolist(),anchor_probabilities=single[anchors].tolist(),
                anchor_labels_for_evaluation_only=y[anchors].astype(int).tolist(),swap_error=swap_error,results=results,
                method="One randomly oriented pair per positive-negative booking-disjoint passenger pair plus its reverse. Four anchors from entirely unseen "
                       "early bookings cover the pointwise model's risk quantiles. Antisymmetrized duel probabilities are converted to a person score by "
                       "moment-matching the Bradley-Terry win rate at fixed anchor logits. Pointwise and pairwise models use identical labeled support. "
                       "Both are calibrated on a separate early booking set. Ranking is measured on unseen discordant pairs; pairs share passengers.")
    out=ROOT/"reports/causilo_pair_rank_d02"
    out.mkdir(exist_ok=True)
    (out/"results.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(results),flush=True)


if __name__=="__main__":
    run()
