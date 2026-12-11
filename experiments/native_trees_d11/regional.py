"""Fit six smoothly localized partner trees while retaining every training passenger."""
from pathlib import Path
import json
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
from catboost import CatBoostClassifier,Pool
from threadpoolctl import threadpool_limits
from experiments.lq_partner_loss_d11.run import build_features,CATEGORIES
from experiments.catboost_single_missing_d03.run import SETTINGS
from experiments.lightpfn_d02.run import load_manifest
from experiments.causilo_cluster_context_d02.geometry import distances
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.causilo_full_control_d03.run import comparison
from scored_partner_incumbent import load
from online_iteration_d11 import freeze,replay
from kaggle_workflow import sha256

OUT=ROOT/'artifacts/native_trees_d11/regional'
REPORT=ROOT/'reports/native_trees_d11'


def main():
    start=time.monotonic();OUT.mkdir(exist_ok=True)
    frame,y,groups,ids=build_features()
    raw,truth,g,order=load_manifest()
    rid,ry,parent,known,late=load()
    for a,b in [(y,truth),(g,groups),(order,ids),(ids,rid),(y,ry)]:np.testing.assert_array_equal(a,b)
    protocol=dict(method='Use the six existing manifest regions, but fit all available training rows for each expert, with normalized weight 0.25+0.75*exp(-0.5*(distance/median_distance)^2). Route queries to their nearest region. Fixed half logit difference versus the same-feature global CatBoost.',
                  rationale='Hard regional support discards training data; a positive global weight floor preserves it while allowing different regional feature interactions.',
                  prior_work='Earlier regional CatBoost used hard 2048-row contexts and the raw15 table. This uses smooth all-row weights with the production25 partner table, fixed without a bandwidth search.',
                  settings=SETTINGS|dict(thread_count=1),weight_floor=.25,bandwidth='training median distance to each center',
                  transfer_weight=.5,source_sha256=sha256(Path(__file__)))
    (REPORT/'regional_protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    result={};full_packet=None
    for tag in ['full','fold4']:
        t,q=get_rows(tag);t=t[np.argsort(ids[t],kind='stable')]
        assert not np.intersect1d(groups[t],groups[q]).size
        d,route=distances(raw,t,q)
        scores=np.full(len(q),np.nan);models=[]
        for c in range(6):
            use=route==c
            if not use.any():continue
            scale=np.median(d[:,c]);assert scale>0
            weight=.25+.75*np.exp(-.5*(d[:,c]/scale)**2);weight/=weight.mean()
            train=Pool(frame.iloc[t],y[t],cat_features=[v for v in frame if v in CATEGORIES],
                       group_id=groups[t],weight=weight,thread_count=1)
            model=CatBoostClassifier(**(SETTINGS|dict(thread_count=1)));model.fit(train)
            scores[use]=model.predict_proba(frame.iloc[q[use]],thread_count=1)[:,1]
            path=OUT/f'{tag}_{c}.cbm';model.save_model(str(path))
            back=CatBoostClassifier();back.load_model(str(path))
            np.testing.assert_array_equal(scores[use],back.predict_proba(frame.iloc[q[use]],thread_count=1)[:,1])
            models.append(dict(region=c,query_rows=int(use.sum()),bandwidth=float(scale),
                               effective_rows=float(weight.sum()**2/(weight@weight)),model_sha256=sha256(path)))
        assert np.isfinite(scores).all()
        source=ROOT/('artifacts/proposal_rank_first_cross_booking_partner_features/prediction_packet.npz'
                     if tag=='full' else 'artifacts/booking_party_matching_d06/fold4.npz')
        with np.load(source) as z:
            np.testing.assert_array_equal(z['ids'],ids[q]);old=z['new' if tag=='full' else 'real']
        packet=dict(ids=ids[q],parent=parent[q],old=old,new=scores,weight=.5,recipe='increment')
        pred=replay(packet)
        np.savez_compressed(OUT/f'{tag}.npz',t=t,q=q,labels=y[t],route=route,**packet)
        info=dict(rows=len(q),models=models,reload_difference=0,source_sha256=sha256(source))
        if tag=='full':
            full_packet=packet;info['changes']=int(np.sum((pred>=.5)!=(parent[q]>=.5)))
        else:
            info['native']=comparison(y[q],old,scores);info['transfer']=comparison(y[q],parent[q],pred)
        result[tag]=info;print(tag,info.get('changes',info.get('transfer')),flush=True)
    result['seconds']=time.monotonic()-start
    result['proposal']=freeze('smooth_regional_trees',full_packet,
                             dict(method=protocol['method'],study='reports/native_trees_d11/regional_results.json',
                                  protocol_sha256=sha256(REPORT/'regional_protocol.json'),full=result['full'],
                                  pilot=result['fold4'],exploratory=True))
    (REPORT/'regional_results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):main()
