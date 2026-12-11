"""One fixed random-feature-subspace CatBoost fit on the production partner table."""
from pathlib import Path
import json
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
from catboost import CatBoostClassifier, Pool
from threadpoolctl import threadpool_limits
from experiments.lq_partner_loss_d11.run import build_features, CATEGORIES
from experiments.catboost_single_missing_d03.run import SETTINGS
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.causilo_full_control_d03.run import comparison
from scored_partner_incumbent import load
from online_iteration_d11 import freeze, replay
from kaggle_workflow import sha256

OUT=ROOT/'artifacts/native_trees_d11'
REPORT=ROOT/'reports/native_trees_d11'
PARAMS=SETTINGS|dict(rsm=.5,thread_count=1)


def main():
    start=time.monotonic()
    for folder in [OUT,REPORT]:folder.mkdir(exist_ok=True)
    frame,y,groups,ids=build_features()
    rid,truth,parent,known,late=load()
    np.testing.assert_array_equal(rid,ids);np.testing.assert_array_equal(truth,y)
    protocol=dict(method='Randomly allow half the feature columns at each CatBoost split selection.',
                  rationale='The existing 25-field model contains correlated original spending and partner spending columns. Random subspaces change which weaker fields can compete for splits and regularize reliance on correlated columns.',
                  prior_work='Earlier raw-feature Ordered and Lossguide models already exist and are not rerun here. This experiment fits the production partner table with rsm=0.5; it does not search seeds, weights or thresholds.',
                  settings=PARAMS,fields=list(frame),transfer_weight=.5,
                  validation='Full training and one existing fold4 diagnostic; online-first exploration.',
                  source_sha256=sha256(Path(__file__)))
    (REPORT/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    results={};full_packet=None
    for tag in ['full','fold4']:
        t,q=get_rows(tag);t=t[np.argsort(ids[t],kind='stable')]
        assert not np.intersect1d(groups[t],groups[q]).size
        train=Pool(frame.iloc[t],y[t],cat_features=[c for c in frame if c in CATEGORIES],
                   group_id=groups[t],thread_count=1)
        model=CatBoostClassifier(**PARAMS);model.fit(train)
        new=model.predict_proba(frame.iloc[q],thread_count=1)[:,1]
        path=OUT/f'{tag}.cbm';model.save_model(str(path))
        restored=CatBoostClassifier();restored.load_model(str(path))
        np.testing.assert_array_equal(new,restored.predict_proba(frame.iloc[q],thread_count=1)[:,1])
        source=ROOT/('artifacts/proposal_rank_first_cross_booking_partner_features/prediction_packet.npz'
                     if tag=='full' else 'artifacts/booking_party_matching_d06/fold4.npz')
        with np.load(source) as z:
            np.testing.assert_array_equal(z['ids'],ids[q])
            old=z['new' if tag=='full' else 'real']
        packet=dict(ids=ids[q],parent=parent[q],old=old,new=new,weight=.5,recipe='increment')
        pred=replay(packet)
        np.savez_compressed(OUT/f'{tag}.npz',t=t,q=q,labels=y[t],**packet)
        info=dict(rows=len(q),model_sha256=sha256(path),source_sha256=sha256(source),reload_difference=0)
        if tag=='full':
            full_packet=packet
            info['changes']=int(np.sum((pred>=.5)!=(parent[q]>=.5)))
        else:
            info['native']=comparison(y[q],old,new)
            info['transfer']=comparison(y[q],parent[q],pred)
        results[tag]=info;print(tag,info,flush=True)
    results['seconds']=time.monotonic()-start
    results['proposal']=freeze('random_feature_subspaces',full_packet,
                              dict(method=protocol['method'],study='reports/native_trees_d11/results.json',
                                   protocol_sha256=sha256(REPORT/'protocol.json'),full=results['full'],
                                   pilot=results['fold4'],exploratory=True))
    (REPORT/'results.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):main()
