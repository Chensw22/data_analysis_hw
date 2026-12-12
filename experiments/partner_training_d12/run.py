"""Native boosting alternatives on the scored partner feature table."""
from pathlib import Path
import json
import sys
from time import perf_counter

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
from catboost import CatBoostClassifier,Pool
from threadpoolctl import threadpool_limits
from experiments.lq_partner_loss_d11.run import build_features,CATEGORIES
from experiments.catboost_single_missing_d03.run import SETTINGS
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.antithetic_feature_signs_d11.export import compare
from kaggle_workflow import sha256
from online_iteration_d12 import freeze,replay

OUT=ROOT/'artifacts/partner_training_d12'
REPORT=ROOT/'reports/partner_training_d12'
VARIANTS={
    'ordered': dict(boosting_type='Ordered'),
    'depthwise': dict(grow_policy='Depthwise',min_data_in_leaf=30),
    'posterior': dict(posterior_sampling=True),
}


def run(variant):
    start=perf_counter()
    dest=OUT/variant
    dest.mkdir(parents=True,exist_ok=True)
    x,y,groups,ids=build_features()
    result=dict(variant=variant,settings=SETTINGS|VARIANTS[variant],reference='59682644',
                method='Fit the production25 partner table with a fixed native boosting alternative, then apply half its logit difference versus the same-feature production Logloss tree to the scored sign-pair parent.',
                distinction='Early Ordered/Depthwise experiments used different raw feature tables and older references. This retrains from outcomes with the current frozen partner links; it is not a reweighting of archived forecasts.',
                source_sha256=sha256(Path(__file__)),parts={})
    for tag in ('full','fold4'):
        t,q=get_rows(tag);t=t[np.argsort(ids[t],kind='stable')]
        assert not np.intersect1d(groups[t],groups[q]).size
        if tag=='full':
            np.testing.assert_array_equal(np.sort(t),np.arange(len(y)))
        with np.load(ROOT/f'artifacts/antithetic_feature_signs_d11/{tag}.npz') as z:
            np.testing.assert_array_equal(z['q'],q)
            np.testing.assert_array_equal(z['ids'],ids[q]);parent=z['p']
        source=ROOT/('artifacts/proposal_rank_first_cross_booking_partner_features/prediction_packet.npz'
                     if tag=='full' else 'artifacts/booking_party_matching_d06/fold4.npz')
        with np.load(source) as z:
            np.testing.assert_array_equal(z['ids'],ids[q]);old=z['new' if tag=='full' else 'real']
        train=Pool(x.iloc[t],y[t],cat_features=[c for c in x if c in CATEGORIES],group_id=groups[t],thread_count=1)
        predictions=[];hashes={}
        seeds=[441,442,443,444] if variant=='posterior' else [441]
        for seed in seeds:
            path=dest/f'{tag}_{seed}.cbm'
            params=SETTINGS|VARIANTS[variant]|dict(thread_count=1,random_seed=seed)
            model=CatBoostClassifier(**params)
            if path.exists():model.load_model(str(path))
            else:
                model.fit(train);model.save_model(str(path))
            p=model.predict_proba(x.iloc[q],thread_count=1)[:,1]
            restored=CatBoostClassifier();restored.load_model(str(path))
            np.testing.assert_array_equal(p,restored.predict_proba(x.iloc[q],thread_count=1)[:,1])
            predictions.append(p);hashes[str(path.relative_to(ROOT))]=sha256(path)
        new=np.mean(predictions,axis=0)
        packet=dict(ids=ids[q],parent=parent,old=old,new=new,weight=.5,recipe='increment')
        prediction=replay(packet)
        np.savez_compressed(dest/f'{tag}.npz',t=t,q=q,labels=y[t],p=prediction,**packet)
        info=dict(train_rows=len(t),rows=len(q),models=hashes,source_sha256=sha256(source),reload_difference=0,
                  changed_best=int(np.sum((prediction>=.5)!=(parent>=.5))))
        if tag=='full':full=packet
        else:
            info['native']=compare(y[q],old,new)
            info['production']=compare(y[q],parent,prediction)
        result['parts'][tag]=info
        print(variant,tag,info,flush=True)
    result['seconds']=perf_counter()-start
    result['proposal']=freeze(f'{variant}_partner_training',full,
                               dict(method=result['method'],study=f'reports/partner_training_d12/{variant}.json',
                                    settings=result['settings'],held_fold4=result['parts']['fold4'],exploratory=True))
    (REPORT/f'{variant}.json').write_text(json.dumps(result,indent=2)+'\n')
    print('complete',result['proposal'],result['seconds'],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run(sys.argv[1])
