"""Calibrate matched exception rankings to the probability of an actual incumbent mistake."""
import hashlib
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count
from audit_shared_failure_directions_n29 import test_consensus
from matched_receipt_risk_sets_n29 import design
from remaining_shared_misses_after_panels_n29 import repeated_objections, restore
from tied_cabin_age_releases_n29 import data
from tilted_learning_paths_n29 import split_test


def calibration_features(raw, dom, b, conf, hard, solo):
    prior, fitted, direct = raw.mean(1).T
    # All inputs have a common direction: stronger support for the incumbent being wrong.
    sign = np.where(b ^ (dom == 0), -1., 1.)
    context = np.c_[dom==0,b,hard,solo]
    margin = np.minimum(7,conf)
    first = np.c_[context,margin,margin[:,None]*context]
    scores = np.c_[prior,direct]*sign[:,None]
    increment=(fitted-prior)*sign
    second=np.c_[first,scores,scores*(dom==0)[:,None],scores*hard[:,None]]
    return [first,second,np.c_[second,increment,increment[:,None]*context,
                               increment*np.minimum(margin,2),raw[:,:,1].std(1)]]


def run():
    f,y,g,ids,folds,conf,base,masks,solo,same=data()
    n=len(y)
    _,_,dom,_,_=design(f)
    eligible=dom!=1
    core,repeat=repeated_objections(f,y,ids,folds,conf,base,masks,solo,same)
    quiet=core & ~repeat.any(1)
    hard_test=test_consensus(f,y,ids)
    report={}
    for tag,fold in folds.items():
        raw=restore('matched_receipt_risk_sets',tag,fold,ids,'score',eligible)
        tail=np.zeros((len(f)-n,2,3))
        with np.load(ART/'nov29_matched_receipt_risk_sets/test.npz') as z:
            np.testing.assert_array_equal(z['ids'],ids[n:][eligible[n:]])
            tail[eligible[n:]]=z['score']
        hard=np.r_[masks[tag]['hard'],hard_test]
        b=base[tag]
        design_list=calibration_features(np.r_[raw,tail],dom,b,conf,hard,solo)
        out=np.full((len(f),3),np.nan)
        test_groups=f.PassengerId.iloc[n:].str[:4].to_numpy()
        test_fold=split_test(test_groups,tag,g,fold)
        wrong=y!=b[:n]
        for k in range(8):
            h=np.flatnonzero((fold==k)&eligible[:n]&same[tag][:n]&masks[tag]['all'])
            bookings=np.unique(g[h])
            if tag=='random':
                bookings=np.random.default_rng(30137+k).permutation(bookings)
            blocks=np.array_split(bookings,3)
            if tag=='ordered':
                block_id=np.searchsorted([max(block) for block in blocks[:-1]],test_groups)
            else:
                block_id=np.array([int.from_bytes(hashlib.sha256(('calibration-'+group).encode()).digest()[:4],'big')%3 for group in test_groups])
            for j_block,block in enumerate(blocks):
                held=np.isin(g[h],block)
                t,q=h[~held],h[held]
                assert not np.isin(g[t],g[q]).any()
                target=np.r_[q,n+np.flatnonzero((test_fold==k)&(block_id==j_block))]
                for j,x in enumerate(design_list):
                    scale=StandardScaler().fit(x[t])
                    fit=LogisticRegression(C=.045,solver='newton-cholesky').fit(scale.transform(x[t]),wrong[t])
                    out[target,j]=fit.decision_function(scale.transform(x[target]))
        assert np.isfinite(out[n:]).all()
        basic,prior,full=out.T
        flags=dict(confidence_only=basic>0,matched_controls=prior>0,full=full>0,
                   added_by_controls=(prior>0)&(basic<=0),
                   added_by_pairwise_score=(full>0)&(prior<=0),
                   confirmed=(prior>0)&(full>0)&(basic<=0))
        rows={}
        for key,v in flags.items():
            rows[key]={}
            for code,domain in dict(target=eligible,zero=dom==0,personal=dom==2).items():
                flag=v&same[tag]&domain
                row={s:count(flag[:n],m,wrong) for s,m in dict(masks[tag],persistent=quiet).items()}
                row['test']=int(flag[n:].sum())
                rows[key][code]=row
        report[tag]=rows
        print(tag,[(k,v['target']['all'],v['target']['persistent'],v['target']['test']) for k,v in rows.items()],flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/calibrate_matched_exception_ordering.json').write_text(json.dumps(dict(
        results=report, protocol='Learn probability that the incumbent is wrong on two thirds of each held fold, then test on disjoint bookings in that same fold. Both the case/control matcher and underlying source classifiers excluded this whole fold. Select the test calibrator by a fixed whole-booking fold and sub-block assignment, mirroring the single calibrator per validation passenger; underlying test scores use all training orders. Incumbent development and experiments have reused historical labels.'),indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):
        run()
