"""Retain the current unanimous-area corrections and examine disagreements among six scored releases."""
import json

import numpy as np
from scipy.special import logit
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count, data
from honest_sequential_receipt_density_n28 import inputs, tied_six


def policies(parent, family, wide):
    # Two of the six versions amend the first four. Include a separate ballot
    # giving the first four equal votes to avoid counting those descendants twice.
    diverge = np.any(family!=family[:,:1],axis=1)
    votes = family.sum(1)
    majority = votes > 3
    override = diverge & (votes != 3) & (majority != parent)
    four = family[:,:4].sum(1)
    architecture = np.median(wide,axis=1)>=.5
    first_cross = (four != 2) & ((four>2)!=parent)
    dissent = (wide>=.5)!=parent[:,None]
    return dict(six_ballot=override,first_and_six=override & first_cross,
                ballot_and_raw=override & (architecture!=parent),
                first_and_raw=diverge & first_cross & (architecture!=parent),
                five_of_seven_raw=diverge & (dissent.sum(1)>=5))


def run():
    frame,y,g,ids,folds,conf,base,masks,solo=data()
    n=len(y)
    _,yy,_,rf,ii,_,_,wide,versions=inputs()
    np.testing.assert_array_equal(yy,y)
    np.testing.assert_array_equal(ii,ids)
    ballots=tied_six(versions,wide,ids,y,rf)
    report,archive={},{}
    for tag,v in ballots.items():
        current=base[tag]
        changed=v[:,-1]!=current
        assert not (changed & (v!=v[:,:1]).any(1)).any()
        result={}
        for name,flag in policies(current,v,wide).items():
            wrong=current[:n]!=y
            result[name]={s:count(flag[:n],pop,wrong) for s,pop in masks[tag].items()}
            result[name]['test']=int(flag[n:].sum())
            result[name]['net_by_fold']=[int(np.where(wrong,1,-1)[flag[:n]&masks[tag]['all']&(folds[tag]==k)].sum()) for k in range(8)]
            archive[tag+'_'+name]=flag
        report[tag]=result
        print(tag,[(name,entry['all'],entry['test']) for name,entry in result.items()],flush=True)
    out=ART/'nov29_tied_model_ballots'
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/'aligned.npz',ids=ids,y=y,**archive)
    (ROOT/'reports/nov23_matched_learning_curve/tied_model_ballots.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):
        run()
