"""Replicate the zero-charge likelihood correction with a third booking split."""
import json

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from honest_sequential_receipt_density_n28 import OUT,design,fit,inputs,tied_six,FEES
from repeated_archive_misses_n26 import ART,ROOT,count,cohort
from combine_profile_and_bill_review_n28 import NAME as PARENT,source
from kaggle_workflow import validate_submission,sha256
from relational_error_corrector import write

NAME='proposal_n29_zero_receipt_density'


def apply(scores,margin,direction,zero,common):
    forward,reverse=scores[:,3:].T
    movement=(forward+reverse)/2-scores[:,2]
    return zero&common&((margin+movement>=0)!=direction)&((forward>=0)!=direction)&((reverse>=0)!=direction)


def run():
    frame,y,g,f,ids,_,_,seven,versions=inputs()
    n=len(y);test=frame.iloc[n:]
    six=tied_six(versions,seven,ids,y,f)
    reference=six['random'][:,0]
    margin=np.where(reference,1.,-1.)*abs(logit(np.median(seven[:,1:4],axis=1).clip(.003,.997)))
    zero=~frame[FEES].gt(0).any(axis=1).to_numpy()
    known,fresh=cohort(frame.iloc[:n],y,f)[2:]
    reg,amounts=design(frame)
    rng_folds=GroupKFold(8,shuffle=True,random_state=29137)
    scores=np.zeros((n,5))
    groups=frame.PassengerId.str[:4].to_numpy()
    for tr,hold in rng_folds.split(g,groups=g):
        q=hold[zero[hold]]
        assert not np.isin(g[tr],g[q]).any()
        scores[q]=fit(reg,amounts,groups,y,tr,q)
    report={}
    with np.load(OUT/'aligned.npz') as pack:
        for k,v in [('ids',ids),('fold',f),('y',y)]:np.testing.assert_array_equal(pack[k],v)
        testscore=pack['random_scores'][n:]
        for tag in ['random','ordered','replication']:
            parents=six['ordered' if tag=='ordered' else 'random']
            common=(parents==reference[:,None]).all(1)
            if tag=='replication':
                common&=(six['ordered']==reference[:,None]).all(1)
            z=pack[tag+'_scores'][:n] if tag!='replication' else scores
            fl=apply(z,margin[:n],reference[:n],zero[:n],common[:n])
            wr=parents[:n,-1]!=y
            scope=dict(all=known,new_orders=known&fresh,seven=known&((seven[:n]>=.5)==reference[:n,None]).all(1))
            report[tag]={s:count(fl,m,wr) for s,m in scope.items()}
            report[tag]['accuracy']=float(((parents[:n,-1]^fl)[known]==y[known]).mean())
    write(ROOT/'reports/nov23_matched_learning_curve/zero_receipt_replication.json',report)
    print(report,flush=True)
    if any(v['all']['fixed']<=v['all']['harmed'] for v in report.values()):return
    parent,hard,digest=source(PARENT,test)
    np.testing.assert_array_equal(hard,six['random'][n:,-1])
    packet=dict(passenger=ids[n:],parent=parent,scores=testscore,margin=margin[n:],direction=reference[n:],
                zero=zero[n:],common=(six['random'][n:]==reference[n:,None]).all(1))
    out=ART/NAME;out.mkdir(exist_ok=True);model=out/'inputs.npz';np.savez_compressed(model,**packet)
    def classify(data):
        flag=apply(*(data[k] for k in ('scores','margin','direction','zero','common')))
        p=data['parent']
        return np.where(flag,np.where(p==.5,np.nextafter(.5,0),1-p),p)
    p=classify(packet)
    with np.load(model) as restored:again=classify(restored)
    np.testing.assert_array_equal(p,again)
    csv=out/'submission.csv'
    pd.DataFrame(dict(PassengerId=ids[n:],Transported=p>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids[n:],probability=p,reload_probability=again)).to_csv(out/'test_probabilities.csv',index=False)
    check=validate_submission(csv,ROOT/'data/raw/test.csv')
    assert not any(json.loads(r.read_text()).get('file_sha256')==check['sha256'] for r in (ROOT/'reports').glob('*/online_attempts/*.json'))
    version=NAME.removeprefix('proposal_')
    for d in [out,ROOT/'reports'/NAME]:
        write(d/'manifest.json',dict(version=version,**check,parents={PARENT:digest},training_rows=n,
                      model_sha256=sha256(model),changed=int(((p>=.5)!=hard).sum()),reload_difference=0))
        write(d/'selection.json',dict(version=version,local=report,
              limitation='Zero-charge subgroup selected on the first two splits. Third split refits the likelihood, while passenger labels and frozen baseline are shared.'))


if __name__=='__main__':
    with threadpool_limits(2):run()
