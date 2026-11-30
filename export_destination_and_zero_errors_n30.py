"""Freeze a three-allocation destination model with an independently replicated complete-zero correction."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count
from audit_shared_failure_directions_n29 import test_consensus
from cabin_basket_champion_n29 import NAME as PARENT, source
from corroborate_untouched_zero_orders_n30 import NAME as ZERO, evaluate, replay as zero_replay
from locate_unrecovered_passengers_n30 import inventory
from receipt_conditioned_destination_n30 import OUT as ROUTE
from three_tied_releases_n30 import data
from verify_zero_receipt_density_n29 import sha256, validate_submission, write

NAME='proposal_n30_destination_and_zero_errors'


def route_votes(lr,b,conf,eligible):
    return (lr*np.where(b,-1.,1.)>conf)&eligible


def replay(z):
    p=z['parent']
    votes=route_votes(z['route'],p>=.5,z['conf'],z['eligible'])
    edit=(votes.sum(0)>=2)|((z['zero_probability']>=.5)!=(p>=.5))
    return np.where(edit,np.where(p==.5,np.nextafter(.5,0),1-p),p)


def run():
    f,y,_,ids,folds,conf,base,masks,solo,same=data()
    n=len(y);b=base['random'];idx=pd.Index(ids)
    eligible=np.r_[masks['random']['hard']&masks['ordered']['hard'],test_consensus(f,y,ids)]
    eligible&=same['random']&same['ordered']&(b==base['ordered'])&f.Destination.notna().to_numpy()
    odds=[]
    for tag in ['random','ordered','replicate']:
        values=np.full(len(ids),np.nan)
        for k in range(8):
            with np.load(ROUTE/f'{tag}_{k}.npz') as z:
                q=idx.get_indexer(z['ids']);t=z['t']
                np.testing.assert_array_equal(z['labels'],y[t])
                assert (q>=0).all() and np.isnan(values[q]).all() and not np.isin(f.PassengerId.str[:4].to_numpy()[q],f.PassengerId.str[:4].to_numpy()[t]).any()
                values[q]=z['scores'][:,2]
        assert np.isfinite(values).all()
        odds.append(values)
    odds=np.stack(odds)
    ballot=route_votes(odds,b,conf,eligible)
    geo=ballot.sum(0)>=2
    z_edit,_,_=evaluate(f,y,ids,folds,conf,base,masks,solo,same)
    with np.load(ART/ZERO/'inputs.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids[n:])
        zero_p=zero_replay(z)
    np.testing.assert_array_equal((zero_p>=.5)!=b[n:],z_edit[n:])
    silent,corrected=inventory(f,y,ids,folds,conf,base)
    def row(flag):
        return dict(all=count(flag[:n],masks['random']['all'],b[:n]!=y),
                    remaining=count(flag[:n],silent&~corrected,b[:n]!=y),
                    new_orders=count(flag[:n],masks['random']['new_orders'],b[:n]!=y),
                    test=int(flag[n:].sum()))
    combined=geo|z_edit
    primary=row(combined)
    rows={k:row(v) for k,v in dict(destination=geo,zero=z_edit,overlap=geo&z_edit,combined=combined).items()}
    assert rows['destination']['all']=={'fixed':13,'harmed':6} and rows['zero']['all']=={'fixed':4,'harmed':1}
    per_fit={k:row(v|z_edit) for k,v in zip(['random','ordered','replicate'],ballot,strict=True)}
    chosen=all(v['all']['fixed']>v['all']['harmed'] for v in per_fit.values()) and primary['all']['fixed']>primary['all']['harmed']
    report=dict(results=rows,per_route_fit_with_frozen_zero=per_fit,selected=chosen,
                method='Take the majority of three held-booking destination likelihood ratios conditioned on receipts, '
                'each exceeding the incumbent margin in the opposing direction. Also accept the separately replicated '
                'zero-receipt repairs. Both rules overturn the same parent prediction when they overlap. '
                'The three routing fits and historical region are adaptive local validation on the same passengers.')
    print(report,flush=True)
    if not chosen:raise ValueError('Paired local comparisons no longer positive')
    p,hard,digest=source(PARENT,f.iloc[n:])
    np.testing.assert_array_equal(hard,b[n:])
    packet=dict(ids=ids[n:],parent=p,eligible=eligible[n:],conf=conf[n:],route=odds[:,n:],zero_probability=zero_p)
    dst=ART/NAME;dst.mkdir(exist_ok=True);model=dst/'inputs.npz'
    np.savez_compressed(model,**packet)
    pred=replay(packet)
    with np.load(model) as z:again=replay(z)
    np.testing.assert_array_equal(pred,again)
    np.testing.assert_array_equal((pred>=.5)!=hard,combined[n:])
    csv=dst/'submission.csv'
    pd.DataFrame(dict(PassengerId=ids[n:],Transported=pred>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids[n:],probability=pred,reload_probability=again)).to_csv(dst/'test_probabilities.csv',index=False)
    checked=validate_submission(csv,ROOT/'data/raw/test.csv')
    assert not any(json.loads(v.read_text()).get('file_sha256')==checked['sha256'] for v in (ROOT/'reports').glob('*/online_attempts/*.json'))
    version=NAME.removeprefix('proposal_')
    for folder in [dst,ROOT/'reports'/NAME]:
        write(folder/'manifest.json',dict(**checked,version=version,training_rows=n,changed=primary['test'],
              parents={PARENT:digest,ZERO:sha256(ART/ZERO/'submission.csv')},model_sha256=sha256(model),reload_difference=0))
        write(folder/'selection.json',dict(version=version,**report))


if __name__=='__main__':
    with threadpool_limits(1):run()
