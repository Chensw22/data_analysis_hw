"""Confirm complementary receipt objections in a test-replayable population of common errors."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,FEES,ROOT,count
from cabin_basket_champion_n29 import NAME as PARENT, source
from combine_order_and_receipt_exceptions_n30 import merged
from confirm_zero_pair_majority_n30 import SEEDS
from locate_unrecovered_passengers_n30 import inventory
from refit_zero_receipt_dissent_panel_n30 import OUT as PANEL
from replicate_orthogonal_zero_exceptions_n30 import OUT as ORTHOGONAL
from replicate_zero_order_receipt_pair_n30 import fit_extra
from three_tied_releases_n30 import data
from verify_zero_receipt_density_n29 import sha256,validate_submission,write

NAME='proposal_n30_confirmed_untouched_zero_orders'


def selection(z):
    scope=z['zero']&z['historical'].all(0)&~z['old'].any(axis=(0,2))&~z['new'].all(0).any(1)
    first=z['orthogonal'].all(0)&z['orthogonal_extra'].any(0)
    peer=(z['peer']<0).all(0)&((z['peer_extra']<0).sum(0)>=2)&~z['solo']
    return scope&(z['parent']>=.5)&(first|peer)


def replay(z):
    p=z['parent']
    return np.where(selection(z),np.where(p==.5,np.nextafter(.5,0),1-p),p)


def evaluate(f,y,ids,folds,conf,base,masks,solo,same):
    n=len(y)
    g=f.PassengerId.str[:4].to_numpy()
    b=base['random']
    fees=f[FEES]
    pos=fees.gt(0).to_numpy()
    zero=~pos.any(1)&fees.notna().all(axis=1).to_numpy()
    mixed=pos[:,[1,2]].any(1)&pos[:,[0,3,4]].any(1)
    available=zero&~solo&same['random']&same['ordered']&(b==base['ordered'])
    with np.load(PANEL/'aligned.npz') as z:
        np.testing.assert_array_equal(ids,z['ids'])
        historical=np.stack([z['historic_'+t] for t in folds])&(b==base['ordered'])
        old=np.stack([z[t+'_old'] for t in folds])
        new=np.stack([z[t+'_new'] for t in folds])
        orth=np.stack([z[t+'_orthogonal'] for t in folds])
    with np.load(ORTHOGONAL/'aligned.npz') as z:
        np.testing.assert_array_equal(ids,z['ids'])
        orth_extra=z['votes']
        orth_confirmed=z['primary']
    scope=zero&b&historical.all(0)&~old.any(axis=(0,2))&~new.all(0).any(1)
    silent,rescued=inventory(f,y,ids,folds,conf,base)
    np.testing.assert_array_equal(scope[:n],zero[:n]&b[:n]&silent&~rescued)
    assert (scope[:n]&(b[:n]!=y)).sum()==242
    peer=np.stack([merged(ids,fold,t,y,zero,mixed)[:,3] for t,fold in folds.items()])
    # Use exactly the previously fitted passenger sets and training sizes. Ineligible rows abstain.
    peer_extra=np.stack([fit_extra(f,y,g,ids,zero,mixed,available,seed)[:,1] for seed in SEEDS])
    peer_seed=(peer<0).all(0)&scope&~solo
    validated=peer_seed&((peer_extra<0).sum(0)>=2)
    repeat=orth_confirmed|validated
    def stats(flag):
        return dict(all=count(flag[:n],masks['random']['all'],b[:n]!=y),
                    fresh=count(flag[:n],masks['random']['new_orders'],b[:n]!=y),
                    solo=count(flag[:n],masks['random']['all']&solo[:n],b[:n]!=y),test=int(flag[n:].sum()))
    stats_by_split={str(seed):stats((v<0)&scope&~solo) for v,seed in zip(peer_extra,SEEDS,strict=True)}
    outputs={key:stats(flag) for key,flag in dict(original_peer=peer_seed,confirmed_peer=validated,
            confirmed_orthogonal=orth_confirmed,intersection=orth_confirmed&validated,combined=repeat).items()}
    np.testing.assert_array_equal(orth_confirmed,orth.all(0)&orth_extra.any(0)&scope)
    p,official,digest=source(PARENT,f.iloc[n:])
    np.testing.assert_array_equal(official,b[n:])
    packet=dict(parent=p,ids=ids[n:],zero=zero[n:],historical=historical[:,n:],old=old[:,n:],new=new[:,n:],
                orthogonal=orth[:,n:],orthogonal_extra=orth_extra[:,n:],peer=peer[:,n:],peer_extra=peer_extra[:,n:],solo=solo[n:])
    np.testing.assert_array_equal(selection(packet),repeat[n:])
    result=outputs['combined']
    select=result['test']>0 and result['all']['fixed']>result['all']['harmed'] and outputs['confirmed_peer']['all']['fixed']>=outputs['confirmed_peer']['all']['harmed']
    report=dict(selected=select,results=outputs,extra_peer_partitions=stats_by_split,
                method='Require no objections from the original six applicable votes on either allocation and no repeated '
                'objection from any of the next four. On complete zero receipts, change transported to not transported '
                'if the receipt contrast objects on both original allocations and at least one of two extra fits; or if '
                'the peer posterior objects in both originals and at least two of three extra fits. All decisions and '
                'matched training-size test votes are saved. These labels and populations were examined during development.')
    return repeat,packet,report


def run():
    f,y,_,ids,folds,conf,base,masks,solo,same=data()
    n=len(y)
    repeat,packet,report=evaluate(f,y,ids,folds,conf,base,masks,solo,same)
    _,_,digest=source(PARENT,f.iloc[n:])
    write(ROOT/'reports/nov23_matched_learning_curve/corroborate_untouched_zero_orders_n30.json',report)
    print(report,flush=True)
    if not report['selected']:return
    result=report['results']['combined']
    dst=ART/NAME;dst.mkdir(exist_ok=True);model=dst/'inputs.npz'
    np.savez_compressed(model,**packet)
    pred=replay(packet)
    with np.load(model) as z:again=replay(z)
    np.testing.assert_array_equal(pred,again)
    csv=dst/'submission.csv'
    pd.DataFrame(dict(PassengerId=ids[n:],Transported=pred>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids[n:],probability=pred,reload_probability=again)).to_csv(dst/'test_probabilities.csv',index=False)
    checked=validate_submission(csv,ROOT/'data/raw/test.csv')
    duplicates=[v for v in (ROOT/'reports').glob('*/online_attempts/*.json') if json.loads(v.read_text()).get('file_sha256')==checked['sha256']]
    if duplicates:
        report.update(selected=False,already_scored=[str(p.relative_to(ROOT)) for p in duplicates])
        write(ROOT/'reports/nov23_matched_learning_curve/corroborate_untouched_zero_orders_n30.json',report)
        return
    version=NAME.removeprefix('proposal_')
    for folder in [dst,ROOT/'reports'/NAME]:
        write(folder/'selection.json',dict(version=version,**report))
        write(folder/'manifest.json',dict(**checked,version=version,training_rows=n,parents={PARENT:digest},
              changed=result['test'],model_sha256=sha256(model),reload_difference=0))


if __name__=='__main__':
    with threadpool_limits(1):run()
