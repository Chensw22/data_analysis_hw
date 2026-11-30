"""Test the frozen two-of-three booking correction using a second complete three-partition panel."""
import numpy as np
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import FEES, ROOT, count
from combine_order_and_receipt_exceptions_n30 import merged
from locate_unrecovered_passengers_n30 import inventory
from replicate_zero_order_receipt_pair_n30 import export, fit_extra
from three_tied_releases_n30 import data
from verify_zero_receipt_density_n29 import write

NAME='proposal_n30_confirmed_zero_pair_majority'
SEEDS=(39103,39119,39139)


def run():
    f,y,_,ids,folds,conf,base,masks,solo,same=data()
    n=len(y)
    cost=f[FEES]
    paid=cost.gt(0).to_numpy()
    zero=(~paid.any(1))&cost.notna().all(axis=1).to_numpy()
    mixed=paid[:,[1,2]].any(1)&paid[:,[0,3,4]].any(1)
    b=base['random']
    eligible=zero&~solo&same['random']&same['ordered']&(b==base['ordered'])
    group=f.PassengerId.str[:4].to_numpy()
    def compute(seed):
        return fit_extra(f,y,group,ids,zero,mixed,eligible,seed)
    odds=[np.where(eligible[:,None],merged(ids,fold,tag,y,zero,mixed)[:,[0,3]],0.) for tag,fold in folds.items()]
    odds=np.stack([*odds,compute(39019)])
    trial=np.stack([compute(seed) for seed in SEEDS])
    original=(odds<0).all(2)&eligible&b
    fresh=(trial<0).all(2)&eligible&b
    first=original.sum(0)>=2
    second=fresh.sum(0)>=2
    silent,rescued=inventory(f,y,ids,folds,conf,base)
    def stats(flag):
        return dict(all=count(flag[:n],masks['random']['all'],y!=b[:n]),
                    new_orders=count(flag[:n],masks['random']['new_orders'],y!=b[:n]),
                    remaining=count(flag[:n],silent&~rescued,y!=b[:n]),test=int(flag[n:].sum()))
    agreement=stats(first&second)
    check=stats(second)
    select=check['all']['fixed']>check['all']['harmed'] and agreement['all']['fixed']>agreement['all']['harmed'] and agreement['test']>0
    report=dict(original=stats(first),replication=check,overlap=agreement,
                replication_components={str(seed):stats(flag) for seed,flag in zip(SEEDS,fresh,strict=True)},
                selected=select,method='Freeze the original three-model majority and its six test edits. Refit the same procedure '
                'as a complete panel on three further random whole-order allocations. Test size and training size match for '
                'each passenger. Assess whether the majority has positive net and the intersection of the two panels '
                'has positive local net and a test passenger. If so export the original six edits, preserving the frozen model. '
                'Both panels share the labeled passengers; a favorable outcome is exploratory.')
    assert report['original']['all']=={'fixed':4,'harmed':1} and report['original']['test']==6
    write(ROOT/'reports/nov23_matched_learning_curve/confirm_zero_pair_majority_n30.json',report)
    print(report,flush=True)
    if select:
        export(NAME,f,n,ids,b,eligible,odds,original,report)


if __name__=='__main__':
    with threadpool_limits(1):run()
