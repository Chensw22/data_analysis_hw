"""Map the 512 historical errors and evaluate deployable whole-roster correction rules."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,FEES,ROOT,count
from count_broad_agreement_repairs_n30 import OUT as BROAD
from export_mixed_service_identity_evidence_n30 import paired_order_uncertainty
from four_tied_releases_n30 import aligned
from locate_unrecovered_passengers_n30 import inventory
from replicate_pairwise_reversals_n30 import OUT as REPLICATION

REPORT = ROOT/'reports/nov23_matched_learning_curve/broad_repair_frontier_n30.json'
OUT = ART/'nov30_broad_repair_frontier'


def run():
    (f,y,_,ids,folds,conf,base,masks,_,same),released_edits=aligned()
    n=len(y)
    agree=same['random'] & same['ordered'] & (base['random']==base['ordered'])
    silent,recovered=inventory(f,y,ids,folds,conf,base)
    with np.load(ART/'nov30_complete_dissent_panel/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        np.testing.assert_array_equal(z['y'],y)
        scope=z['scope512']
    np.testing.assert_array_equal(scope[:n],silent&~recovered&agree[:n])
    with np.load(BROAD/'aligned.npz') as z:
        for k,v in [('ids',ids),('y',y),('incumbent',base['random']),('eligible',agree),('confidence',conf)]:
            np.testing.assert_array_equal(z[k],v)
        votes=np.stack([z[k] for k in ('joint_receipt','all_trees','learned_pairs')])
    with np.load(REPLICATION/'aligned.npz') as z:
        for k,v in [('ids',ids),('y',y),('eligible',agree)]:np.testing.assert_array_equal(z[k],v)
        ranks=z['votes']
    b=base['random'];wrong=(y!=b[:n])
    assert (scope[:n]&wrong).sum()==512
    any_vote=votes.any(0)
    accepted=ranks[:3].sum(0)>=2
    confirmed=accepted&ranks[3:].any(0)
    low=conf<np.log(1.5)
    plans=dict(any=any_vote,two=votes.sum(0)>=2,original_pairs=accepted,replicated_pairs=confirmed,
               low_confidence_vote=low&any_vote,combined=confirmed|(low&any_vote))
    charges=f[FEES]
    positive=charges.gt(0).to_numpy()
    no_charge=~positive.any(1)
    mixed=positive[:,[1,2]].any(1)&positive[:,[0,3,4]].any(1)
    cells=dict(zero_positive=no_charge & b, mixed_negative=mixed & ~b,
               other_negative=~mixed & ~b, paid_positive=~no_charge & b)
    assert np.stack(list(cells.values())).sum(0).min()==1 and np.stack(list(cells.values())).sum(0).max()==1
    def row(zone):
        m=zone[:n]
        return dict(errors=int((wrong&m).sum()),otherwise_correct=int((~wrong&m).sum()),test=int(zone[n:].sum()))
    unseen=scope & ~any_vote
    comparable=masks['random']['all']
    parent_correct=int((comparable & ((b[:n]^released_edits[:n])==y)).sum())
    size=int(comparable.sum())
    assert not (scope & released_edits).any()
    report=dict(scope=row(scope),parent_comparable_rows=size,parent_correct=parent_correct,
                parent_local_accuracy=parent_correct/size,
                minimum_net_gain_for_local_85=int(np.floor(.85*size))+1-parent_correct,
                unrecovered={k:row(unseen & c) for k,c in cells.items()},
                untouched=row(unseen),results={},method='The full 512-error population is exactly reconstructed '
                'without outcomes on test. A proposed change must be in that population. The low-confidence rule '
                'was identified in exploratory three-model comparisons; all estimates here reuse the same local outcomes.')
    for name,change in plans.items():
        flag=scope&change
        gain=count(flag[:n],comparable,wrong)
        report['results'][name]=dict(overall=count(flag[:n],masks['random']['all'],wrong),
              absolute_local_accuracy=(parent_correct+gain['fixed']-gain['harmed'])/size,
              later=count(flag[:n],masks['random']['new_orders'],wrong),test=int(flag[n:].sum()),
              in_scope=count(flag[:n],scope[:n],wrong),
              cells={k:count(flag[:n],c[:n],wrong) for k,c in cells.items()},
              paired=paired_order_uncertainty(f.PassengerId.str[:4].to_numpy()[:n],
                     masks['random']['all'],flag[:n],wrong))
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,scope=scope,b=b,**plans)
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run()
