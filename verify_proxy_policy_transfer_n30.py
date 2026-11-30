"""Transfer validated corrections only when the proxy and scored model make the identical original decision."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,ROOT,count
from export_mixed_service_identity_evidence_n30 import paired_order_uncertainty
from tabicl_pair_evidence_n30 import TAGS
from transfer_challenger_reliability_n30 import OUT as POLICY

OUT=ART/'nov30_verify_proxy_policy_transfer'
REPORT=ROOT/'reports/nov23_matched_learning_curve/verify_proxy_policy_transfer_n30.json'


def run():
    with np.load(ART/'nov30_release_and_protocol_disagreement/aligned.npz') as z:
        ids=z['ids'];y=z['y'];parent=z['reference'];known=z['known'];later=z['later']
        district=z['other_common'];quiet=z['historical_quiet']
    n=len(y);plans={};native={}
    for tag in TAGS:
        with np.load(POLICY/f'{tag}.npz') as z:
            np.testing.assert_array_equal(z['ids'],ids);np.testing.assert_array_equal(z['y'],y)
            p=z['native'][:,0];sub=z['probability'][:,0];baseline=z['original'][:,0]
        before=baseline[:n]!=y;match=baseline==parent
        masks=dict(native_linear=p[:,0]>.5,native_both=(p>.5).all(1),
                   transfers_linear=(p[:,0]>.5)&(sub[:,0]>.5),
                   transfers_both=(p>.5).all(1)&(sub>.5).all(1))
        native[tag]={k:count(v[:n],known,before) for k,v in masks.items()}
        plans[tag]={k:v&match for k,v in masks.items()}
    bank=list(plans.values());plans['majority']={k:np.stack([v[k] for v in bank]).sum(0)>=2 for k in bank[0]}
    def stats(v,m):
        flag=v&m;wrong=y!=parent[:n]
        return dict(all=count(flag[:n],known,wrong),later=count(flag[:n],later,wrong),test=int(flag[n:].sum()))
    report={tag:{k:{d:stats(v,m) for d,m in dict(all=np.ones(len(ids),bool),district=district,quiet=quiet).items()}
                 for k,v in row.items()} for tag,row in plans.items()}
    report.update(native_tabicl=native,method='Only transfer when frozen TabICL and the scored incumbent originally share '
                  'the same hard decision for that query. Require original and/or substituted model-error probabilities to '
                  'agree before acting. Compare directly with the same native TabICL error corrections.')
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,**{k:np.stack([v[k] for v in bank]) for k in bank[0]})
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print(report['majority'],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run()
