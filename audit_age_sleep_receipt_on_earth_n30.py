"""Locate prior age/receipt corrections within the two large persistent-error directions."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import FEES, ROOT, count
from four_tied_releases_n30 import data
from reconcile_age_sleep_receipt_conditionals_n30 import OUT,proposals


def run():
    f,y,_,ids,folds,conf,base,masks,_,_=data();n=len(y)
    with np.load(OUT/'aligned.npz') as z:
        for k,v in [('ids',ids),('y',y)]:np.testing.assert_array_equal(z[k],v)
        scope=z['untouched'];b=z['incumbent'];good=z['eligible']
        parts=[proposals(z[tag],b,conf) for tag in [*folds,'30617']]
    charges=f[FEES].gt(0).to_numpy()
    zero=~charges.any(1)&b
    mixed=charges[:,[0,3,4]].any(1)&charges[:,[1,2]].any(1)&~b
    earth=f.HomePlanet.eq('Earth').to_numpy();sleep=f.CryoSleep.eq(True).to_numpy()
    zones=dict(zero=scope&zero,earth_zero=scope&zero&earth,earth_sleep_zero=scope&zero&earth&sleep,
               other_zero=scope&zero&~earth,mixed=scope&mixed,earth_mixed=scope&mixed&earth)
    wrong=y!=b[:n]
    report=dict(scopes={key:dict(errors=int((wrong&zone[:n]).sum()),correct=int((~wrong&zone[:n]).sum()),
                                 test=int(zone[n:].sum())) for key,zone in zones.items()})
    for key in parts[0]:
        votes=[x[key]&good for x in parts]
        ballots={**dict(zip([*folds,'30617'],votes,strict=True)),'two_of_three':np.sum(votes,axis=0)>=2}
        report[key]={tag:{name:dict(**count(flag[:n],zone[:n],wrong),test=int((flag[n:]&zone[n:]).sum()))
                          for name,zone in zones.items()} for tag,flag in ballots.items()}
    report['method']='Decompose previous passenger-level cross-fitted conditional-joint votes in the 483-error population. Earth, recorded sleep and zero or mixed purchases are observed attributes, no target labels enter group definitions.'
    (ROOT/'reports/nov23_matched_learning_curve/audit_age_sleep_receipt_on_earth_n30.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report['scopes'],flush=True)
    for k in parts[0]:print(k,report[k]['two_of_three'],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
