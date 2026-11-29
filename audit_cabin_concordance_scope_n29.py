"""Audit observed cabin values and single-field missingness in the scored thirteen corrections."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from coupled_service_champion_n29 import data
from verify_cabin_basket_concordance_n29 import edit,NAME,source


def run():
    f,y,g,ids,folds,conf,base,masks,solo=data()
    n=len(y)
    known=f.Cabin.notna().to_numpy()
    paid=f[FEES].gt(0).any(axis=1).to_numpy()
    scopes=dict(observed_cabin=known,missing_cabin=~known,solo=solo,paid=paid)
    flags={}
    report={}
    with np.load(ART/'nov29_cabin_basket_dependence/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        np.testing.assert_array_equal(z['y'],y)
        for tag in folds:
            b=base[tag]
            flag=edit(z[tag],b,conf)
            flags[tag]=flag
            row={}
            for key,m in scopes.items():
                row[key]=count(flag[:n]&m[:n],masks[tag]['all'],b[:n]!=y)
            row['direction_to_false']=count(flag[:n]&b[:n],masks[tag]['all'],b[:n]!=y)
            report[tag]=row
    np.testing.assert_array_equal(flags['random'][n:],flags['ordered'][n:])
    official=source(NAME,f.iloc[n:])[1]
    flag=flags['random'][n:]
    np.testing.assert_array_equal(base['random'][n:]^flag,official)
    report['test']=dict(changed=int(flag.sum()),to_false=int((flag&~official).sum()),
                        **{s:int((flag&m[n:]).sum()) for s,m in scopes.items()})
    (ROOT/'reports/nov23_matched_learning_curve/scored_cabin_concordance_scope.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
