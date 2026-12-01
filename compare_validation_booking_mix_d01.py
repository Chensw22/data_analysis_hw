"""Match observable party size and spending mix to the unlabeled competition roster."""
import json

import numpy as np
import pandas as pd

from age_hazard_evidence_n29 import ROOT, FEES
from five_scored_releases_d01 import load as load_fifth
from six_scored_releases_d01 import load

REPORT = ROOT / 'reports/nov23_matched_learning_curve/compare_validation_booking_mix_d01.json'


def run():
    ids,y,base,known,later,six,_=load()
    n=len(y)
    parent=load_fifth()[2]
    frame=pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId,ids)
    groups=frame.PassengerId.str[:4]
    assert not set(groups[:n]) & set(groups[n:])
    size=groups.map(groups.value_counts()).to_numpy()
    fees=frame[FEES].gt(0).to_numpy()
    services=fees[:,[0,3,4]].any(1).astype(int)
    retail=fees[:,[1,2]].any(1).astype(int)
    bill=retail+2*services
    strata=(np.minimum(size,3)-1)*4+bill
    test_counts=np.bincount(strata[n:],minlength=12)
    correct=base[:n]==y
    gain=correct.astype(int)-(parent[:n]==y).astype(int)
    test_weights=test_counts/test_counts.sum()
    sizes={'solo':size==1,'pair':size==2,'three_or_more':size>=3}
    def summarize(v):
        local_counts=np.bincount(strata[:n][v],minlength=12)
        present=local_counts>0
        weight=test_weights[present]
        standardized={}
        for name,score in [('correct',correct),('gain_over_fifth',gain)]:
            sums=np.bincount(strata[:n][v],weights=score[v],minlength=12)
            rates=sums[present]/local_counts[present]
            standardized[name]=float(rates@weight/weight.sum())
        return dict(rows=int(v.sum()),correct=int(np.sum(correct&v)),net_over_fifth=int(gain[v].sum()),
                    test_share_covered=float(weight.sum()),standardized_on_covered_test_strata=standardized,
                    by_party_size={name:dict(rows=int((v&m[:n]).sum()),common_errors=int(
                        (v&m[:n]&six[:n]&~correct).sum())) for name,m in sizes.items()},
                    by_size_and_bill=local_counts.tolist())
    result={tag:summarize(v) for tag,v in [('all',known),('early',known&~later),('reserved_late',known&later)]}
    report=dict(local=result,test=dict(rows=len(ids)-n,by_party_size={s:int(m[n:].sum()) for s,m in sizes.items()},
                 by_size_and_bill=test_counts.tolist()),reference=59194640,
                 method='Direct standardization across 12 observable size-by-receipt cells: solo, pair, 3+ '
                 'times no recorded positive spending, retail only, personal-service only, or both. Only '
                 'represented cells enter the weighted accuracy. These are estimates from local replay, '
                 'not official test scores. A missing charge is not evidence of positive spending.')
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    run()
