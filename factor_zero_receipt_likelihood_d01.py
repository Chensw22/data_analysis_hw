"""Use successive absence of service purchases as class-conditional evidence on zero receipts."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from six_scored_releases_d01 import load

OUT = ART / 'dec01_factor_zero_receipt_likelihood'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/factor_zero_receipt_likelihood_d01.json'


def log_absence(x, purchases, y, t, q, columns, steps):
    active = t.copy()
    likelihood = np.zeros((len(q), 2))
    for service in steps:
        event = purchases[:, service].any(1)
        design = np.column_stack([x[active], y[active]])
        model = boost().fit(design, event[active])
        for outcome in (0, 1):
            inputs = np.column_stack([x[q], np.full(len(q), outcome)])
            p = model.predict_proba(inputs)[:, 0].clip(.001, .999)
            likelihood[:, outcome] += np.log(p)
        active = active[~event[active]]
    assert np.array_equal(active, t[~purchases[t][:,columns].any(1)])
    return likelihood[:, 1] - likelihood[:, 0]


def main():
    ids,y,base,known,later,six,_ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')], ignore_index=True)
    np.testing.assert_array_equal(ids,frame.PassengerId)
    reg, _, berth, party = matrices(frame)
    x = np.column_stack([reg, berth, party[:, :4], frame[FEES].isna()])
    buys = frame[FEES].gt(0).to_numpy()
    zero = ~buys.any(1)
    groups = frame.PassengerId.str[:4].astype(int).to_numpy()
    with np.load(ART/'dec01_inventory_support_model_disagreements/aligned.npz') as a:
        np.testing.assert_array_equal(ids,a['ids'])
        quiet = six & ~a['votes'].any(1)
    with np.load(ART/'nov30_tabicl_pair_evidence/reference.npz') as a:
        np.testing.assert_array_equal(ids,a['ids'])
        anchor = np.where(base,1.,-1.) * a['conf']
    wrong = y != base[:n]
    scopes = dict(all=known, common=known & six[:n], previously_unreached=known & quiet[:n], later=known & later)
    def stats(v):
        return {s:count(v[:n],m,wrong) for s,m in scopes.items()} | {'test':int(v[n:].sum())}
    columns = list(range(len(FEES)))
    orders = {'single':[columns], 'forward':[[j] for j in columns], 'reverse':[[j] for j in columns[::-1]]}
    result, plans = {},[]
    OUT.mkdir(exist_ok=True)
    for tag in ('absence-61979','absence-42131','contiguous'):
        fold = groups * 4 // (groups.max()+1) if tag=='contiguous' else allocation(groups,tag,4)
        score = np.full((len(ids),4),np.nan)
        for k in range(4):
            select = (fold[:n]!=k) & ~np.isin(groups[:n],np.unique(groups[:n][later]))
            t = np.flatnonzero(select)
            q = np.flatnonzero((fold==k) & zero)
            assert not np.isin(groups[t],groups[q]).any()
            prior = boost().fit(x[t],y[t]).predict(x[q],raw_score=True)
            direct = boost().fit(x[t[zero[t]]],y[t[zero[t]]]).predict(x[q],raw_score=True)
            score[q,0] = direct
            for i,steps in enumerate(orders.values(),1):
                score[q,i] = prior + log_absence(x,buys,y,t,q,columns,steps)
        assert np.isfinite(score[zero]).all()
        direct, single, forward, reverse = score.T
        pooled = (forward+reverse)/2
        both = zero & ((forward>=0)!=base) & ((reverse>=0)!=base)
        rules = dict(pooled=zero & ((pooled>=0)!=base), agrees_across_orders=both,
                     requires_factorization=both & ((single>=0)==base) & ((direct>=0)==base),
                     transfer_increment=both & (((anchor+pooled-single)>=0)!=base))
        plans.append(rules)
        rows = known & zero[:n]
        result[tag] = dict(correct=(((score[:n][rows]>=0)==y[rows,None]).sum(0)).tolist(),
                           rules={key:stats(flag) for key,flag in rules.items()})
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,scores=score,**rules)
    result['repeated'] = {key:stats(np.stack([r[key] for r in plans]).sum(0)>=2) for key in plans[0]}
    result['population'] = stats(zero)
    REPORT.write_text(json.dumps(dict(reference=59194640,results=result,method=
        'Fit a registration prior on every learning order then apply class-conditional zero-receipt likelihood. '
        'Controls are a direct classifier on the no-positive subgroup and one binary observation indicating '
        'whether any service was purchased. Sequential fits use survivors after each recorded service, in '
        'forward and reverse order. Currency amounts and names are omitted. All late orders are excluded '
        'from the three training designs. Counts refer to absence of a recorded positive entry.'),indent=2)+'\n')
    print(result['population'],result['repeated'])


if __name__=='__main__':
    with threadpool_limits(1):
        main()
