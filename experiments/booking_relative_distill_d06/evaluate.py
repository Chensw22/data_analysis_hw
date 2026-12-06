"""Audit cross-bank disjointness, expected-count conservation and group-weighted rankings."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.booking_relative_distill_d06.run import ARMS, OUT, REPORT, PROTOCOL, complete, edges, write
from experiments.frozen_export_inventory_d06.audit import decisions
from experiments.lightpfn_d02.run import load_manifest
from experiments.receipt_index_directions_d05.run import get_rows
from kaggle_workflow import sha256
from scored_partner_incumbent import load


def summary(y, parent, p):
    old = (parent >= .5) == y
    new = (p >= .5) == y
    fixed = int(np.sum(~old & new))
    harmed = int(np.sum(old & ~new))
    lp = -(y*np.log(p)+(1-y)*np.log1p(-p)).mean()
    before = -(y*np.log(parent)+(1-y)*np.log1p(-parent)).mean()
    return dict(rows=len(y), correct_before=int(old.sum()), correct_after=int(new.sum()), fixed=fixed,
                harmed=harmed, net=fixed-harmed, logloss=float(lp), logloss_minus_parent=float(lp-before))


def rankings(rows, scores, groups, sizes, y):
    orders = complete(rows, groups, sizes)
    a,b,w = edges(orders,y)
    fit = {}
    for name, u in scores.items():
        m = (u[a]-u[b])*(2*y[a]-1)
        assert np.isfinite(m).all()
        fit[name] = dict(pair_accuracy=float(w@((m>0)+.5*(m==0))/w.sum()),
                         pair_logloss=float(w@np.logaddexp(0,-m)/w.sum()))
    return dict(mixed_orders=int(np.rint(w.sum())), pairs=len(w), arms=fit)


def audit(tag, ids, groups, parent):
    t,q = get_rows(tag)
    report = json.loads((REPORT/(tag+'.json')).read_text())
    f = OUT/(tag+'.npz')
    assert sha256(f) == report['packet_sha256']
    with np.load(f) as z:
        for k,value in [('q',q),('t',t),('ids',ids[q]),('parent',parent[q]),('arms',ARMS)]:
            np.testing.assert_array_equal(z[k],value)
        assert z['source'].item() == '59446939' and z['protocol'].item() == sha256(PROTOCOL)
        bank,p,base,utility = (z[k] for k in ('bank','p','base','utility'))
    assert not np.isin(groups[t],groups[q]).any()
    assert not np.isin(groups[q[bank==1]], groups[q[bank==0]]).any()
    # An independent projected-odds audit. Every member's log-odds residual must
    # be the same intercept after subtracting the specified quarter utility change.
    remap = {r:i for i,r in enumerate(q)}
    size = np.bincount(groups)
    orders = complete(q,groups,size)
    expected = np.zeros(len(q),bool)
    for ix in orders.values():
        pos = np.array([remap[r] for r in ix])
        expected[pos] = True
        np.testing.assert_allclose(p[:,pos].sum(1),parent[ix].sum(),rtol=0,atol=1e-11)
        residual = logit(p[:,pos])-logit(parent[ix])-.25*(utility[:,pos]-utility[0,pos])
        # logit amplifies a one-ulp rounded p by 1 / (p*(1-p)) near 0 and 1.
        # Recover the common intercept from the best-conditioned member, then
        # predict the full vector back in measured probability units.
        best = np.abs(p[:,pos]-.5).argmin(axis=1)
        intercept = residual[np.arange(len(p)),best]
        replay = expit(logit(parent[ix])+.25*(utility[:,pos]-utility[0,pos])+intercept[:,None])
        np.testing.assert_allclose(replay,p[:,pos],rtol=0,atol=1e-14)
    np.testing.assert_array_equal(bank>=0,expected)
    assert np.max(abs(base-utility[0])) < 1e-7
    np.testing.assert_array_equal(p[0],parent[q])
    np.testing.assert_array_equal(p[:,~expected],np.tile(parent[q[~expected]],(3,1)))
    return q,p,base,utility


def review():
    _, y, groups, ids = load_manifest()
    n = len(y)
    full = json.loads((REPORT/'full.json').read_text())
    assert sha256(OUT/'full_replay.csv')==full['file']['sha256']
    results = {}
    for prefix in ['fold','alt']:
        roster,truth,parent,known,late = load(alternate=prefix=='alt')
        np.testing.assert_array_equal(roster,ids)
        np.testing.assert_array_equal(truth,y)
        if prefix=='fold':
            q,p,_,_=audit('full',ids,groups,parent)
            np.testing.assert_array_equal(decisions(OUT/'full_replay.csv',ids[q]),p[1]>=.5)
        forecasts = np.full((3,n),np.nan)
        scores = np.full((4,n),np.nan)
        per = {}
        for k in range(5):
            tag = prefix+str(k)
            q,p,base,utility = audit(tag,ids,groups,parent)
            assert np.isnan(forecasts[:,q]).all()
            forecasts[:,q] = p
            scores[:,q] = np.vstack([base,utility])
            per[tag] = {name:summary(y[q],parent[q],p[j]) for j,name in enumerate(ARMS)}
        np.testing.assert_array_equal(np.isfinite(scores[0]),known)
        cells = {}
        for name, mask in [('overall',known),('historical_late_cohort',late)]:
            rows = np.flatnonzero(mask)
            methods = {arm:summary(y[rows],parent[rows],forecasts[j,rows]) for j,arm in enumerate(ARMS)}
            native = dict(zip(['supervised',*ARMS],scores,strict=True))
            native['teacher'] = logit(parent[:n])
            native['after_real_transfer'] = logit(forecasts[1])
            native['after_sham_transfer'] = logit(forecasts[2])
            methods['order_ranking'] = rankings(rows,native,groups,np.bincount(groups),y)
            methods['real_vs_sham'] = summary(y[rows],forecasts[2,rows],forecasts[1,rows])
            cells[name] = methods
        results[prefix] = dict(**cells, per_fold=per)
    net = [results[key]['overall']['real']['net'] for key in ['fold','alt']]
    sham = [results[key]['overall']['sham']['net'] for key in ['fold','alt']]
    qualified = bool(min(net)>=0 and max(net)>0 and sum(net)>sum(sham) and
                     results['fold']['historical_late_cohort']['real']['net']>=0 and
                     not full['official_matches'] and not full['local_matches'])
    results.update(protocol_sha256=sha256(PROTOCOL), full_file=full['file'], full_changed=full['changes'],
                   full_official_matches=full['official_matches'], nominated=qualified,
                   interpretation='The two partitions reuse passengers and are sensitivity checks. Pair metrics average a conditional two-person outcome within each observed mixed booking. Gradients on the self targets vanish at the supervised solution.')
    write('results',results)
    print('real/sham nets',net,sham,'test changed',full['changes'],'nominated',qualified,flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        review()
