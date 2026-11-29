"""Test whether the spacing of recorded cabin numbers identifies exceptions among zero bills."""
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from adjudicate_tied_release_objections_n29 import evidence
from age_hazard_evidence_n29 import FEES, ROOT
from exceptional_service_gap_n29 import features as bill_features
from remaining_shared_misses_after_panels_n29 import restore
from tied_cabin_age_releases_n29 import data

REPORT = ROOT/'reports/nov23_matched_learning_curve/zero_spending_counterexamples_n29.json'


def cabin_layout(frame):
    # A missing number is a gap in the public manifest. Occupancy outside this manifest is unknown.
    cab = frame.Cabin.str.split('/', expand=True)
    number = pd.to_numeric(cab[1]).to_numpy()
    size = len(frame)
    shape = np.full((size, 12), np.nan)
    for _, ix in frame.groupby([cab[0], cab[2]]).indices.items():
        levels = np.unique(number[ix]).astype(int)
        k = number[ix].astype(int)
        rank = np.searchsorted(levels, k)
        # Do not count corridor ends as large gaps.
        left = np.where(rank>0, k-levels[np.maximum(0,rank-1)]-1, np.nan)
        right = np.where(rank+1<len(levels), levels[np.minimum(rank+1,len(levels)-1)]-k-1, np.nan)
        x = [left, right]
        for width in (3, 9, 27):
            start, stop = np.maximum(k-width,levels[0]), np.minimum(k+width,levels[-1])
            low_missing = k-start-(rank-np.searchsorted(levels,start))
            high_missing = stop-k-(np.searchsorted(levels,stop,side='right')-rank-1)
            x.extend([low_missing/np.maximum(1,k-start), high_missing/np.maximum(1,stop-k)])
        breaks = np.flatnonzero(np.diff(levels)>1)
        lo = np.r_[0,breaks+1]
        hi = np.r_[breaks,len(levels)-1]
        run = np.searchsorted(hi, rank)
        x.extend([np.log1p(rank-lo[run]), np.log1p(hi[run]-rank), np.log1p(hi[run]-lo[run]+1),
                  ((rank-lo[run])+.5)/(hi[run]-lo[run]+1)])
        shape[ix] = np.column_stack(x)
    group = frame.PassengerId.str[:4]
    categ = pd.DataFrame(dict(planet=frame.HomePlanet, sleep=frame.CryoSleep, deck=cab[0], side=cab[2],
                              route=frame.Destination, vip=frame.VIP)).astype('string').fillna('unknown')
    cell = categ['sleep']+'/'+categ['planet']+'/'+categ['deck']
    base = np.c_[pd.get_dummies(categ).astype(float),number,frame.Age,group.map(group.value_counts()),
                 frame.Cabin.map(frame.Cabin.value_counts()),frame[FEES].isna().sum(axis=1)]
    return base,shape,cell


def neglected(frame, y, ids, folds, conf, parent, masks, same, solo):
    n = len(y)
    paid = frame[FEES].gt(0).any(axis=1).to_numpy()
    _,_,_,eligible = bill_features(frame)
    common = (parent['random'][:n]==parent['ordered'][:n]) & ~paid[:n] & parent['random'][:n]
    banks = {}
    for tag, fold in folds.items():
        common &= masks[tag]['hard'] & same[tag][:n]
        b = parent[tag]
        orient = np.where(b[:n],-1.,1.)
        old = evidence(tag,b,ids,y,conf,paid,solo)[0][:n]
        parts = [restore('independent_order_panels',tag,fold,ids,'raw')[:,:,0].mean(1),
                 restore('learned_travel_companions',tag,fold,ids,'scores')[:,:,1].mean(1),
                 restore('exceptional_service_gap',tag,fold,ids,'scores',eligible)[:,2]]
        banks[tag] = np.c_[old,np.stack(parts,axis=1)*orient[:,None]>0]
    unreached = common & ~(banks['random'] & banks['ordered']).any(1)
    assert int((unreached & ~y).sum()) == 301
    return unreached, ~paid


def design_offset(cell, y, t, q):
    # Estimate the prevalence on the exact sleep/planet/deck matched training bookings.
    size = np.bincount(cell[t],minlength=cell.max()+1)
    cases = np.bincount(cell[t],weights=(~y[t]).astype(float),minlength=len(size))
    return logit((cases[cell[q]]+6*(~y[t]).mean())/(size[cell[q]]+6))


def shuffle(x,cell,ix,rng):
    out = x[ix].copy()
    for c in np.unique(cell[ix]):
        m = np.flatnonzero(cell[ix]==c)
        out[m] = out[rng.permutation(m)]
    return out


def residual_model(x,offset,y,t,q):
    # sklearn accepts a fitted initializer for classic gradient boosting but not
    # a vector of offsets here; weighting the two outcomes equalizes each cell's baseline.
    weights = np.where(y[t],1/expit(-offset[t]),1/expit(offset[t])).clip(None,40)
    model = HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=7,min_samples_leaf=38,
        l2_regularization=4,learning_rate=.055,early_stopping=False,random_state=29331)
    model.fit(x[t],~y[t],sample_weight=weights/weights.mean())
    return model.decision_function(x[q])


def paired(mask,wrong):
    return [int((mask&wrong).sum()),int((mask&~wrong).sum())]


def main():
    f,y,g,ids,folds,confidence,parent,masks,solo,same=data()
    n=len(y)
    target,zero = neglected(f,y,ids,folds,confidence,parent,masks,same,solo)
    x,shape,cell_name = cabin_layout(f)
    cell=pd.factorize(cell_name)[0]
    group=f.PassengerId.str[:4].to_numpy()
    results={}
    for tag, fold in folds.items():
        score=np.zeros((len(f),3))
        for k in range(9):
            t=np.flatnonzero((fold!=k)&zero[:n])
            q=np.flatnonzero(fold==k) if k<8 else np.arange(n,len(f))
            assert not np.isin(group[t],group[q]).any()
            bias=design_offset(cell,y,t,np.arange(len(f)))
            rng=np.random.default_rng(29159+k)
            fake=np.zeros_like(shape)
            fake[t]=shuffle(shape,cell,t,rng)
            zq=q[zero[q]]
            fake[zq]=shuffle(shape,cell,zq,rng)
            for j,xx in enumerate((x,np.c_[x,shape],np.c_[x,fake])):
                score[q,j]=residual_model(xx,bias,y,t,q)+bias[q]
        b=parent[tag]
        eligible=b&zero
        # Only flip if the new model both opposes the true parent and supplies more
        # incremental adverse log odds than its archived confidence proxy.
        increase=score[:,1]-score[:,0]
        rules={'layout_correction':eligible&(score[:,1]>0)&(increase>confidence),
               'layout_new_crossing':eligible&(score[:,1]>0)&(score[:,0]<=0),
               'sham_correction':eligible&(score[:,2]>0)&(score[:,2]-score[:,0]>confidence),
               'raw_control':eligible&(score[:,0]>0),'raw_layout':eligible&(score[:,1]>0)}
        wrong=y!=b[:n]
        scope={'all':masks[tag]['all'],'target_and_comparators':target,'fresh_orders':masks[tag]['new_orders']}
        result={}
        for key,flag in rules.items():
            result[key]={s:paired(mask&flag[:n],wrong) for s,mask in scope.items()}
            result[key]['test_flips']=int(flag[n:].sum())
        q=target
        diagnostic=dict(target_full_controls=paired(q,wrong),
            auc=[float(roc_auc_score(~y[q],col[q])) for col in score[:n].T],
            logloss=[float((np.logaddexp(0,col[q])-col[q]*(~y[q])).mean()) for col in score[:n].T])
        cells={}
        concordance=np.zeros(3)
        n_pairs=0
        for name in np.unique(cell_name[:n][q]):
            mask=q&(cell_name[:n].to_numpy()==name)
            cases=int((mask & wrong).sum())
            controls=int((mask & ~wrong).sum())
            pairs=cases*controls
            if pairs:
                delta=score[:n,1]-score[:n,0]
                sham_delta=score[:n,2]-score[:n,0]
                concordance+=pairs*np.array([roc_auc_score(wrong[mask],v[mask]) for v in (score[:n,0],delta,sham_delta)])
                n_pairs+=pairs
            cells[str(name)]={'cases_controls':paired(mask,wrong),
                'primary_fixed_harmed':paired(mask&rules['layout_correction'][:n],wrong)}
        diagnostic['matched_pair_count']=n_pairs
        diagnostic['within_cell_auc_control_layout_increment_sham_increment']=(concordance/n_pairs).tolist()
        results[tag]=dict(rules=result,target=diagnostic,matched_cells=cells)
        print(tag,diagnostic,result,flush=True)
    desc=dict(parent='59109605, public 0.82534',mechanism='Local gaps and uninterrupted stretches in cabin numbering on the recorded deck and side (both directions at 3/9/27 berths). No test or neighboring outcome is a feature. The complete unlabeled manifest is used to map cabin geometry, including test fields.',
        controls='All models condition on the training prevalence within the same declared sleep, planet and deck. The same outcome-weighted shallow histogram boosting fit sees raw cabin number, side, age, missing bills, party size, cabin occupancy, destination and VIP. The challenger adds only local gap features. Sham permutes those features within registry strata separately inside train and query.',
        primary='layout_correction',counts='[fixed,harmed]. Target comprises all previously unopposed, zero-positive-charge, parent-true historical consensus passengers including all correct comparators. Reported test changes use the whole eligible population.',
        limitations='Eight held entire-booking folds, random and contiguous, on the same people and historical labels. The previously identified 301 define an audit subset; the candidate is trained on all zero-charge passengers in the training bookings. Gaps denote unrecorded cabin numbers and do not imply physical vacancy.',
        known_features=dict(complete_cabin=int(f.Cabin.notna().sum()),passengers=len(f)),results=results)
    REPORT.write_text(json.dumps(desc,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):
        main()
