"""Estimate the joint probability of observed passenger marks inside honest conditional forest leaves."""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from five_scored_releases_d01 import load
from locate_unresolved_after_pair_training_d01 import OUT as PREVIOUS
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices

OUT = ART/'dec01_reconstruct_joint_manifest_marks'
REPORT = ROOT/'reports/nov23_matched_learning_curve/reconstruct_joint_manifest_marks_d01.json'


def view(frame):
    reg,bills,berth,party = matrices(frame)
    payments = frame[FEES].to_numpy()
    # Missing, zero, up to 150, up to 750, and larger payments remain separate.
    money = np.where(np.isnan(payments),0,1+np.digitize(np.nan_to_num(payments),[1,151,751]))
    room = frame.Cabin.str.split('/',expand=True)
    booking = frame.PassengerId.str[:4]
    room_number = pd.to_numeric(room[1])
    place = np.column_stack([pd.factorize(room[c].fillna('?'),sort=True)[0] for c in (0,2)] +
                            [np.where(room_number.isna(),0,1+np.digitize(room_number.fillna(0),[250,500,1000,1500])),
                             booking.map(booking.value_counts()).clip(upper=5).to_numpy()-1,
                             pd.to_numeric(frame.PassengerId.str[5:]).clip(upper=5).to_numpy()-1])
    return np.c_[reg,bills,berth,party],dict(bill=(np.c_[reg,berth,party],money),
                                            location=(np.c_[reg,bills],place))


def prepare_mark(mark):
    patterns,codes = np.unique(mark,axis=0,return_inverse=True)
    widths = mark.max(0)+1
    # Use normalized categorical noise for both estimates: every donor emits its recorded mark with
    # probability .85 or a random category with probability .15, independently by field.
    transitions = [.85*np.eye(m)+.15/m for m in widths]
    similarity = np.ones((len(patterns),len(patterns)))
    for j,kernel in enumerate(transitions):
        similarity *= kernel[patterns[:,j,None],patterns[:,j]]
    onehot = np.column_stack([np.eye(m)[mark[:,j]] for j,m in enumerate(widths)])
    # Fixed unlabelled random features of mark combinations let splits depend on more than mean spending.
    rng = np.random.default_rng(71909)
    pair_terms = np.zeros((len(mark),16))
    for j in range(16):
        a,b = rng.choice(mark.shape[1],2,replace=False)
        pair_terms[:,j] = rng.choice([-1.,1.],widths[a])[mark[:,a]]*rng.choice([-1.,1.],widths[b])[mark[:,b]]
    split_target = np.c_[onehot,pair_terms*.5].astype('float32')
    return codes,patterns,widths,transitions,similarity,split_target


def likelihood(bank_marks, query_marks, parts, prior):
    codes,patterns,widths,transitions,kernel,_ = parts
    local,idmap = np.unique(codes[query_marks],return_inverse=True)
    donor,weights = np.unique(codes[bank_marks],return_counts=True)
    total = len(bank_marks)
    joint = np.einsum('i,ij->j',weights,kernel[np.ix_(donor,local)]) + 8*prior[0][local]
    marg = np.ones(len(local))
    for j,width in enumerate(widths):
        freq = np.bincount(patterns[donor,j],weights=weights,minlength=width)
        smoothed = (freq@transitions[j] + 8*prior[1][j])/(total+8)
        marg *= smoothed[patterns[local,j]]
    return np.column_stack([marg,joint/(total+8)])[idmap]


def estimate(x, marks, y, grow, bank, query, seed):
    codes,patterns,widths,transitions,kernel,z = marks
    forest = ExtraTreesRegressor(n_estimators=12,max_features=.8,max_depth=7,min_samples_leaf=40,
                                  n_jobs=1,random_state=seed)
    forest.fit(x[grow],z[grow])
    leaves = forest.apply(x[np.r_[bank,query]])
    result = np.zeros((len(query),2,2))
    for c in (0,1):
        class_bank = bank[y[bank] == c]
        glob = np.bincount(codes[class_bank],minlength=len(patterns))/len(class_bank)
        base = glob@kernel
        margins = [np.bincount(patterns[:,j],weights=glob,minlength=width)@transitions[j]
                   for j,width in enumerate(widths)]
        for leaf in leaves.T:
            raw,hold = leaf[:len(bank)],leaf[len(bank):]
            for node in np.unique(hold):
                local = bank[(raw==node)&(y[bank]==c)]
                chosen = np.flatnonzero(hold==node)
                result[chosen,c] += likelihood(local,query[chosen],marks,(base,margins))
    return result/leaves.shape[1]


def run():
    ids,y,b,known,later,_,_ = load()
    n = len(y)
    f = pd.concat([pd.read_csv(ROOT/'data/raw'/name) for name in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(ids,f.PassengerId)
    with np.load(PREVIOUS/'aligned.npz') as z:
        for key,val in [('ids',ids),('parent',b),('y',y)]:
            np.testing.assert_array_equal(z[key],val)
        region = z['new']
    x,views = view(f)
    marks = {k:prepare_mark(m) for k,(_,m) in views.items()}
    g = f.PassengerId.str[:4].to_numpy()
    fees = f[FEES].gt(0).to_numpy()
    areas = dict(all=np.ones(len(ids),bool),remaining=region,zero=region&~fees.any(1)&b,
                 mixed=region&fees[:,[0,3,4]].any(1)&fees[:,[1,2]].any(1)&~b)
    def stats(flag):
        return {tag:dict(**count(flag[:n],known&area[:n],y!=b[:n]),later=count(flag[:n],later&area[:n],y!=b[:n]),
                         test=int((flag[n:]&area[n:]).sum())) for tag,area in areas.items()}
    OUT.mkdir(exist_ok=True)
    blocks = {};plans = []
    for i,tag in enumerate(('d01-jmark-77317','d01-jmark-62927','contiguous')):
        order,ranks = np.unique(g,return_inverse=True)
        fold = np.minimum(4,5*ranks//len(order)) if tag=='contiguous' else allocation(g,tag,5)
        half = allocation(g,tag+'bank',2)
        scores = {v:np.full((len(ids),5),np.nan) for v in views}
        ll = {v:np.full((n,2),np.nan) for v in views}
        for k in range(5):
            train = np.flatnonzero(fold[:n]!=k)
            q = np.flatnonzero(fold==k)
            assert not np.isin(g[train],g[q]).any()
            baseline = boost().fit(x[train],y[train]).predict(x[q],raw_score=True)
            for v,(context,_) in views.items():
                cond = boost().fit(context[train],y[train]).predict(context[q],raw_score=True)
                parts = []
                for h in (0,1):
                    grow = train[half[train]==h]
                    bank = train[half[train]!=h]
                    assert not np.isin(g[grow],g[bank]).any()
                    parts.append(estimate(context,marks[v],y,grow,bank,q,13211+31*i+2*k+h))
                prob = np.mean(parts,axis=0)
                likelihoods = np.log(prob)
                ratios = likelihoods[:,1]-likelihoods[:,0]
                scores[v][q] = np.c_[baseline,cond,cond[:,None]+ratios,
                                        baseline+ratios[:,1]-ratios[:,0]]
                seen = np.flatnonzero(q<n)
                ll[v][q[seen]] = likelihoods[seen,y[q[seen]].astype(int)]
        record = {};rules = {}
        for v,s in scores.items():
            assert np.isfinite(s).all() and np.isfinite(ll[v]).all()
            direct,context,ind,joint,increment = ((s>=0)!=b[:,None]).T
            for key,mask in dict(joint=joint,joint_only=joint&~ind, added_to_full=increment&~direct,
                                 corroborated=joint&increment&~direct&~ind).items():
                rules[v+'_'+key]=mask
            record[v] = dict(correct=((s[:n]>=0)==y[:,None]).sum(0).tolist(),
                             mean_conditional_log_likelihood=ll[v].mean(0).tolist())
        rules['either_joint_increment'] = rules['bill_corroborated']|rules['location_corroborated']
        rules['both_joint'] = rules['bill_joint']&rules['location_joint']
        blocks[tag]=dict(metrics=record,actions={k:stats(v) for k,v in rules.items()})
        plans.append(rules)
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,fold=fold,**scores)
        print(tag,record,flush=True)
    majority = {k:np.stack([p[k] for p in plans]).sum(0)>=2 for k in plans[0]}
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,b=b,remaining=region,**majority)
    repeated = {k:stats(v) for k,v in majority.items()}
    REPORT.write_text(json.dumps(dict(partitions=blocks,repeated=repeated,
        score_columns=['raw full','context','context plus independent fields','context plus joint fields','raw plus joint minus independent'],
        method='For each charge or location mark, use two disjoint outer-training order halves for growing response-distribution forest partitions and estimating class-specific frequencies in those leaves. Swap the halves and average probabilities. Matched independent controls use identical leaves, observations, per-field smoothing, and global shrinkage. The joint model retains within-passenger tuples. All historical labels are reused for retrospective selection; rankings are not evidence of true test outcomes.'),indent=2)+'\n')
    print(repeated,flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
