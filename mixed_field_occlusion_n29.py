"""Cross-fit classifiers under naturally occurring joint registration and charge omissions."""
import json

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from honest_sequential_receipt_density_n28 import OUT as DENSITY, inputs, tied_six, FEES
from kaggle_workflow import sha256, validate_submission
from repeated_archive_misses_n26 import ART, ROOT, cohort, count
from verify_zero_receipt_density_n29 import NAME as BASE, apply as density_edit, source

OUT=ART/'nov29_mixed_field_occlusion'
REPORT=ROOT/'reports/nov23_matched_learning_curve/mixed_field_occlusion.json'
NAME='proposal_n29_mixed_field_occlusion'


def design(frame):
    columns=['HomePlanet','Destination','CryoSleep','VIP','Age','Cabin',*FEES]
    missing=frame[columns].isna().to_numpy()
    def cat(s):
        codes=pd.factorize(s.astype('string'),sort=True)[0].astype(float)
        codes[codes<0]=np.nan
        return codes
    cabin=frame.Cabin.str.split('/',expand=True)
    group=frame.PassengerId.str[:4]
    x=np.column_stack([*[cat(frame[k]) for k in columns[:4]],frame.Age,cat(cabin[0]),cat(cabin[2]),
                       pd.to_numeric(cabin[1]),np.log1p(frame[FEES]),group.map(group.value_counts()),
                       frame.PassengerId.str[-2:].astype(int)])
    # The three cabin components represent exactly one source record.
    owner=np.array([0,1,2,3,4,5,5,5,6,7,8,9,10,11,11])
    return x,missing,owner


def model(x,y):
    clf=HistGradientBoostingClassifier(max_iter=145,max_leaf_nodes=15,min_samples_leaf=35,
        learning_rate=.07,l2_regularization=5,early_stopping=False,
        categorical_features=np.isin(np.arange(x.shape[1]),[0,1,2,3,5,6]),random_state=29156)
    return clf.fit(x,y)


def simulate(x,masks,train,query,y,owner):
    pattern=masks[train]
    bank=pattern[pattern[:,:6].any(1)&pattern[:,6:].any(1)]
    patterns,freq=np.unique(bank,axis=0,return_counts=True)
    assert len(patterns)>=10
    expanded=np.c_[patterns,np.zeros(len(patterns),bool)][:,owner]
    rng=np.random.default_rng(29156)
    def augmented(rows):
        donor=rng.choice(len(freq),len(rows),p=freq/freq.sum())
        return np.where(expanded[donor],np.nan,x[rows])
    ordinary=model(x[train],y[train])
    robust=model(np.vstack([x[train],augmented(train),augmented(train)]),np.tile(y[train],3))
    prev=ordinary.decision_function(x[query])
    native=robust.decision_function(x[query])
    scores=np.column_stack([robust.decision_function(np.where(mask,np.nan,x[query])) for mask in expanded])
    # No passenger gets credit for robustness to concealing records already missing.
    present=~masks[query]
    eligible=(present[:,:6].astype(int)@patterns[:,:6].T>0)&(present[:,6:].astype(int)@patterns[:,6:].T>0)
    weights=eligible*freq
    assert (weights.sum(1)>0).all()
    weights=weights/weights.sum(1)[:,None]
    mean=(weights*scores).sum(1)
    sd=np.sqrt((weights*(scores-mean[:,None])**2).sum(1))
    pos=(weights*(scores>=0)).sum(1)
    return np.column_stack([prev,native,mean,sd,pos]),len(bank),len(freq)


def official(frame,ids,y,f,seven,v):
    n=len(y)
    six=tied_six(v,seven,ids,y,f)
    b=six['random'][:,0]
    strength=abs(logit(np.median(seven[:,1:4],axis=1).clip(.003,.997)))
    margin=np.where(b,1.,-1.)*strength
    zero=~frame[FEES].gt(0).any(axis=1).to_numpy()
    probs,hard,digest=source(BASE,frame.iloc[n:])
    parents={}
    for tag in six:
        common=(six[tag]==b[:,None]).all(1)
        with np.load(DENSITY/'aligned.npz') as z:
            np.testing.assert_array_equal(z['ids'],ids)
            np.testing.assert_array_equal(z['y'],y)
            ordered=z['ordered']
            base=six[tag][:,-1]^density_edit(z[tag+'_scores'],margin,b,zero,common)
        np.testing.assert_array_equal(base[n:],hard)
        same=common&(base==b)
        parents[tag]=(base,same,same&((seven>=.5)==base[:,None]).all(1))
    return parents,strength,ordered,probs,digest


def review_features(z,base,strength,missing):
    sign=np.where(base,-1.,1.)
    a,b,c,spread,positive=z.T
    oppose_prob=np.where(base,1-positive,positive)
    absent=missing.any(1)
    core=np.column_stack([strength,base,a*sign,b*sign,absent,missing[:,:6].sum(1),missing[:,6:].sum(1)])
    extra=np.column_stack([(c-b)*sign,spread,oppose_prob,(c-b)*sign*absent,spread*absent])
    return core,np.c_[core,extra]


def calibrate(z,base,strength,missing,y,part,known,g):
    n=len(y)
    xs=review_features(z,base,strength,missing)
    flags=np.zeros((len(z),2),bool)
    test=np.arange(n,len(z))
    votes=[]
    for k in range(8):
        group_ids=np.unique(g[part==k])
        group_ids=np.random.default_rng(29177+k).permutation(group_ids)
        for j,subset in enumerate([*np.array_split(group_ids,4),None]):
            t=np.flatnonzero(known&(part==k)&(~np.isin(g,subset) if subset is not None else True))
            q=np.flatnonzero((part==k)&np.isin(g,subset)) if subset is not None else test
            if subset is not None:assert not np.intersect1d(g[t],g[q]).size
            scores=[]
            for x in xs:
                scale=StandardScaler().fit(x[t])
                clf=LogisticRegression(C=.10,max_iter=400).fit(scale.transform(x[t]),(base[:n]!=y)[t])
                scores.append(clf.decision_function(scale.transform(x[q])))
            score=np.column_stack(scores)
            if subset is None:votes.append(score)
            else:flags[q]=score>0
    flags[n:]=np.mean(votes,axis=0)>0
    return flags


def run():
    frame,y,g,f,ids,_,_,seven,v=inputs();n=len(y)
    parents,strength,ordered,soft,digest=official(frame,ids,y,f,seven,v)
    x,missing,owner=design(frame)
    known,fresh=cohort(frame.iloc[:n],y,f)[2:]
    groups=frame.PassengerId.str[:4].to_numpy()
    summary={};saved={};tflags={}
    for tag,part in [('random',f),('ordered',ordered)]:
        base,same,shared=parents[tag]
        z=np.empty((len(ids),5));supports=[]
        for k in range(9):
            if k==8 and tag=='ordered':
                z[n:]=saved['random_scores'][n:];continue
            t=np.flatnonzero(part!=k)
            q=np.flatnonzero(part==k) if k<8 else np.arange(n,len(ids))
            assert not np.intersect1d(groups[t],groups[q]).size
            z[q],donors,patterns=simulate(x,missing,t,q,y,owner)
            supports.append([donors,patterns])
        a,b,c,sd,pos=z.T
        opposite=(c>=0)!=base
        stability=np.where(base,1-pos,pos)
        sign=np.where(base,1.,-1.)
        delta=sign*strength+c-b
        delta_cross=((delta>=0)!=base)&opposite
        calibrated=calibrate(z,base,strength,missing,y,part,known,g)
        flags={'ordinary':(a>=0)!=base,'unmasked_augmented':(b>=0)!=base,'masked_mean':opposite,
               'stable_increment':delta_cross&(stability>=.80),
               'incomplete_stable_increment':delta_cross&(stability>=.80)&missing.any(1),
               'observed_review':calibrated[:,0],'masked_review':calibrated[:,1],
               'newly_reviewed':~calibrated[:,0]&calibrated[:,1]&opposite}
        scope={'all':known,'natural_missing':known&missing[:n].any(1),'new':known&fresh,
               'best_and_six':known&same[:n],'also_seven':known&shared[:n]}
        wrong=base[:n]!=y
        stats={}
        for name,flag in flags.items():
            stats[name]=dict(scores={k:count(flag[:n],mask,wrong) for k,mask in scope.items()},
                accuracy=float(np.mean((base[:n]^flag[:n])[known]==y[known])),test=int(flag[n:].sum()),
                test_shared=int((flag[n:]&shared[n:]).sum()))
            tflags.setdefault(name,[]).append(flag[n:])
            saved[tag+'_'+name]=flag
        summary[tag]=dict(rows=stats,training_mask_counts=supports,baseline=float((base[:n]==y)[known].mean()),
                          scopes={k:dict(rows=int(m.sum()),errors=int((m&wrong).sum())) for k,m in scope.items()})
        saved[tag+'_scores']=z
        print(tag,[(k,stats[k]['scores']['all'],stats[k]['scores']['also_seven']) for k in flags],flush=True)
    primary='incomplete_stable_increment'
    # The intended intervention concerns incomplete observations. Keep only if it
    # earns a gain over the current public best on both booking validation schemes.
    rows=[summary[tag]['rows'][primary] for tag in parents]
    eligible=all(all(row['scores'][s]['fixed']>row['scores'][s]['harmed'] for s in ['all','best_and_six']) for row in rows)
    np.testing.assert_array_equal(*tflags[primary])
    summary['decision']=dict(primary=primary,eligible=eligible)
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'aligned.npz',ids=ids,fold=f,ordered=ordered,y=y,**saved)
    if eligible and tflags[primary][0].any():
        d=ART/NAME;d.mkdir(exist_ok=True)
        path=d/'inputs.npz'
        base=parents['random'][0][n:]
        np.savez_compressed(path,ids=ids[n:],parent=soft,scores=saved['random_scores'][n:],strength=strength[n:],
                            missing=missing[n:].any(1))
        with np.load(path) as packet:
            _,original,mean,_,positive=packet['scores'].T
            hard=packet['parent']>=.5
            flag=(packet['missing']&((mean>=0)!=hard)&(np.where(hard,1-positive,positive)>=.8)&
                  ((np.where(hard,1.,-1.)*packet['strength']+mean-original>=0)!=hard))
            np.testing.assert_array_equal(flag,tflags[primary][0])
            probability=np.where(flag,np.where(soft==.5,np.nextafter(.5,0),1-soft),soft)
            np.testing.assert_array_equal(probability>=.5,base^flag)
            csv=d/'submission.csv'
            pd.DataFrame(dict(PassengerId=packet['ids'],Transported=probability>=.5)).to_csv(csv,index=False)
            pd.DataFrame(dict(PassengerId=packet['ids'],probability=probability,reload_probability=probability)).to_csv(d/'test_probabilities.csv',index=False)
        entry=validate_submission(csv,ROOT/'data/raw/test.csv')
        entry.update(parents={BASE:digest},model_sha256=sha256(path),reload_difference=0,training_rows=n,
                     version=NAME.removeprefix('proposal_'),changed=int(flag.sum()))
        prior=[json.loads(p.read_text()).get('file_sha256') for p in (ROOT/'reports').glob('*/online_attempts/*.json')]
        summary['decision']['already_scored']=entry['sha256'] in prior
        if entry['sha256'] not in prior:
            for dest in [d,ROOT/'reports'/NAME]:
                dest.mkdir(exist_ok=True)
                (dest/'manifest.json').write_text(json.dumps(entry,indent=2)+'\n')
                (dest/'selection.json').write_text(json.dumps(dict(rule=primary,reference=BASE),indent=2)+'\n')
    REPORT.write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):run()
