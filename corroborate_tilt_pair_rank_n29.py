"""Measure shared reversals by tilted trajectories, pair counts and one-service fee ranks."""
import itertools
import json

import numpy as np
import pandas as pd

from age_hazard_evidence_n29 import ART, ROOT, count, data
from kaggle_workflow import sha256, validate_submission
from verify_zero_receipt_density_n29 import NAME as BASE, source

OUT=ART/'nov29_corroborate_tilt_pair_rank'
REPORT=ROOT/'reports/nov23_matched_learning_curve/corroborate_tilt_pair_rank.json'
NAME='proposal_n29_corroborate_tilt_pair_rank'
MODELS=('tilt','pair','rank')
SOURCES=('nov29_tilted_learning_paths','nov29_paired_total_supervision','nov29_local_fee_rank_contrasts')


def opinions(ref,confidence,tilt,pair,rank):
    simple,_,full=tilt.T
    direct,_,near=pair.T
    prior=rank[:,:,0].mean(1)
    conditional=rank[:,:,1].mean(1)
    margin=np.where(ref,1.,-1.)*confidence
    votes=np.column_stack([full>0,(near>=0)!=ref,(conditional>=0)!=ref])
    additional=np.column_stack([simple<=0,(margin+near-direct>=0)!=ref,
                                (margin+conditional-prior>=0)!=ref])&votes
    return votes,additional


def nominee(votes,additional):
    return (votes.sum(1)>=2)&additional.any(1)


def mark(mask,scopes,reference,truth,group,fold):
    wrong=reference!=truth
    net=mask*np.where(wrong,1,-1)
    result={}
    for key,m in scopes.items():
        result[key]=dict(**count(mask,m,wrong),affected_orders=len(np.unique(group[mask&m])),
                         baseline_errors=int((wrong&m).sum()),passengers=int(m.sum()),
                         net_by_fold=[int(net[(fold==i)&m].sum()) for i in range(8)])
    return result


def write_json(file,value):
    file.write_text(json.dumps(value,indent=2)+'\n')


def run():
    frame,y,g,ids,folds,confidence,parents,masks,_=data()
    n=len(y)
    arrays={}
    for folder in SOURCES:
        path=ART/folder/'aligned.npz'
        with np.load(path) as z:
            np.testing.assert_array_equal(z['ids'],ids)
            np.testing.assert_array_equal(z['y'],y)
            if 'fold' in z:np.testing.assert_array_equal(z['fold'],folds['random'])
            if 'ordered_fold' in z:np.testing.assert_array_equal(z['ordered_fold'],folds['ordered'])
            arrays[folder]={s:z[s] for s in folds}
    assert len(np.unique(ids))==len(ids)
    soft,official,digest=source(BASE,frame.iloc[n:])
    sources={s:sha256(ART/s/'aligned.npz') for s in SOURCES}
    report={'source_sha256':sources,'reference':BASE,'primary_rule':'two votes plus at least one incremental vote'}
    saved={};flags_by_scheme={}
    for tag,fold in folds.items():
        ref=parents[tag]
        np.testing.assert_array_equal(ref[n:],official)
        for j in range(8):assert not np.intersect1d(g[fold==j],g[fold!=j]).size
        v,d=opinions(ref,confidence,*(arrays[s][tag] for s in SOURCES))
        for j,folder in enumerate(['tilted_learning_paths','paired_total_supervision','local_fee_rank_contrasts']):
            local=json.loads((ROOT/f'reports/nov23_matched_learning_curve/{folder}.json').read_text())[tag]
            if j==1:local=local['rules']
            name=['full','native','rank_odds'][j]
            assert count(v[:n,j],masks[tag]['all'],ref[:n]!=y)==local[name]['all']
            assert int(v[n:,j].sum())==local[name]['test']
        sets={}
        for arm,opin in [('vote',v),('increment',d)]:
            for size in range(1,4):
                for subset in itertools.combinations(range(3),size):
                    key=arm+'_'+'_'.join(MODELS[i] for i in subset)
                    sets[key]=opin[:,subset].all(1)
        sets['two_any']=v.sum(1)>=2
        sets['at_least_one']=v.any(1)
        sets['primary']=nominee(v,d)
        r={}
        for key,act in sets.items():
            r[key]=dict(scores=mark(act[:n],masks[tag],ref[:n],y,g,fold),test=int(act[n:].sum()),
                        test_orders=len(np.unique(ids[n:][act[n:]].astype('U4'))))
        report[tag]=r
        saved[tag+'_votes']=v;saved[tag+'_increment']=d;saved[tag+'_primary']=sets['primary']
        flags_by_scheme[tag]=sets
    domains={s:masks['random'][s]&masks['ordered'][s] for s in masks['random']}
    comparable=parents['random'][:n]==parents['ordered'][:n]
    domains={s:m&comparable for s,m in domains.items()}
    repeated={}
    for key,a in flags_by_scheme['random'].items():
        b=flags_by_scheme['ordered'][key]
        shared=a&b
        repeated[key]=dict(scores=mark(shared[:n],domains,parents['random'][:n],y,g,folds['random']),
                           test=int(shared[n:].sum()),test_union=int((a[n:]|b[n:]).sum()))
    report['replicated']=repeated
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,random_fold=folds['random'],ordered_fold=folds['ordered'],**saved)
    # Scores from two overlapping validation schemes are reported separately;
    # their intersection is descriptive and cannot promote a failing primary.
    eligible=all(all(report[tag]['primary']['scores'][s]['fixed']>report[tag]['primary']['scores'][s]['harmed']
                     for s in ['all','shared']) for tag in folds)
    report['eligible']=eligible
    print([(tag,report[tag]['primary']['scores']['all'],report[tag]['primary']['scores']['hard'],report[tag]['primary']['test']) for tag in folds])
    if eligible and repeated['primary']['test']>0:
        d=ART/NAME;d.mkdir(exist_ok=True)
        model=d/'inputs.npz'
        packet=dict(ids=ids[n:],soft=soft,confidence=confidence[n:])
        for tag in folds:
            for opt,src in zip(MODELS,SOURCES):packet[tag+'_'+opt]=arrays[src][tag][n:]
        np.savez_compressed(model,**packet)
        with np.load(model) as z:
            ref=z['soft']>=.5
            actions=[nominee(*opinions(ref,z['confidence'],*(z[tag+'_'+s] for s in MODELS))) for tag in folds]
            use=actions[0]&actions[1]
            np.testing.assert_array_equal(use,saved['random_primary'][n:]&saved['ordered_primary'][n:])
            p=np.where(use,np.where(z['soft']==.5,np.nextafter(.5,0),1-z['soft']),z['soft'])
            np.testing.assert_array_equal(p>=.5,ref^use)
            csv=d/'submission.csv';pd.DataFrame(dict(PassengerId=z['ids'],Transported=p>=.5)).to_csv(csv,index=False)
            pd.DataFrame(dict(PassengerId=z['ids'],probability=p,reload_probability=p)).to_csv(d/'test_probabilities.csv',index=False)
        entry=validate_submission(csv,ROOT/'data/raw/test.csv')
        entry.update(version=NAME.removeprefix('proposal_'),parents={BASE:digest},changed=int(use.sum()),training_rows=n,model_sha256=sha256(model),reload_difference=0)
        report['duplicate']=any(json.loads(p.read_text()).get('file_sha256')==entry['sha256'] for p in (ROOT/'reports').glob('*/online_attempts/*.json'))
        if not report['duplicate']:
            for target in [d,ROOT/'reports'/NAME]:
                target.mkdir(exist_ok=True)
                write_json(target/'manifest.json',entry)
                write_json(target/'selection.json',dict(rule=report['primary_rule'],reference=BASE,protocols='intersection on test'))
    write_json(REPORT,report)


if __name__=='__main__':
    run()
