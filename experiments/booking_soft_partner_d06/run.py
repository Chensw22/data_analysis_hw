"""Fit and evaluate expected partner attributes from full exact matching distributions."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier,Pool
from threadpoolctl import threadpool_limits
from experiments.booking_party_matching_d06 import run as old
from experiments.booking_party_matching_d06 import export_secondary as scored
from experiments.booking_party_matching_d06.pairs import manifest
from experiments.booking_soft_partner_d06.marginals import render
from experiments.causilo_regional_background_d04.run import freeze
from kaggle_workflow import sha256,validate_submission

OUT=ROOT/'artifacts/booking_soft_partner_d06'
REPORT=ROOT/'reports'/OUT.name
CODE=Path(__file__).resolve()
KEYS=('distance','real','sham')
VERSION='rank_first_soft_booking_partner_features'
COLS=[*scored.NAMES,*['sd_'+c for c in scored.NAMES],'matching_entropy','largest_partner_probability']


def initialize():
    full,l,r,g,ids=manifest(ROOT)
    file=old.OUT/'pairs.npz'
    assert sha256(file)==json.loads((scored.REPORT/'protocol.json').read_text())['frozen_links_sha256']
    with np.load(file) as z:
        feat,edges,margs,audit=render(full,l,r,g,z)
    path=OUT/'marginals.npz'
    arrays=dict(edges=edges,p=margs,modes=KEYS,old_link_sha256=sha256(file))
    if not path.exists():
        np.savez_compressed(path,**arrays)
    with np.load(path) as z:
        for k,a in arrays.items():np.testing.assert_array_equal(z[k],a)
    audit['packet_sha256']=sha256(path)
    old.write(REPORT/'marginals.json',audit)
    data={k:pd.DataFrame(f,columns=COLS) for k,f in feat.items()}
    return data,g,ids


def get_predictions(tag,x,extra,y,groups,ids,recipe):
    t,q=old.get_rows(tag)
    t=t[np.argsort(ids[t],kind='stable')]
    assert not np.intersect1d(groups[t],groups[q]).size
    pp=OUT/f'{tag}.npz'
    if not pp.exists():
        predictions={}
        for k in KEYS:
            table=pd.concat((x,extra[k]),axis=1)
            cats=[c for c in table if c in old.CATEGORIES]
            train=Pool(table.iloc[t],y[t],cat_features=cats,group_id=groups[t],thread_count=1)
            model=CatBoostClassifier(**(old.SETTINGS|dict(thread_count=1)))
            model.fit(train)
            predictions[k]=model.predict_proba(table.iloc[q],thread_count=1)[:,1]
        tmp=pp.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,**predictions,t=t,q=q,ids=ids[q],train_ids=ids[t],labels=y[t],recipe=recipe)
        tmp.replace(pp)
    with np.load(pp) as z:
        for k,a in [('t',t),('q',q),('ids',ids[q]),('train_ids',ids[t]),('labels',y[t]),('recipe',recipe)]:
            np.testing.assert_array_equal(z[k],a)
        pred={'soft_'+k:z[k] for k in KEYS}
    if tag!='full':
        with np.load(old.OUT/f'{tag}.npz') as z,np.load(old.RAW/f'{tag}.npz') as raw:
            for pack in (raw,z):
                np.testing.assert_array_equal(pack['ids'],ids[q])
                np.testing.assert_array_equal(pack['labels'],y[t])
            pred['raw']=raw['p'][raw['arms'].tolist().index('raw')]
            pred.update({'hard_'+k:z[k] for k in KEYS})
    return q,pred,sha256(pp)


def measures(y,v,reference):
    current=old.replay(reference,v['raw'],v['hard_real'],.25,1e-7)
    comparisons={}
    for a,b in (('hard_real','soft_real'),('hard_distance','soft_distance'),('hard_sham','soft_sham'),
                ('soft_distance','soft_real'),('soft_sham','soft_real'),('hard_real','soft_distance'),
                ('hard_real','soft_sham'),('raw','hard_real'),('raw','soft_real'),('raw','soft_sham'),('raw','soft_distance')):
        change=old.replay(current,v[a],v[b],.25,1e-7)
        earlier=old.replay(reference,v[a],v[b],.25,1e-7)
        comparisons[f'{b}_vs_{a}']=dict(native=old.comparison(y,v[a],v[b]),current=old.comparison(y,current,change),
                                        previous=old.comparison(y,reference,earlier))
    summed=old.replay(reference,v['raw'],v['soft_real'],.25,1e-7)
    updated=old.replay(current,v['hard_real'],v['soft_real'],.25,1e-7)
    np.testing.assert_allclose(summed,updated,rtol=0,atol=1e-13)
    np.testing.assert_array_equal(summed>=.5,updated>=.5)
    return dict(comparisons=comparisons,quarter_strength_identity_max_error=float(np.max(abs(summed-updated))),
                base_correct=int(np.sum((current>=.5)==y)))


def main():
    extra,gr,ordered=initialize()
    x,y,groups,ids=old.load_manifest()
    np.testing.assert_array_equal(ids,ordered)
    np.testing.assert_array_equal(gr,groups)
    rootids,truth,members,known,late=old.load_members()
    np.testing.assert_array_equal(ids,rootids)
    np.testing.assert_array_equal(y,truth)
    center=members.mean(0)
    for c in old.CATEGORIES:x[c]=x[c].fillna('?').astype(str)
    recipe=[sha256(p) for p in (REPORT/'protocol.json',CODE,CODE.with_name('marginals.py'),OUT/'marginals.npz',old.OUT/'pairs.npz')]
    receipt,=list((scored.REPORT/'online_attempts').glob('*.json'))
    assert json.loads(receipt.read_text())['submission_ref']=='59446939'
    orig=json.loads((scored.REPORT/'selection.json').read_text())
    run=dict(protocol=recipe[0],marginals=recipe[-2],reference='59446939',receipt=sha256(receipt))
    for prefix,mask in (('fold',known),('alt',np.ones_like(known))):
        all_p={}
        ref=np.full(len(y),np.nan)
        reports={}
        for k in (4,0,1,2,3):
            tag=f'{prefix}{k}'
            q,p,h=get_predictions(tag,x,extra,y,groups,ids,recipe)
            assert np.isnan(ref[q]).all()
            ref[q]=old.references(tag,ids,y,center)['four_model'] if prefix=='alt' else center[q]
            for name,values in p.items():
                if name not in all_p:all_p[name]=np.full(len(y),np.nan)
                all_p[name][q]=values
            reports[tag]=dict(packet_sha256=h,**measures(y[q],p,ref[q]))
            print(tag,[reports[tag]['comparisons'][f'soft_{k}_vs_hard_{k}']['current']['net'] for k in ('real','sham','distance')],flush=True)
        np.testing.assert_array_equal(np.isfinite(ref),mask)
        run[prefix]=dict(folds=reports)
        for name,m in (('overall',mask),('later',late)):
            score=measures(y[m],{a:p[m] for a,p in all_p.items()},ref[m])
            assert score['base_correct']==orig['partitions'][prefix][name]['real_vs_raw']['transfer']['correct_after']
            run[prefix][name]=score
        old.write(REPORT/f'{prefix}.json',run[prefix])
    def improves(name):
        a=run[name]['overall']['comparisons']
        return a['soft_real_vs_hard_real']['current']['net']>max(0,a['soft_sham_vs_hard_sham']['current']['net'])
    run['eligible']=improves('fold') and improves('alt') and run['fold']['later']['comparisons']['soft_real_vs_hard_real']['current']['net']>=0
    if run['eligible']:
        q,p,h=get_predictions('full',x,extra,y,groups,ids,recipe)
        path=scored.ART/'prediction_packet.npz'
        assert sha256(path)==json.loads((scored.REPORT/'manifest.json').read_text())['model_sha256']
        with np.load(path) as z:
            np.testing.assert_array_equal(z['ids'],ids[q]);np.testing.assert_array_equal(z['parent'],center[q])
            hard=z['new']
            current=old.replay(z['parent'],z['old'],hard,.25,1e-7)
        np.testing.assert_array_equal(current>=.5,pd.read_csv(scored.ART/'submission.csv').Transported)
        probability=old.replay(current,hard,p['soft_real'],.25,1e-7)
        ledger=scored.history(ids[q],probability>=.5)
        run['full']=dict(packet=h,hard_parent=sha256(path),nearest=ledger,
                         changed=int(((current>=.5)!=(probability>=.5)).sum()))
        if ledger['minimum_hamming_distance']>0:
            freeze(ids[q],current,hard,p['soft_real'],probability,run,version=VERSION,weight=.25,clip=1e-7)
            folder=ROOT/'artifacts'/('proposal_'+VERSION)
            validate_submission(folder/'submission.csv',ROOT/'data/official/test.csv')
    old.write(REPORT/'results.json',run)
    print('eligible',run['eligible'],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):main()
