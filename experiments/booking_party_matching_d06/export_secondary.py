"""Freeze the separately authorized original quarter-strength real-versus-raw forecast."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from catboost import Pool,CatBoostClassifier
from scipy.special import expit,logit
from threadpoolctl import threadpool_limits

from experiments.booking_party_matching_d06 import run as original
from experiments.booking_party_matching_d06.pairs import manifest
from experiments.causilo_regional_background_d04.run import freeze
from experiments.frozen_export_inventory_d06.audit import decisions
from kaggle_workflow import sha256,validate_submission

VERSION='rank_first_cross_booking_partner_features'
PROPOSAL='proposal_'+VERSION
ART=ROOT/'artifacts'/PROPOSAL
REPORT=ROOT/'reports'/PROPOSAL
PROTOCOL=REPORT/'protocol.json'
KEY='real_vs_raw'
NAMES=['other_size','other_age','other_child','other_sleep','other_payer','other_room','other_food','other_shop','other_spa','other_vr']


def features():
    full,_,_,groups,order=manifest(ROOT)
    linkfile=original.OUT/'pairs.npz'
    assert sha256(linkfile)==json.loads(PROTOCOL.read_text())['frozen_links_sha256']
    with np.load(linkfile) as z:
        partners=dict(zip(z['booking'],z['real'],strict=True))
    missing=np.full(len(NAMES),np.nan)
    for b,h in partners.items():
        if h>=0:
            assert partners[h]==b and b!=h
    extra=pd.DataFrame([full[partners[g]].summary if partners[g]>=0 else missing for g in groups],columns=NAMES)
    x,y,g,ids=original.load_manifest()
    np.testing.assert_array_equal(ids,order)
    np.testing.assert_array_equal(g,groups)
    for c in original.CATEGORIES:x[c]=x[c].fillna('?').astype(str)
    return x,extra,y,g,ids


def estimate(tag,x,extra,y,g,ids):
    t,q=original.get_rows(tag)
    t=t[np.argsort(ids[t],kind='stable')]
    assert not np.intersect1d(g[t],g[q]).size
    if tag=='full':
        np.testing.assert_array_equal(np.sort(t),np.arange(len(y)))
        np.testing.assert_array_equal(q,np.arange(len(y),len(ids)))
    cols=x.columns.tolist()
    cats=[c for c in cols if c in original.CATEGORIES]
    def ordinary(table):
        return table.to_numpy(dtype=object).tolist()
    base=Pool(ordinary(x.iloc[t]),label=y[t],feature_names=cols,cat_features=cats,thread_count=1)
    base.set_group_id(g[t].tolist())
    base_q=Pool(ordinary(x.iloc[q]),feature_names=cols,cat_features=cats,thread_count=1)
    boosted=pd.concat((x,extra),axis=1)
    real=Pool(boosted.iloc[t],y[t],cat_features=cats,group_id=g[t],thread_count=1)
    out=[]
    for train,query in ((base,base_q),(real,boosted.iloc[q])):
        clf=CatBoostClassifier(**(original.SETTINGS|dict(thread_count=1)))
        clf.fit(train)
        out.append(clf.predict_proba(query,thread_count=1)[:,1])
    return q,*out


def replay_held(ids,y,base,known,late):
    reference=json.loads((original.REPORT/'results.json').read_text())
    assert reference['eligible'] is False
    out={}
    for prefix,mask in [('fold',known),('alt',np.ones_like(known))]:
        forecasts={k:np.full(len(y),np.nan) for k in ('raw','real','sham','distance','ref')}
        pieces={}
        for k in range(5):
            tag=f'{prefix}{k}'
            t,q=original.get_rows(tag)
            assert not np.intersect1d(ids[t].astype('U4'),ids[q].astype('U4')).size
            paths=[original.OUT/f'{tag}.npz',original.RAW/f'{tag}.npz']
            digests=[sha256(p) for p in paths]
            expected=reference[prefix]['folds'][tag]
            assert digests==[expected['packet'],expected['raw_packet']]
            with np.load(paths[0]) as a,np.load(paths[1]) as b:
                for z in (a,b):
                    np.testing.assert_array_equal(z['ids'],ids[q])
                    np.testing.assert_array_equal(z['labels'],y[z['t']])
                    np.testing.assert_array_equal(np.sort(z['t']),np.sort(t))
                assert np.isnan(forecasts['raw'][q]).all()
                forecasts['raw'][q]=b['p'][b['arms'].tolist().index('raw')]
                for name in ('real','sham','distance'):forecasts[name][q]=a[name]
            forecasts['ref'][q]=original.references(tag,ids,y,base)['four_model'] if prefix=='alt' else base[q]
            pieces[tag]=digests
        np.testing.assert_array_equal(np.isfinite(forecasts['raw']),mask)
        records={}
        for scope,m in [('overall',mask),('later',late)]:
            forecasts_m={key:val[m] for key,val in forecasts.items()}
            measured=original.counts(y[m],forecasts_m,forecasts_m['ref'])
            assert measured==reference[prefix][scope]
            records[scope]={arm:measured[arm] for arm in (KEY,'sham_vs_raw','real_vs_distance','sham_vs_distance')}
        out[prefix]=dict(records,fold_packet_sha256=pieces)
    return out


def history(ids,pred):
    receipt_count=0
    table={}
    for f in sorted((ROOT/'reports').glob('**/online_attempts/*.json')):
        r=json.loads(f.read_text())
        if r.get('competition')!='spaceship-titanic' or not r.get('submission_ref'):continue
        assert r['state']=='submitted'
        csv=ROOT/'artifacts'/r['run']/'submission.csv'
        digest=sha256(csv)
        assert digest==r['file_sha256']
        row=table.setdefault(digest,dict(runs=[],references=[],different=None))
        row['runs'].append(r['run'])
        row['references'].append(str(r['submission_ref']))
        if row['different'] is None:
            row['different']=int(np.sum(decisions(csv,ids)!=pred))
        receipt_count+=1
    nearest=min(x['different'] for x in table.values())
    return dict(as_of_utc=datetime.now(timezone.utc).isoformat(),receipt_count=receipt_count,
                different_submitted_csv_hashes=len(table),minimum_hamming_distance=nearest,
                nearest=[dict(x,sha256=digest) for digest,x in table.items() if x['different']==nearest])


def verify():
    # Standalone reload computes the equation from stored native components, bypassing the freeze helper.
    ids,y,members,_,_=original.load_members()
    q=original.get_rows('full')[1]
    csv=ART/'submission.csv'
    with np.load(ART/'prediction_packet.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids[q])
        np.testing.assert_array_equal(z['parent'],members[:,q].mean(axis=0))
        assert z['weight'].item()==.25 and z['clip'].item()==1e-7
        odds=[logit(np.clip(z[k],1e-7,1-1e-7)) for k in ('parent','old','new')]
        p=expit(odds[0]+.25*(odds[2]-odds[1]))
        directions=dict(false_to_true=int(np.sum((z['parent']<.5)&(p>=.5))),true_to_false=int(np.sum((z['parent']>=.5)&(p<.5))))
    table=pd.read_csv(ART/'test_probabilities.csv',float_precision='round_trip')
    np.testing.assert_array_equal(table.PassengerId,ids[q])
    np.testing.assert_array_equal(table.probability,p)
    np.testing.assert_array_equal(table.reload_probability,p)
    np.testing.assert_array_equal(decisions(csv,ids[q]),p>=.5)
    check=validate_submission(csv,ROOT/'data/official/test.csv')
    m=json.loads((REPORT/'manifest.json').read_text())
    assert (m['sha256'],m['model_sha256'],m['changed'])==(check['sha256'],sha256(ART/'prediction_packet.npz'),sum(directions.values()))
    res=dict(**check,**directions,changed=m['changed'],packet_sha256=m['model_sha256'],
             probability_csv_sha256=sha256(ART/'test_probabilities.csv'),max_probability_error=0.,positive=int((p>=.5).sum()),
             compared_receipts=history(ids[q],p>=.5))
    return res


def main():
    x,extra,y,g,ids=features()
    refids,truth,members,known,late=original.load_members()
    np.testing.assert_array_equal(refids,ids)
    np.testing.assert_array_equal(truth,y)
    center=members.mean(axis=0)
    held=replay_held(ids,y,center,known,late)
    # A fresh fitting pass on the reserved late fold verifies each model matches its original production path.
    q0,old0,new0=estimate('fold4',x,extra,y,g,ids)
    with np.load(original.RAW/'fold4.npz') as b,np.load(original.OUT/'fold4.npz') as a:
        np.testing.assert_array_equal(q0,a['q'])
        np.testing.assert_array_equal(old0,b['p'][b['arms'].tolist().index('raw')])
        np.testing.assert_array_equal(new0,a['real'])
    q,old,new=estimate('full',x,extra,y,g,ids)
    score=original.replay(center[q],old,new,.25,1e-7)
    info=dict(decision=json.loads(PROTOCOL.read_text())['decision'],selected=KEY,
              protocol_sha256=sha256(PROTOCOL),original_results_sha256=sha256(original.REPORT/'results.json'),
              source_sha256={p.name:sha256(p) for p in (Path(__file__).resolve(),original.CODE,original.CODE.with_name('pairs.py'))},
              known_passengers_shared_across_partitions=int(known.sum()),partitions=held,late_fresh_refit_max_error=0.,
              official_parent='59425633',transfer_weight=.25,train_rows=len(y),test_rows=len(q),
              features_before=15,features_after=25,test_with_partner=int(extra.other_size.iloc[q].notna().sum()),
              directions=dict(false_to_true=int(((center[q]<.5)&(score>=.5)).sum()),true_to_false=int(((center[q]>=.5)&(score<.5)).sum())),
              formula='sigmoid(logit(parent) + 0.25 * (logit(real_partner_tree) - logit(raw_tree)))',
              nearest_known_submission=history(ids[q],score>=.5))
    freeze(ids[q],center[q],old,new,score,info,version=VERSION,weight=.25,clip=1e-7)
    print('frozen',info['directions'],info['nearest_known_submission']['minimum_hamming_distance'],flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    with threadpool_limits(1):
        if args.verify:
            audit=verify()
            original.write(REPORT/'reload.json',audit)
            print(json.dumps(audit,indent=2))
        else:
            main()
