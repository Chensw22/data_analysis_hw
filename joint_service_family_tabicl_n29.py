"""Condition a TabICL joint outcome prediction on the observed direction of spending."""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from conditional_spending_tabicl_n28 import FEES, raw13
from full_roster_booking_validation_n23 import ROOT, SEED, data

OUT = ROOT / 'artifacts/nov29_joint_service_family_tabicl'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/joint_service_family_tabicl.json'


def design(frame):
    original = raw13(frame)
    x = original.drop(columns=FEES)
    fees = frame[FEES].to_numpy(float)
    ranked = np.sort(np.nan_to_num(fees, nan=-1), axis=1)
    for j in range(5):
        x[f'RankedCharge{j+1}'] = ranked[:,j]
    # Compare FoodCourt and ShoppingMall with RoomService, Spa and VRDeck.
    retail = np.nansum(fees[:,[1,2]], axis=1)
    personal = np.nansum(fees[:,[0,3,4]], axis=1)
    x['LargerSubtotal'] = np.maximum(retail, personal)
    x['SmallerSubtotal'] = np.minimum(retail, personal)
    family = np.where(retail > personal, 0, np.where(personal > retail, 1, 2))
    return x, family


def generate():
    import torch
    from tabicl_routed_context_n23 import DIGEST, WEIGHT, TabICLClassifier
    assert hashlib.sha256(WEIGHT.read_bytes()).hexdigest() == DIGEST
    torch.set_num_threads(2)
    frame,y,g,random = data()
    ordered = np.empty(len(y),int)
    for k, part in enumerate(np.array_split(np.unique(g),8)):
        ordered[np.isin(g,part)] = k
    x, family = design(frame)
    known = x.copy()
    known['LeadingServiceFamily'] = family.astype(str)
    target = 3*y.astype(int) + family
    ids = frame.PassengerId.to_numpy(str)
    OUT.mkdir(exist_ok=True)
    for mode, fold in [('random',random),('ordered',ordered)]:
        for k in range(8):
            t,q = np.flatnonzero(fold != k),np.flatnonzero(fold == k)
            assert not np.isin(g[t],g[q]).any()
            path = OUT/f'{mode}_{k}.npz'
            if path.exists():
                with np.load(path) as saved:
                    for a,b in [('q',q),('t',t),('ids',ids[q]),('target',target[t]),('digest',DIGEST)]:
                        np.testing.assert_array_equal(saved[a],b)
                continue
            def model():
                return TabICLClassifier(n_estimators=2, model_path=WEIGHT, allow_auto_download=False, device='cpu',
                                        batch_size=1,n_jobs=2,random_state=SEED+k,kv_cache=False,use_amp=False,use_fa3=False)
            estimator = model().fit(x.iloc[t],target[t])
            np.testing.assert_array_equal(estimator.classes_,np.arange(6))
            probs = estimator.predict_proba(x.iloc[q]).reshape(len(q),2,3)
            numerator = probs[np.arange(len(q)),1,family[q]]
            denom = probs[np.arange(len(q)),0,family[q]] + numerator
            observed = numerator / denom.clip(1.e-12)
            direct = model().fit(known.iloc[t],y[t]).predict_proba(known.iloc[q])[:,1]
            assert np.isfinite(observed).all() and np.isfinite(direct).all()
            np.savez_compressed(path,q=q,t=t,ids=ids[q],target=target[t],digest=DIGEST,
                                p=np.c_[direct,probs[:,1,:].sum(1),observed])
            print(mode,k,'finished',flush=True)


def assess():
    from age_hazard_evidence_n29 import count, data as current
    from scipy.special import logit
    from conditional_challenger_confidence_n29 import load_scores
    frame,y,g,ids,folds,confidence,base,masks,_ = current()
    n = len(y)
    _,family = design(frame.drop(columns=['Name','Transported'],errors='ignore'))
    report = {}
    for mode,fold in folds.items():
        raw = np.empty((n,3))
        for k in range(8):
            q,t = np.flatnonzero(fold==k),np.flatnonzero(fold!=k)
            with np.load(OUT/f'{mode}_{k}.npz') as packet:
                for a,b in [('ids',ids[q]),('q',q),('t',t),('target',3*y[t].astype(int)+family[t])]:
                    np.testing.assert_array_equal(packet[a],b)
                raw[q] = packet['p']
        direct,marginal,joint = logit(raw.clip(.001,.999)).T
        parent = base[mode][:n]
        wrong = parent!=y
        margin = np.where(parent,1.,-1.)*confidence[:n]
        dissent = (joint>=0)!=parent
        improved = dissent & ((margin+joint-direct>=0)!=parent)
        rules = dict(direct_joint=dissent,increment=improved,conditional=improved & ((margin+joint-marginal>=0)!=parent))
        result = {'individual_accuracy':((raw>=.5)==y[:,None]).mean(0).tolist()}
        for name,flip in rules.items():
            result[name] = {s:count(flip,pop,wrong) for s,pop in masks[mode].items()}
            for code, category in enumerate(['retail_leads','personal_leads','tie']):
                pop = masks[mode]['all'] & (family[:n] == code)
                result[name][category] = count(flip,pop,wrong)
        def read(key, suffix=''):
            return load_scores(key,mode,ids,y,suffix)[:n]
        past_three = read('corroborate_tilt_pair_rank','_votes').any(1)
        profiles = read('latent_travel_profile_trees')
        profile = profiles[:,1,:] - profiles[:,0,:]
        bills = read('successive_charge_subsets')
        bill_margin = bills[:,0] + bills[:,2::2].sum(1)
        profile_dissent = (profile[:,2]>=0) != parent
        bill_dissent = (bill_margin>=0) != parent
        old_agree = masks[mode]['hard'] & ~past_three & ~profile_dissent & ~bill_dissent
        result['neural_reach_after_five'] = dict(
            remaining_errors=int((old_agree & wrong).sum()),remaining_correct=int((old_agree & ~wrong).sum()),
            any_neural_dissent=count(dissent,old_agree,wrong),increment=count(improved,old_agree,wrong))
        oriented = np.where(parent,-1.,1.)
        neural_delta = oriented * (joint-direct)
        profile_delta = oriented * (profile[:,2]-profile[:,0])
        bills_delta = oriented * (bills[:,2::2]-bills[:,1::2]).sum(1)
        confirms = (profile_dissent & (profile_delta>0)) | (bill_dissent & (bills_delta>0))
        combined = dissent & (neural_delta>0) & confirms
        crossed = np.median(np.c_[neural_delta,profile_delta,bills_delta],axis=1) > confidence[:n]
        for key, edit in [('network_and_manifest',combined),('median_change',combined & crossed)]:
            result[key] = {s:count(edit,pop,wrong) for s,pop in masks[mode].items()}
        report[mode] = result
        print(mode,result['individual_accuracy'],result['conditional'],flush=True)
    REPORT.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['generate','assess'])
    if parser.parse_args().stage == 'generate':
        generate()
    else:
        assess()
