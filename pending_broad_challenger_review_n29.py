"""Review archived 28/29 November fixed forecasts and whole-method policies on the tied winners."""
import hashlib
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.model_selection import GroupKFold
from paired_view_interactions_n28 import matrices
from simultaneous_service_absence_n29 import evidence as absence_evidence, tree

from age_hazard_evidence_n29 import ART,ROOT,FEES,count
from tied_cabin_age_releases_n29 import data
from audit_unsubmitted_branches_n27 import digest
from registry_charge_state_dependence_n29 import policies as registry
from cabin_basket_dependence_n29 import policies as cabin
from all_service_partition_dependence_n29 import policies as partition
from coupled_service_families_n29 import design,policies as coupled
from passenger_companion_charge_dependence_n29 import policies as companion
from marginalize_missing_registration_n29 import policies as missing
from integrate_recorded_age_evidence_n29 import policies as age
from pure_service_interaction_n29 import policies as pure
from calibrated_cabin_receipt_tables_n29 import policies as calibrated
from pooled_cabin_service_associations_n29 import policies as pooled
from archive_source_harm_veto_n28 import inputs as older_inputs
from corroborated_booking_allocation_n28 import final_decision

REPORT=ROOT/'reports/nov23_matched_learning_curve/pending_broad_challenger_review_n29.json'


def absence(z,b,conf,zero,solo):
    prior,ind,joint,individual=z.T
    margin=np.where(b,1.,-1.)*conf
    use=zero&((joint>=0)!=b)&((margin+joint-ind>=0)!=b)
    return dict(joint=use,registration_confirms=use&((prior>=0)!=b),solo_both=use&solo&((individual>=0)!=b),
                solo_increment=use&solo&((margin+individual-ind>=0)!=b))


def combined_edits(parent,confidence,solo,zero,party_scores,zero_scores):
    party=companion(party_scores,~solo,parent,confidence)['own_personal_peer_retail_increment']
    no_charge=absence(zero_scores,parent,confidence,zero,solo)['joint']
    return party,no_charge,party|no_charge


def run():
    f,y,g,ids,folds,conf,first,masks,solo,same=data();n=len(y)
    second={s:b^~same[s] for s,b in first.items()}
    known=masks['random']['all']
    receipts={};history={}
    for path in (ROOT/'reports').glob('*/online_attempts/*.json'):
        r=json.loads(path.read_text());sha=r.get('file_sha256')
        if sha:receipts.setdefault(sha,[]).append(path.parents[1].name)
        csv=ART/path.parents[1].name/'submission.csv'
        if csv.is_file() and r.get('evaluation',{}).get('Status')=='COMPLETE' and hashlib.sha256(csv.read_bytes()).hexdigest()==sha:
            v=pd.read_csv(csv);np.testing.assert_array_equal(v.PassengerId,ids[n:])
            history[path.parents[1].name]=(v.Transported.to_numpy(),r['evaluation']['Public Score'])
    exports={}
    for csv in sorted(ART.glob('proposal_n2[89]*/submission.csv')):
        v=pd.read_csv(csv);np.testing.assert_array_equal(v.PassengerId,ids[n:])
        exports[csv.parent.name]=dict(official_by_sha=receipts.get(digest(ids[n:],v.Transported),[]),
                 distances_to_champions=[int((v.Transported!=b[n:]).sum()) for b in (first['random'],second['random'])])
    def packet(name):
        with np.load(ART/('nov29_'+name)/'aligned.npz') as z:
            for k,exp in [('ids',ids),('y',y)]:np.testing.assert_array_equal(z[k],exp)
            return {k:z[k] for k in z if k in ['random','ordered','replication','missing','eligible1','stop1','random1','ordered1','scope1']}
    results={}
    def record(name,hard,tag):
        assert hard.dtype==bool and hard.shape==ids.shape
        sha=digest(ids[n:],hard[n:])
        nearest=sorted((int((v!=hard[n:]).sum()),label,sc) for label,(v,sc) in history.items())
        row=dict(sha256=sha,official=receipts.get(sha,[]),nearest=nearest[0])
        for label,b in [('cabin',first[tag]),('age',second[tag])]:
            diff=hard!=b;wrong=b[:n]!=y
            row[label]=dict(test=int(diff[n:].sum()),all=count(diff[:n],known,wrong),
                 hard=count(diff[:n],known&masks[tag]['hard']&same[tag][:n],wrong),
                 new=count(diff[:n],known&masks[tag]['new_orders'],wrong))
        results.setdefault(name,{})[tag]=row
    _,incidence=design(f);zero=incidence==0
    methods={
        'all_service_partition_dependence':partition,'coupled_service_families':coupled,'pure_service_interaction':pure,
        'registry_charge_state_dependence':registry,'pooled_cabin_service_associations':pooled,'calibrated_cabin_receipt_tables':calibrated,
        'cabin_basket_dependence':lambda z,b,c:cabin(z,b,c,incidence),
        'integrate_recorded_age_evidence':lambda z,b,c:age(z,b,f.Age.notna().to_numpy(),c),
        'passenger_companion_charge_dependence':lambda z,b,c:companion(z,~solo,b,c),
        'simultaneous_service_absence':lambda z,b,c:absence(z,b,c,zero,solo)}
    for method,pol in methods.items():
        a=packet(method)
        for tag in folds:
            b=first[tag]
            for label,parent in [('cabin',b),('age',second[tag])]:
                for name,flag in pol(a[tag],parent,conf).items():
                    record(label+'/'+method+'/'+name,parent^flag,tag)
    a=packet('marginalize_missing_registration')
    for tag,b in first.items():
        for label,parent in [('cabin',b),('age',second[tag])]:
            for name,flag in missing(a[tag],a['missing'],parent,conf).items():
                record(label+'/marginalize_missing_registration/'+name,parent^flag,tag)
    # Retain the original frozen November 28 file, including its then-current parent.
    frame0,y0,_,f0,ids0,_,_,seven,old=older_inputs()
    np.testing.assert_array_equal(ids0,ids);np.testing.assert_array_equal(y0,y)
    with np.load(ART/'nov28_complete_architecture_committee/scores.npz') as committee,np.load(ART/'nov27_conditional_party_allocation/aligned.npz') as booking:
        for z in [committee,booking]:np.testing.assert_array_equal(z['passenger'],ids);np.testing.assert_array_equal(z['y'],y)
        for tag in folds:
            b=old[tag][:,0]
            flag=final_decision(b,committee[('contiguous' if tag=='ordered' else tag)+'_scores'],seven,booking[tag+'_supported_increment'])
            name='proposal_n28_corroborated_booking_allocation'
            gold=pd.read_csv(ART/name/'submission.csv')
            np.testing.assert_array_equal((b^flag)[n:],gold.Transported)
            record('fixed/'+name,b^flag,tag)
    # The complete architectures and controls were generated before today's winners.
    # Their fixed decisions can be compared without fitting or rerouting any passenger.
    for j,name in enumerate(['all','without_classic','without_foundation','without_structured']):
        with np.load(ART/'nov28_complete_architecture_committee/scores.npz') as z:
            for tag in folds:record('fixed/nov28_complete_committee_'+name,z[('contiguous' if tag=='ordered' else tag)+'_scores'][:,j]>=0,tag)
    net=lambda r:r['fixed']-r['harmed']
    selected=[]
    for name,rec in results.items():
        if not all(tag in rec for tag in folds):continue
        if rec['random']['sha256']!=rec['ordered']['sha256'] or rec['random']['official']:continue
        worst=min(net(v[key]['all']) for v in rec.values() for key in ['cabin','age'])
        if worst>0 and rec['random']['cabin']['test']>0:selected.append([name,worst,rec['random']['cabin']['test']])
    a=packet('passenger_companion_charge_dependence')
    v=a['replication']
    for label,r in [('cabin',first['random']),('age',second['random'])]:
        for name,flag in companion(v,~solo,r,conf).items():
            key=label+'/passenger_companion_charge_dependence/'+name
            original=results[key]['random']
            record(key,r^flag,'random')
            results[key]['extra_29237']=results[key]['random']
            results[key]['random']=original
    reg,_,berth,_=matrices(f)
    groups=f.PassengerId.str[:4]
    x=np.c_[reg,berth,np.log1p(groups.map(groups.value_counts()))]
    bills=f[FEES].to_numpy()
    # Refit the full original model for evaluation across another disjoint
    # booking partition; no field, threshold, or passenger is changed to fit it.
    absent_archive=packet('simultaneous_service_absence')
    party_archive=packet('passenger_companion_charge_dependence')
    zero_reps={}
    for seed in [30481,29237]:
        z=absent_archive['random'].copy()
        for t,hold in GroupKFold(8,shuffle=True,random_state=seed).split(g,groups=g):
            q=hold[zero[hold]]
            assert not np.isin(g[t],g[q]).any()
            prior=tree().fit(x[t],y[t]).predict(x[q],raw_score=True)
            extra=absence_evidence(x,bills,y,solo,t,q)
            z[q]=np.c_[prior,prior[:,None]+extra]
        zero_reps[seed]=z
        for label,r in [('cabin',first['random']),('age',second['random'])]:
            for name,flag in absence(z,r,conf,zero,solo).items():
                key=label+'/simultaneous_service_absence/'+name
                original=results[key]['random']
                record(key,r^flag,'random')
                results[key]['extra_'+str(seed)]=results[key]['random']
                results[key]['random']=original
    # Predeclared after the two independent methods passed their respective
    # extra splits. The union uses one common third split for both models.
    un='age/combined_companion_or_joint_absence'
    overlap={}
    for scheme,mode,party_view,absent_view in [('random','random',party_archive['random'],absent_archive['random']),
            ('ordered','ordered',party_archive['ordered'],absent_archive['ordered']),
            ('extra_29237','random',party_archive['replication'],zero_reps[29237])]:
        b=second[mode]
        party,none,union=combined_edits(b,conf,solo,zero,party_view,absent_view)
        overlap[scheme]={'test_intersection':int((party[n:]&none[n:]).sum()),
                         'known_intersection':count((party&none)[:n],known,b[:n]!=y[:n])}
        prior=results.get(un,{}).get(mode)
        record(un,b^union,mode)
        if prior is not None:
            results[un][scheme]=results[un][mode]
            results[un][mode]=prior
    output_hash=results[un]['random']['sha256']
    assert all(v['sha256']==output_hash for v in results[un].values())
    combined_info=dict(rule='combined_edits(age_parent,conf,solo,no_visible_charge, companion_scores, absent_scores)[2]',
                sha256=output_hash,overlap=overlap,
                source_sha256={name:hashlib.sha256((ART/('nov29_'+name)/'aligned.npz').read_bytes()).hexdigest()
                               for name in ['passenger_companion_charge_dependence','simultaneous_service_absence']})
    output=dict(combined_replay=combined_info,exported_nov28_29=exports,official_hashes=len(receipts),notes=[
        'fixed/ entries retain the original forecast; the remaining entries apply a named unchanged earlier rule and cached full-fit forecasts to the named cabin or age winner. The same resulting hard file is compared to both winners.',
        'Both winners reproduced from their official scored files. Additional random folds refit challengers, and reuse the same observed outcomes.'],models=results,positive_on_both_parents_and_modes=selected)
    REPORT.write_text(json.dumps(output,indent=2)+'\n')
    print('reviewed',len(results),'positive',selected,flush=True)

if __name__=='__main__':
    with threadpool_limits(2):run()
