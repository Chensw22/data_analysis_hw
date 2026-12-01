"""Replay unscored CSV recipes against the fifth primary leader on aligned held-out passengers."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from age_hazard_evidence_n29 import ART,ROOT,FEES,count
from five_scored_releases_d01 import load
from overlap_manifest_error_repairs_d01 import OUT as PREVIOUS
from validate_scored_selection_history_d01 import OUT as VALIDATED_HISTORY, test_pending_booking_allocation
from audit_legacy_queue_reach_n26 import OLD,archived
from audit_export_score_limits_n23 import all_candidate_votes
from broad_geographic_transfer_n23 import load as old_data
from pending_family_coverage_n23 import PAIRS,SEEDS,DONOR
from six_way_against_scored_nine_n26 import test_decisions
from audit_next_primary_candidate_n30 import official_files
from verify_unbilled_cabin_and_party_scope_n30 import choices,geography,BOOKING,aligned
from three_tied_releases_n30 import data as third
from replay_combined_cabin_evidence_n30 import edits
from corroborate_untouched_zero_orders_n30 import evaluate

REPORT=ROOT/'reports/nov23_matched_learning_curve/rebase_unscored_exports_d01.json'
OUT=ART/'dec01_rebase_unscored_exports'


def run():
    ids,y,champ,known,later,_,_=load()
    n=len(y);test=pd.Series(ids[n:]);size=len(ids)
    with np.load(PREVIOUS/'aligned.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        area=a['uncovered']
    def bank(folder):
        with np.load(ART/folder) as a:
            k='ids' if 'ids' in a else 'passenger'
            np.testing.assert_array_equal(a[k],ids)
            if 'y' in a:np.testing.assert_array_equal(a['y'],y)
            return {k:a[k] for k in a}
    def file(name):
        return test_decisions(name,test)[0]
    out={};votes={}
    def measure(name,tag,row,before,after,whole):
        native,original=before[len(row):],after[len(row):]
        np.testing.assert_array_equal(file(name),original)
        assert len(before)==len(after)==len(row)+len(test)
        current=np.r_[champ[row],champ[n:]]
        q=np.r_[row,np.arange(n,size)]
        transferred=(before==current)&(after!=before)
        direct=after!=current
        mask=known[row]
        err=y[row]!=current[:len(row)]
        result={}
        for action,u in [('increment_only',transferred),('entire_old_file',direct)]:
            local=u[:len(row)];tests=u[len(row):]
            result[action]=dict(all=count(local,mask,err),whole_order=count(local,mask&whole,err),
                          persistent=count(local,mask&area[row]&whole,err),later=count(local,mask&later[row]&whole,err),
                          test=int(tests.sum()),test_persistent=int((tests&area[n:]).sum()))
        result.update(local_length=int(mask.sum()),clean_local_length=int((mask&whole).sum()),persistent_errors_evaluated=int((mask&whole&area[row]&err).sum()))
        out.setdefault(name,{})[tag]=result
        packed=np.zeros(size,bool);packed[q]=transferred
        votes[name+'/'+tag]=packed
    full=np.arange(n);whole=np.ones(n,bool)
    name='proposal_n27_architecture_increment';ac=bank('nov27_repeated_architecture_increment/aligned.npz')
    outside=bank('nov27_outsider_directional/aligned.npz')
    parent=outside['parent']
    for tag in ('random','ordered'):
        native=ac[tag+'_parent']
        measure(name,tag,full,native,native^ac[tag],whole)
    party=bank('nov27_broad_population_expert_crosscheck/unanimous_party_actions.npz')
    fare=bank('nov27_fifty_fare_adjudication/scores.npz')
    receipt=bank('nov27_masked_reference_receipts/replica/aligned.npz')
    for tag in ('random','ordered'):
        for name,v in [('unanimous_party_experts',party[tag]),('fifty_fare_adjudication',fare['level_fifty_'+tag+'_up'])]:
            measure('proposal_n27_'+name,tag,full,parent,parent^v,whole)
    measure('proposal_n27_matched_receipt_context','replicated_two_banks',full,parent,parent^receipt['action_replicate_independent_shift'],whole)
    old=bank('nov27_unsubmitted_audit/archived_releases.npz')
    idx=dict(zip(list(old['names']),old['pred'].T,strict=True))
    measure('proposal_n25_confirmed_awake_union','archived_random',full,idx['nine'],idx['fields_awake'],whole)
    f,sy,_,si,folds,conf,base,masks,solo,same=third()
    np.testing.assert_array_equal(ids,si);np.testing.assert_array_equal(sy,y)
    joint=bank('nov30_joint_booking_interactions/aligned.npz')
    neighbors=aligned('nov29_neighboring_cabin_manifest',ids,y);sides=aligned('nov29_adjusted_cabin_side_contrasts',ids,y)
    zero=~f[FEES].gt(0).any(axis=1).to_numpy()
    solo_union=edits(f,y,ids,folds,base,solo,same)
    for tag,p in base.items():
        geo=geography(neighbors[tag],sides[tag],sides[tag+'_details'],p)
        v=choices(geo,joint[tag],p,solo,zero&same[tag])['confirmed_interaction']
        measure('proposal_n30_unbilled_cabin_and_booking',tag,full,p,p^v,whole)
        measure('proposal_n30_routed_unbilled_solo_cabins',tag,full,p,p^(solo_union[tag]&solo),whole)
    zero_action,_,_=evaluate(f,y,ids,folds,conf,base,masks,solo,same)
    p=base['random']
    measure('proposal_n30_confirmed_untouched_zero_orders','replicated_union',full,p,p^zero_action,whole)
    row,old_y,frame,groups,_=old_data()
    np.testing.assert_array_equal(y[row],old_y)
    np.testing.assert_array_equal(np.array([int(x[:4]) for x in ids[row]]),groups)
    t_native=file('proposal_v131_party_consensus')
    weight=json.loads((PAIRS/'test_budget.json').read_text())['test']['change_150']['weight']
    for ix,seed in enumerate([*map(str,SEEDS),'v131']):
        r,p=all_candidate_votes(frame,groups,row,old_y,seed,weight)
        with np.load(ART/f'nov23_broad_partition_evidence/{seed}.npz') as a:
            np.testing.assert_array_equal(row,a['row'])
            fold=a['fold']
        cold=np.empty(len(row),bool)
        for k in np.unique(fold):
            h=fold==k
            cold[h]=~np.isin(groups[h],groups[~h])
        for alias in OLD:
            name='proposal_n23_'+alias
            _,expected=archived(alias,seed,ix)
            assert int((p[name]==old_y).sum()-(r==old_y).sum())==expected
            after=np.r_[p[name],file(name)]
            measure(name,seed,row,np.r_[r,t_native],after,cold)
            if alias in ('all_booking_union','large_booking_union','pending_family_support'):
                measure(name,seed+'_increment_vs_queued',row,np.r_[p[DONOR],file(DONOR)],after,cold)
    out['proposal_n28_corroborated_booking_allocation']=test_pending_booking_allocation()
    snapshot=json.loads(VALIDATED_HISTORY.read_text())
    wanted={r['name'] for r in snapshot['unscored_csvs']}
    assert len(wanted)==16
    assert wanted==set(out),wanted^set(out)
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'votes.npz',ids=ids,y=y,names=np.array(list(votes)),votes=np.stack(list(votes.values())))
    # The native versions provide complete passenger-level decisions. A subset of incumbent
    # training decisions is unavailable. Mark that subset explicitly and exclude it from comparisons.
    names=['proposal_n27_unanimous_party_experts','proposal_n27_fifty_fare_adjudication',
           'proposal_n30_unbilled_cabin_and_booking','proposal_n30_routed_unbilled_solo_cabins']
    flags=np.stack([[votes[name+'/'+tag] for name in names] for tag in ('random','ordered')])
    available=np.r_[known,np.ones(len(ids)-n,bool)]
    flags[:,:,~available]=False
    np.testing.assert_array_equal(flags[0,:,n:],flags[1,:,n:])
    packet=OUT/'paired_pending_modules.npz'
    np.savez_compressed(packet,ids=ids,y=y,parent=champ,known=known,later=later,remaining=area,
             reference_available=available,methods=np.array(names),protocols=np.array(['random','ordered']),flags=flags)
    with np.load(packet) as a:
        np.testing.assert_array_equal(a['flags'],flags)
        assert not a['flags'][:,:,~a['reference_available']].any()
    official,_,missing=official_files(ids[n:])
    last_ref=max(int(r['ref']) for r in snapshot['records'])
    assert not [ref for ref in missing if int(ref)<=last_ref]
    official={ref:values for ref,values in official.items() if int(ref)<=last_ref}
    unions={}
    for width in (3,4):
        combinations={}
        for tag,tensor in [('random',flags[0]),('ordered',flags[1]),('matched_support',flags.all(0))]:
            u=tensor[:width].any(0)
            candidate=champ[n:]^u[n:]
            distances=sorted((int((candidate!=z[0]).sum()),ref) for ref,z in official.items())
            combinations[tag]=dict(all=count(u[:n],known,y!=champ[:n]),later=count(u[:n],later,y!=champ[:n]),
              persistent=count(u[:n],known & area[:n],y!=champ[:n]),test=int(u[n:].sum()),
              test_persistent=int((u[n:]&area[n:]).sum()),nearest=distances[:3])
        unions[str(width)]=combinations
    report=dict(candidates=out,combined_small_modules=unions,method='Each submitted-file hash is checked against its frozen manifest. Apply an earlier change only where its native reference still agrees with the current primary leader. For seven Nov23 recipes, evaluate the available historical 6,954 passenger rows, explicitly count cases whose booking is absent from the corresponding training split. Additional grouped plans replay their own fitted reference while using the single frozen final test CSV. Passenger estimates outside that panel are unavailable. Three union plans are additionally compared to their queued donor parent. The members of a union or repeated predictions need not be independent.')
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    for name,bank_data in out.items():
        print(name,[(tag,d['increment_only']['whole_order'],d['increment_only']['persistent'],d['increment_only']['test']) for tag,d in bank_data.items() if 'increment_only' in d])


if __name__=='__main__':
    with threadpool_limits(1):run()
