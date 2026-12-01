"""Test whole-booking cabin arrangements and the layout of nearby bookings against the fifth tied release."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count, tree
from cabin_basket_champion_n29 import source
from export_receipt_and_consensus_review_n30 import NAME, replay
from paired_view_interactions_n28 import matrices
from tabicl_pair_evidence_n30 import TAGS

OUT = ART/'dec01_booking_cabin_arrangements'
REPORT = ROOT/'reports/nov23_matched_learning_curve/booking_cabin_arrangements_d01.json'


def layout(frame):
    deck, address, side = frame.Cabin.str.split('/', expand=True).fillna('?').to_numpy().T
    lane = np.char.add(deck.astype(str), side.astype(str))
    groups, code = np.unique(frame.PassengerId.str[:4].to_numpy(), return_inverse=True)
    number = pd.to_numeric(address, errors='coerce')
    progress = np.full(len(frame), np.nan)
    for track in np.unique(lane[deck!='?']):
        rows = lane == track
        rooms = np.unique(number[rows])
        progress[rows] = (np.searchsorted(rooms, number[rows])+.5)/len(rooms)
    size = np.bincount(code)
    members = np.split(np.argsort(code, kind='stable'), size.cumsum()[:-1])
    # Each track contains at most one assigned cabin per booking. Compare deck/side layout
    # and relative progression within each occupied track instead of subtracting addresses across decks.
    config = np.zeros((len(groups), 6))
    role = np.full((len(frame), 5), np.nan)
    primary = np.full(len(groups), '?')
    deck_members = {}
    two_cabins_on_one_deck = 0
    for j, rows in enumerate(members):
        rows = rows[deck[rows]!='?']
        if not len(rows):
            continue
        decks, dc = np.unique(deck[rows], return_counts=True)
        _, cc = np.unique(lane[rows], return_counts=True)
        assert len(cc) == len(set(frame.Cabin.iloc[rows]))
        primary[j] = decks[dc.argmax()]
        config[j] = [len(rows), len(cc), len(decks), len(np.unique(side[rows])),
                     1-np.square(cc/len(rows)).sum(), np.ptp(progress[rows])]
        two_cabins_on_one_deck += any(len(np.unique(lane[rows][deck[rows] == d])) > 1 for d in decks)
        for d in decks:
            deck_members.setdefault(d, []).append(j)
        for i in rows:
            role[i] = [(lane[rows]==lane[i]).mean(), (deck[rows]==deck[i]).mean(),
                       (side[rows]==side[i]).mean(), abs(progress[i]-np.mean(progress[rows])),
                       len(np.unique(deck[rows][side[rows]==side[i]]))]
    # Transplant intact diagrams between equal-size parties with the same modal deck and number
    # of observable cabins records. Keep missing-record rows in place when copying individual roles.
    rng = np.random.default_rng(120101)
    source_group = np.arange(len(groups))
    for ix in pd.DataFrame(dict(size=size, deck=primary, recorded=config[:, 0])).groupby(
            ['size','deck','recorded']).indices.values():
        if len(ix)>1:
            perm = rng.permutation(ix)
            source_group[perm] = np.roll(perm, 1)
    placebo = np.full_like(role, np.nan)
    for j, donor in enumerate(source_group):
        rows, peer = members[j], members[donor]
        placebo[rows[deck[rows]!='?']] = role[peer[deck[peer]!='?']]
    def contextual(summary, person):
        near = np.full((len(frame), 8), np.nan)
        for d, bookings in deck_members.items():
            recipients = np.flatnonzero(deck==d)
            pool = np.array(bookings)
            loc = np.searchsorted(pool, code[recipients])
            assert np.array_equal(pool[loc], code[recipients])
            for pos, i in zip(loc, recipients):
                neighbours = np.r_[pool[max(0,pos-4):pos],pool[pos+1:pos+5]]
                if not len(neighbours):
                    continue
                own = summary[code[i], [1,2,4,5]]
                adj = summary[neighbours][:, [1,2,4,5]].mean(0)
                near[i] = np.r_[adj, own-adj]
        return np.c_[summary[code], person, near]
    real = contextual(config, role)
    sham = contextual(config[source_group], placebo)
    return real, sham, dict(orders=len(groups), solo_orders=int((size==1).sum()),
        multiple_orders=int((size>1).sum()), multiple_deck_orders=int((config[:,2]>1).sum()),
        multiple_cabin_orders=int((config[:,1]>1).sum()), multiple_cabins_same_deck_orders=int(two_cabins_on_one_deck),
        transplanted_groups=int((source_group!=np.arange(len(groups))).sum()),
        changed_layout_rows=int((~np.isclose(real,sham,equal_nan=True)).any(1).sum()),
        same_track_max_distinct_cabins_per_order=1)


def reference(frame):
    with np.load(ART/'nov30_release_and_protocol_disagreement/aligned.npz') as z:
        ids,y,previous,known,later=[z[k] for k in ('ids','y','reference','known','later')]
        common=z['historical_quiet']|z['other_common']
        quiet=z['historical_quiet']
    for path in ['nov30_replicate_low_confidence_roster_vote','nov30_audit_next_primary_candidate']:
        with np.load(ART/path/'aligned.npz') as z:
            np.testing.assert_array_equal(z['ids'],ids)
            if 'before' in z:
                agreed=(z['before']&z['votes'].all(0)).any(0)
                np.testing.assert_array_equal(z['same_family_confirm'],agreed)
            else:
                disputed=z['occurrence_control_real_disputes_both_reconfirm']
    edit=agreed|disputed
    parent=previous^edit
    n=len(y)
    np.testing.assert_array_equal(frame.PassengerId,ids)
    with np.load(ART/NAME/'inputs.npz') as z:
        np.testing.assert_array_equal(parent[n:],replay(z)>=.5)
    _,official,digest=source(NAME,frame.iloc[n:])
    np.testing.assert_array_equal(official,parent[n:])
    assert (parent[:n][known]==y[known]).sum()==7131
    with np.load(ART/'nov30_remaining_error_sources/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        still=z['still_unrecovered']
    with np.load(ART/'nov30_tabicl_pair_evidence/reference.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        conf=z['conf']
    return ids,y,parent,known,later,common&~edit,quiet&~edit,still&common&~edit,conf,digest


def run():
    frame=pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')],ignore_index=True)
    ids,y,parent,known,later,agree,quiet,still,conf,digest=reference(frame)
    n=len(y); order=frame.PassengerId.str[:4].to_numpy()
    real,sham,facts=layout(frame)
    x=np.column_stack(matrices(frame))
    sets=(x, np.c_[x,real], np.c_[x,sham])
    solo=frame.PassengerId.str[:4].map(frame.PassengerId.str[:4].value_counts()).eq(1).to_numpy()
    masks={'solo':known&solo[:n],'multiple':known&~solo[:n],'all_comparable':known,'five_agree':known&agree[:n],'historical_consensus':known&quiet[:n],
           'remaining_common':known&still[:n],'earlier':known&~later,'later':later}
    err=parent[:n]!=y
    def stat(flag):
        return {k:count(flag[:n],area,err) for k,area in masks.items()}|dict(
            test=int(flag[n:].sum()),test_solo=int((flag[n:]&solo[n:]).sum()),test_multiple=int((flag[n:]&~solo[n:]).sum()),
            test_five_agree=int((flag[n:]&agree[n:]).sum()),
            test_remaining=int((flag[n:]&still[n:]).sum()))
    OUT.mkdir(exist_ok=True)
    details,standalone={},{}
    votes=[]
    vectors=[]
    idx=pd.Index(ids)
    for tag in TAGS:
        raw=np.full((len(ids),3),np.nan)
        for k in range(8):
            with np.load(ART/'nov30_crossfit_pairwise_manifest_evidence'/f'{tag}_{k}.npz') as p:
                t=p['t'];q=idx.get_indexer(p['ids'])
                np.testing.assert_array_equal(y[t],p['labels'])
                assert (q>=0).all() and np.isnan(raw[q]).all() and not np.isin(order[t],order[q]).any()
            path=OUT/f'{tag}_{k}.npz'
            if not path.is_file():
                scores=np.column_stack([tree().set_params(n_jobs=1).fit(s[t],y[t]).predict(s[q],raw_score=True) for s in sets])
                np.savez_compressed(path,t=t,ids=ids[q],labels=y[t],scores=scores)
            with np.load(path) as p:
                for key,a in [('t',t),('ids',ids[q]),('labels',y[t])]: np.testing.assert_array_equal(p[key],a)
                raw[q]=p['scores']
        assert np.isfinite(raw).all()
        vectors.append(raw)
        b,r,s=(raw*np.where(parent,-1.,1.)[:,None]).T
        rules={'layout_model':r>0,'shuffled_model':s>0,'base_model':b>0,
               'only_real_crosses':(r>0)&(b<=0)&(s<=0),
               'only_sham_crosses':(s>0)&(b<=0)&(r<=0),
               'beats_controls_and_margin':(r>0)&(r-b>conf)&(r-s>conf)}
        votes.append(rules)
        details[tag]={name:stat(flag) for name,flag in rules.items()}
        standalone[tag]={nm:float((((raw[:n,i]>=0)==y)[known]).mean()) for i,nm in enumerate(('base','real','sham'))}
        print(tag,details[tag]['only_real_crosses'],flush=True)
    combined={}
    for name in votes[0]:
        stack=np.stack([v[name] for v in votes])
        for m in (2,3):
            combined[f'{m}_{name}']=stack.sum(0)>=m
    # The deployable subset is the observable agreement across all five scored releases.
    selected=agree&combined['2_only_real_crosses']
    results={name:stat(mask) for name,mask in combined.items()}
    results['five_agree_majority_real_only']=stat(selected)
    results['five_agree_all_real_only']=stat(agree&combined['3_only_real_crosses'])
    inventory={name:{'rows':int(area.sum()),'errors':int((area&err).sum())} for name,area in masks.items()}
    report=dict(parent_submission='59142971',parent_sha256=digest,manifest_geometry=facts,local_regions=inventory,
                test_regions=dict(five_agree=int(agree[n:].sum()),historical_consensus=int(quiet[n:].sum()),remaining_common=int(still[n:].sum())),
                by_split=details,majority_and_unanimous=results,standalone_accuracy=standalone,
                method='Fit identical boosted classifiers using ordinary passenger/booking/cabin predictors, augmented '
                'with the true within-party layout and same-deck layout of eight neighbouring independent bookings, '
                'or augmented with an intact layout transplanted between equal-size, same-modal-deck bookings with equally '
                'many recorded cabins. Training and test queries exclude their whole booking on each split. Local training '
                'comparisons use the fixed fifth-file historical proxy, not newly independent parent refits per split. '
                'Historical consensus and its 435-error subset are separate from simple scored-file agreement. No passenger name or neighbour outcome is used.')
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,parent=parent,known=known,later=later,agree=agree,
                        quiet=quiet,still=still,raw=np.stack(vectors),selected=selected,**combined)
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print('majority',results['five_agree_majority_real_only'],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run()
