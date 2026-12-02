"""Recover the paired historical 59199611 amplitude from the exact export ancestors."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logit

from rebase_fare_six_n26 import champions, predict
from held_expert_portfolios_n26 import sources, SIX, DECK, panel_predictions
from export_directional_foundation_n27 import apply as directional
from export_six_way_dispute_n26 import combine as six_combine
from export_fare_deck_n26 import combine as fare_combine
from kaggle_workflow import sha256
from scored_causilo_incumbent import load

ROOT = Path(__file__).resolve().parent
ART = ROOT / 'artifacts'
BASE = 'proposal_n26_champion_fare_six'
FOUNDATION = 'proposal_n27_directional_foundation'
AFTER = ['proposal_n28_tied_raw_crosscheck','proposal_n28_profile_and_bill_review','proposal_n29_zero_receipt_density',
         'proposal_n29_coupled_service_families','proposal_n29_cabin_basket_concordance','proposal_n30_destination_and_zero_errors',
         'proposal_n30_receipt_and_consensus_review','proposal_d01_supported_context_and_consensus','proposal_d01_replicated_missing_receipts']


def official(name, ids):
    folder = ART / name
    scores = pd.read_csv(folder/'test_probabilities.csv', float_precision='round_trip')
    csv = pd.read_csv(folder/'submission.csv')
    np.testing.assert_array_equal(ids, scores.PassengerId)
    np.testing.assert_array_equal(ids, csv.PassengerId)
    np.testing.assert_array_equal(scores.probability, scores.reload_probability)
    np.testing.assert_array_equal(scores.probability >= .5, csv.Transported)
    manifest = json.loads((folder/'manifest.json').read_text())
    assert manifest['sha256'] == sha256(folder/'submission.csv')
    return scores.probability.to_numpy()


def stages(anchor, raw, fine, experts, votes, eligible):
    fare = fare_combine(anchor,raw,fine,eligible)
    joint = six_combine(fare,experts,votes,eligible)
    np.testing.assert_array_equal(joint,predict(anchor,raw,fine,experts,votes,eligible)['joint'])
    origin = np.where((joint>=.5)!=(fare>=.5),2,np.where((fare>=.5)!=anchor,1,0))
    assert np.isin(joint[origin==0], [0.,1.]).all()
    return joint, origin


def historical(ids, y, known, old):
    n = len(y)
    first, covered, _, _ = champions()
    np.testing.assert_array_equal(known, covered)
    v = sources()[-1]['full']
    np.testing.assert_array_equal(v['ids'],np.arange(n))
    np.testing.assert_array_equal(v['passenger'],ids[:n])
    p = panel_predictions(v,'full')
    with np.load(DECK/'deck_estimates.npz') as z:
        eligible = z['eligible'][:n]
    train,train_origin = stages(first,p['neural_deck_raw'],p['neural_deck_fine'],np.column_stack([p[name] for name in SIX]),
                                v['votes'][:,:18],eligible)
    with np.load(ART/BASE/'scores.npz') as z:
        np.testing.assert_array_equal(z['passenger'],ids[n:])
        test,test_origin=stages(z['anchor'],z['raw'],z['fine'],z['challengers'],z['family_votes'],z['eligible'])
    np.testing.assert_array_equal(test,official(BASE,ids[n:]))
    early = np.r_[train,test]
    source = np.r_[train_origin,test_origin]
    with np.load(ART/'nov27_dissent_likelihood_transfer/aligned.npz') as z:
        np.testing.assert_array_equal(z['passenger'],ids)
        np.testing.assert_array_equal(z['y'],y)
        np.testing.assert_array_equal(early>=.5,z['first'])
        flags=z['random_median']
    with np.load(ART/'nov26_latent_passenger_difficulty/panel.npz') as z:
        np.testing.assert_array_equal(ids,z['passenger'])
        np.testing.assert_array_equal(y,z['y'])
        np.testing.assert_array_equal(z['names'][-3:],['Mitra','TabICL fare','Nori fare'])
        med = np.median(z['scores'][:,-3:],axis=1)
    foundation = np.where(flags,med,early)
    source[flags]=3
    with np.load(ART/FOUNDATION/'inputs.npz') as z:
        replay=directional(z['parent'],z['scores'],z['cuts'])
    np.testing.assert_array_equal(foundation[n:],replay)
    np.testing.assert_array_equal(replay,official(FOUNDATION,ids[n:]))
    assert not np.isclose(foundation,.5,atol=0.,rtol=0.).any()
    deployed = replay.copy()
    history = []
    for stage in AFTER:
        p = official(stage,ids[n:])
        flip = (p>=.5)!=(deployed>=.5)
        mirror = np.where(flip,1-deployed,deployed)
        delta = np.max(abs(mirror-p))
        assert delta < 2e-14
        history.append(dict(stage=stage, changed=int(flip.sum()), max_error=float(delta)))
        deployed=p
    np.testing.assert_array_equal(old[n:],deployed>=.5)
    reflected=(foundation>=.5)!=old
    result=np.where(reflected,1-foundation,foundation)
    np.testing.assert_allclose(result[n:],deployed,atol=2e-14,rtol=0)
    result[n:]=deployed
    return result, med, source, reflected, history


def summarize(pred, base, y, masks):
    changes=pred!=base
    correct=pred[:len(y)]==y
    out={}
    for tag,mask in masks.items():
        fixed=int((changes[:len(y)]&mask&correct).sum())
        damaged=int((changes[:len(y)]&mask&~correct).sum())
        out[tag]=dict(rows=int(mask.sum()),fixed=fixed,damaged=damaged,net=fixed-damaged)
    out['test_changed']=int(changes[len(y):].sum())
    return out


def run():
    ids,y,incumbent,known,later=load()
    n=len(y)
    with np.load(ART/'dec02_audit_exact_profile_donors/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        old=z['parent']
    with np.load(ART/'causilo_full_d02/aligned.npz') as z,np.load(ART/'proposal_rank_first_causilo_incumbent/prediction_packet.npz') as deployed:
        np.testing.assert_array_equal(z['ids'],ids)
        np.testing.assert_array_equal(deployed['ids'],ids[n:])
        raw=np.r_[z['causilo_full'][:n],deployed['raw']]
    exact, med, source, reflected, history = historical(ids,y,known,old)
    assert not ((exact>=.5)!=old).any()
    base=incumbent>=.5
    direction=np.where(old,1.,-1.)
    reference=logit(raw.clip(1e-15,1.-1e-15))
    np.testing.assert_array_equal(reference+direction*np.log(2)>=0,base)
    methods=dict(
        equal_probability_average=(raw+exact)>=1.,
        amplitude_scaled_fixed_odds=(reference+direction*np.log(2)*(2*abs(exact-.5)))>=0,
        bounded_incumbent_log_odds=(reference+np.clip(logit(exact.clip(1e-15,1-1e-15)),-np.log(2),np.log(2)))>=0,
        foundation_proxy_fixed_odds=(reference+direction*np.log(2)*(2*abs(med-.5)))>=0,
    )
    with np.load(ART/'dec02_three_action_repair_policy/design.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        fold=z['folds'][0,:n]
    masks=dict(known=known,later=later,**{f'fold{k}':known&(fold==k) for k in range(5)})
    def layers(which):
        return dict(zip(['hard_nine','fare_expert','six_experts','three_foundation_median'],
                        np.bincount(source[which],minlength=4).tolist()))
    m=np.r_[known,np.zeros(len(ids)-n,bool)]
    t=np.arange(len(ids))>=n
    folder=ART/'dec02_recovered_incumbent_amplitude'
    folder.mkdir(exist_ok=True)
    traceable=m | t
    paired=np.where(traceable,exact,np.nan)
    np.savez_compressed(folder/'paired.npz',ids=ids,y=y,known=known,later=later,probability=paired,
                        absolute_margin=abs(paired-.5),origin=np.where(traceable,source,-1),
                        mirrored_after_foundation=reflected&traceable,foundation_proxy=med)
    result=dict(reference='59199611',comparator='59254610',n_train=n,n_matched=int(known.sum()),
        n_unmatched=int((~known).sum()), n_test=int(t.sum()),matched_layers=layers(m),test_layers=layers(t),
        matched_reflected_after_foundation=int((reflected&m).sum()), test_reflected_after_foundation=int((reflected&t).sum()),
        matched_exactly_zero_or_one=int(np.isin(exact[m],[0.,1.]).sum()), test_exactly_zero_or_one=int(np.isin(exact[t],[0.,1.]).sum()),
        verified_test_chain=history, methods={key:summarize(pred,base,y,masks) for key,pred in methods.items()},
        limits='Matched OOF replays archived eight-fold and nested policy decisions; the 161 unmatched training rows are excluded from every comparison. Known and later are historical development rows. Test amplitude verified across all stages; most values encode binary decisions. Three-foundation median is a comparison proxy, not exported confidence on hard rows.')
    dest=ROOT/'reports/nov23_matched_learning_curve/recovered_incumbent_amplitude_d02.json'
    dest.write_text(json.dumps(result,indent=2)+'\n')
    print({k:(v['known'],v['later'],v['test_changed']) for k,v in result['methods'].items()},result['matched_layers'],result['test_layers'])

if __name__=='__main__':
    run()
