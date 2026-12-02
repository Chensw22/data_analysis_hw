"""Compare Causilo's fixed input with outcome-free booking, bill and location context."""
import argparse
import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

from run import ROOT, DESIGN

BILLS = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
CATEGORIES = ['HomePlanet', 'Destination', 'Deck', 'Side', 'CryoSleep', 'VIP']


def features(frame):
    group = frame.PassengerId.str[:4].astype(int)
    x = frame.drop(columns=['PassengerId', 'Cabin']).copy()
    x[['Deck', 'CabinNumber', 'Side']] = frame.Cabin.str.split('/', expand=True)
    x['CabinNumber'] = pd.to_numeric(x.CabinNumber)
    x['BookingSize'] = frame.groupby(group).PassengerId.transform('size')
    x['TotalPaid'] = x[BILLS].sum(axis=1, min_count=len(BILLS))
    for name in CATEGORIES:
        x[name] = x[name].astype('string')
    original = list(x)
    x['PersonalPaid'] = x[['RoomService', 'Spa', 'VRDeck']].sum(axis=1, min_count=3)
    x['RetailDiningPaid'] = x[['ShoppingMall', 'FoodCourt']].sum(axis=1, min_count=2)
    positive = x.TotalPaid.where(x.TotalPaid > 0)
    x['PersonalShare'] = x.PersonalPaid / positive
    x['RetailDiningShare'] = x.RetailDiningPaid / positive
    peer = pd.DataFrame(dict(Age=frame.Age, CryoSleep=frame.CryoSleep.map({True: 1., False: 0.}),
                             TotalPaid=x.TotalPaid, PersonalPaid=x.PersonalPaid, RetailDiningPaid=x.RetailDiningPaid))
    count = peer.notna().groupby(group).transform('sum') - peer.notna().astype(int)
    total = peer.fillna(0).groupby(group).transform('sum') - peer.fillna(0)
    peer_mean = (total / count.where(count > 0)).add_prefix('OtherMemberMean')
    assert peer_mean.loc[x.BookingSize.eq(1)].isna().all().all()
    x = pd.concat([x, peer_mean], axis=1)
    x['LaneRelativeCabin'] = x.groupby(['Deck', 'Side']).CabinNumber.rank(pct=True)
    x['DeckPlanetTotalPaidRank'] = x.groupby(['Deck', 'HomePlanet']).TotalPaid.rank(pct=True)
    assert set(x).isdisjoint({'Name','Transported','PassengerId','Cabin'})
    return x, original, group.to_numpy()


def compare(after, before, labels, mask):
    ok = after[:len(labels)] == labels
    prev = before[:len(labels)] == labels
    repair, harm = (mask & ok & ~prev).sum(), (mask & ~ok & prev).sum()
    return dict(rows=int(mask.sum()), corrected=int(repair), damaged=int(harm), net=int(repair-harm),
                correct_after=int((mask&ok).sum()), correct_before=int((mask&prev).sum()))


def run(mode):
    released = ROOT / 'artifacts/causilo_d02'
    sys.path.insert(0, str(released/'packages'))
    from causilo import CausiloClassifier
    weights = released/'model.safetensors'
    with weights.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    assert digest == 'b378d856b0d4cf894426b5d2023db186c44b5e0d1b9261046ccb1f433bc99bf2'
    folder = ROOT / f'artifacts/causilo_manifest_{mode}_d02'
    folder.mkdir(exist_ok=True)
    frames = [pd.read_csv(ROOT/'data/official'/f'{s}.csv', usecols=lambda k: k!='Name') for s in ('train','test')]
    y = frames[0].pop('Transported').to_numpy(bool)
    frame = pd.concat(frames, ignore_index=True)
    ids = frame.PassengerId.to_numpy(str)
    x, original, group = features(frame)
    fingerprint = hashlib.sha256(pd.util.hash_pandas_object(x, index=False).values.tobytes() +
                                 '|'.join(x.columns).encode() + mode.encode()).hexdigest()
    with np.load(DESIGN/'design.npz') as z:
        np.testing.assert_array_equal(z['ids'], ids)
        np.testing.assert_array_equal(z['group'], group)
        np.testing.assert_array_equal(z['y'], y)
        fold, reserved = z['folds'][0], z['reserved']
    base_folder = released if mode == 'light' else ROOT/'artifacts/causilo_full_d02'
    score, baseline, ref = (np.full(len(x), np.nan) for _ in range(3))
    torch.set_num_threads(3)
    for k in range(5):
        with np.load(DESIGN/f'reserved-raw-80971_{k}_references.npz') as z:
            train, ask = z['train'], z['query']
            np.testing.assert_array_equal(train, np.flatnonzero(~reserved[:len(y)] & (fold[:len(y)] != k)))
            np.testing.assert_array_equal(ask, np.flatnonzero(fold == k))
            np.testing.assert_array_equal(z['y_train'], y[train])
            assert not np.isin(group[train], group[ask]).any()
            ref[ask] = z['query_scores'].mean(1)
        with np.load(base_folder/f'fold{k}.npz') as z:
            np.testing.assert_array_equal(z['ids'], ids[ask])
            np.testing.assert_array_equal(z['train'], train)
            baseline[ask] = z['p']
        path = folder/f'fold{k}.npz'
        if path.exists():
            with np.load(path) as z:
                np.testing.assert_array_equal(ids[ask], z['ids'])
                np.testing.assert_array_equal(train, z['train'])
                assert z['fingerprint'].item() == fingerprint
                score[ask] = z['p']
        else:
            start = time.monotonic()
            settings = dict(mode='light', max_context=2048) if mode=='light' else dict(mode='default')
            model = CausiloClassifier(checkpoint_path=weights, device='cpu', random_state=441, **settings)
            model.fit(x.iloc[train], y[train].astype(int))
            score[ask] = model.predict_proba(x.iloc[ask])[:, 1]
            assert np.isfinite(score[ask]).all()
            np.savez_compressed(path, ids=ids[ask], train=train, p=score[ask], fingerprint=fingerprint)
            print(f'{mode} fold {k} in {time.monotonic()-start:.1f}s', flush=True)
    with np.load(ROOT/'artifacts/dec02_audit_exact_profile_donors/aligned.npz') as z:
        np.testing.assert_array_equal(ids, z['ids'])
        np.testing.assert_array_equal(y, z['y'])
        parent, known, later = z['parent'], z['known'], z['later']
    n = len(y)
    positive = x[BILLS].gt(0)
    g_sleep = x.Deck.eq('G').fillna(False).to_numpy(bool) & frame.CryoSleep.eq(True).to_numpy() & ~positive.any(axis=1).to_numpy()
    f_mixed = x.Deck.eq('F').fillna(False).to_numpy(bool) & positive[['FoodCourt','ShoppingMall']].any(axis=1).to_numpy() & positive[['RoomService','Spa','VRDeck']].any(axis=1).to_numpy()
    scopes = dict(all=np.ones(n,bool), known=known, later=later, g_sleep=known&g_sleep[:n], f_mixed=known&f_mixed[:n],
                  **{f'fold{k}': fold[:n] == k for k in range(5)})
    new, old = score>.5, baseline>.5
    challenger_only = np.where(new != old, new, parent)
    stats = {name:{k:compare(after, before, y, mask) for k,mask in scopes.items()} for name,after,before in
             [('engineered_vs_original', new, old),('engineered_vs_public_replay', new, parent),
              ('unique_changes_vs_public_replay', challenger_only, parent),('engineered_vs_original_halfmix',score+ref>1,baseline+ref>1)]}
    np.savez_compressed(folder/'aligned.npz', ids=ids,p=score,original=baseline,reference=ref)
    destination = ROOT/f'reports/causilo_manifest_{mode}_d02'
    destination.mkdir(exist_ok=True)
    result = dict(mode=mode, weights=digest, original=original, added=list(x.columns[len(original):]),
                  test_differences=int((new[n:]!=old[n:]).sum()), metrics=stats,
                  note='Unlabelled train and test features supply manifest ranks and peer aggregates. Same fixed model, training bookings, seed and scoring rows on both sides. Later is a reused reserved set.')
    (destination/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(stats['engineered_vs_original']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['light','default'], default='light', nargs='?')
    run(parser.parse_args().mode)
