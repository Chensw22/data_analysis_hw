"""Test whether whole-field reconstruction helps an isolated transport classifier."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'artifacts/dec02_protected_manifest_reconstruction'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/protect_outcome_training_during_manifest_reconstruction_d02.json'
TAGS = ('reserved-raw-80971', 'booking_contiguous', 'berth_contiguous')
MODES = ('ordinary', 'plain_shuffled', 'plain_real', 'protected_shuffled', 'protected_real')
VIEWS = ('registration', 'charges', 'berth')


def permuted_targets(group, states, train, seed):
    """Permute each view independently within observable coarse categories."""
    rng = np.random.default_rng(seed)
    donor = np.tile(np.arange(len(group)), (len(VIEWS), 1))
    for j, code in enumerate(states.T):
        for s in np.unique(code[train]):
            use = rng.permutation(train[code[train] == s])
            ordered = use[np.argsort(group[use], kind='stable')]
            shift = np.unique(group[use], return_counts=True)[1].max()
            if len(use) >= 2 * shift:
                donor[j, ordered] = np.roll(ordered, shift)
        np.testing.assert_array_equal(np.sort(donor[j, train]), train)
        np.testing.assert_array_equal(code[donor[j, train]], code[train])
        moved = donor[j, train] != train
        assert (group[donor[j, train[moved]]] != group[train[moved]]).all()
    return donor


def worker():
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(OUT / 'design.npz') as packet:
        ids, y, group, reserve, folds, raw, ranges, context, strata = [packet[k] for k in
            ('ids','y','group','reserve','folds','raw','ranges','context','strata')]
    label = torch.tensor(y, dtype=torch.float32)
    field = torch.tensor(np.repeat(np.arange(len(VIEWS)), np.diff(ranges)), dtype=torch.long)
    view_map = torch.eye(len(VIEWS))
    n = len(y)

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(nn.Linear(raw.shape[1] + context.shape[1] + len(VIEWS), 58),
                                         nn.LayerNorm(58), nn.SiLU(), nn.Linear(58, 30), nn.SiLU())
            self.outcome = nn.Linear(30, 1)
            self.decoder = nn.Sequential(nn.Linear(30, 34), nn.SiLU(), nn.Linear(34, raw.shape[1]))

        def encode(self, raw_values, peers, mask=None):
            indicator = raw_values.new_zeros((len(raw_values), len(VIEWS))) if mask is None else view_map[mask]
            occupied = raw_values.masked_fill(indicator[:, field].bool(), 0.)
            return self.encoder(torch.cat((occupied, peers, indicator), 1))

        def score(self, raw_values, peers):
            return self.outcome(self.encode(raw_values, peers)).flatten()

        def repair(self, raw_values, peers, mask, target):
            guess = self.decoder(self.encode(raw_values, peers, mask))
            select = mask[:, None] == field
            row_loss = F.smooth_l1_loss(guess, target, reduction='none')
            return ((row_loss * select).sum(1) / select.sum(1)).mean()

    def protect(loss, reconstruction, model):
        shared = tuple(model.encoder.parameters())
        decision = tuple(model.outcome.parameters())
        decoder = tuple(model.decoder.parameters())
        primary = torch.autograd.grad(loss, (*shared, *decision))
        auxiliary = torch.autograd.grad(reconstruction, (*shared, *decoder))
        num = len(shared)
        dot = sum((a*b).sum() for a,b in zip(primary[:num], auxiliary[:num], strict=True))
        energy = sum(a.square().sum() for a in primary[:num]).clamp_min(1.e-12)
        conflict = torch.minimum(dot, dot.new_zeros(())) / energy
        for p, a, b in zip(shared, primary[:num], auxiliary[:num], strict=True):
            p.grad = a + .55 * (b - conflict * a)
        for p, a in zip(decision, primary[num:], strict=True):
            p.grad = a
        for p, b in zip(decoder, auxiliary[num:], strict=True):
            p.grad = .55 * b
        return float(dot < 0)

    for j, (tag, fold) in enumerate(zip(TAGS, folds, strict=True)):
        scores = np.full((len(ids), len(MODES)), np.nan)
        logs = []
        for k in range(5):
            training = np.flatnonzero(~reserve[:n] & (fold[:n] != k))
            query = np.flatnonzero(fold == k)
            assert not reserve[training].any() and not np.isin(group[training], group[query]).any()
            x, peers = [torch.tensor(((v-v[training].mean(0)) / v[training].std(0).clip(.15)).clip(-6, 6),
                                     dtype=torch.float32) for v in (raw, context)]
            seed = 62561 + 31*j + k
            sham = permuted_targets(group, strata, training, seed + 31)
            np.savez_compressed(OUT / f'{tag}_{k}_reconstruction_plan.npz', training=training, query=query, donor=sham[:, training])
            outcomes = {}
            for mode, name in enumerate(MODES):
                torch.manual_seed(seed)
                model = Network()
                optimizer = torch.optim.AdamW(model.parameters(), lr=.0018, weight_decay=.025)
                rng = np.random.default_rng(seed)
                masks = np.random.default_rng(seed + 51)
                predictions = []
                projected = 0.
                iterations = 0
                for epoch in range(25):
                    for rows in np.array_split(rng.permutation(training), int(np.ceil(len(training)/240))):
                        values = x[rows]
                        objective = F.binary_cross_entropy_with_logits(model.score(values, peers[rows]), label[rows])
                        optimizer.zero_grad()
                        if mode:
                            hide = masks.integers(len(VIEWS), size=len(rows))
                            target = x[sham[hide, rows]] if mode in (1, 3) else values
                            reconstruction = model.repair(values, peers[rows], torch.tensor(hide), target)
                            if mode >= 3:
                                projected += protect(objective, reconstruction, model)
                            else:
                                (objective + .55*reconstruction).backward()
                        else:
                            objective.backward()
                        optimizer.step()
                        iterations += 1
                    if epoch in (14, 19, 24):
                        with torch.no_grad():
                            predictions.append(model.score(x[query], peers[query]).sigmoid().numpy())
                scores[query, mode] = np.mean(predictions, axis=0)
                with torch.no_grad():
                    risk = [float(model.repair(x[query], peers[query], torch.full((len(query),), v), x[query]))
                            for v in range(len(VIEWS))]
                outcomes[name] = dict(projection_fraction=projected/iterations if mode >= 3 else None,
                                      held_reconstruction=dict(zip(VIEWS, risk, strict=True)))
            logs.append(dict(fold=k, train=len(training), query=len(query), shuffled=np.count_nonzero(
                             sham[:, training] != training, axis=1).tolist(), approaches=outcomes))
        assert np.isfinite(scores).all()
        np.savez_compressed(OUT/f'{tag}.npz', ids=ids, y=y, probability=scores, fold=fold, fits=json.dumps(logs))
        print('fit', tag, flush=True)


def run():
    import pandas as pd

    from age_hazard_evidence_n29 import FEES, count
    from paired_view_interactions_n28 import matrices
    from rebuild_reserved_order_models_d02 import OUT as CLEAN
    from route_archived_corrections_on_later_bookings_d02 import OUT as HISTORY
    from scored_missing_receipts_d01 import load

    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT/'data/raw'/f'{part}.csv', usecols=lambda c: c != 'Name')
                       for part in ('train','test')], ignore_index=True)
    np.testing.assert_array_equal(ids, frame.PassengerId)
    np.testing.assert_array_equal(y, frame.Transported.iloc[:n])
    with np.load(CLEAN/'design.npz') as z:
        np.testing.assert_array_equal(z['ids'], ids)
        np.testing.assert_array_equal(z['y'], y)
        reserve, group, folds = [z[k] for k in ('reserved','group','folds')]
    assert reserve[n:].all() and reserve[np.flatnonzero(later)].all()
    *views, context = matrices(frame.drop(columns='Transported'))
    values = frame[FEES]
    positive = values.gt(0).to_numpy()
    paid = positive.sum(1)
    missing = values.isna().sum(1).to_numpy()
    solo = np.bincount(group)[group] == 1
    slept = frame.CryoSleep.eq(True).to_numpy()
    origin = pd.factorize(frame.HomePlanet, use_na_sentinel=False)[0]
    deck = frame.Cabin.str.split('/', expand=True)[0]
    cabin_tier = np.select((deck.eq('F'), deck.eq('G')), (0, 1), 2)
    regimes = (slept * 6 + paid) * 2 + solo
    amount_tier = np.digitize(values.sum(1), [1., 200., 700., 1500., 4000.])
    states = np.column_stack((regimes * 3 + cabin_tier,
                              ((regimes * 3 + missing.clip(max=2)) * 6 + amount_tier) * 5 + origin,
                              (regimes * 5 + origin)))
    OUT.mkdir(exist_ok=True)
    ranges = np.r_[0, np.cumsum([v.shape[1] for v in views])]
    np.savez_compressed(OUT/'design.npz', ids=ids, y=y, group=group, reserve=reserve, folds=folds,
                        raw=np.column_stack(views), ranges=ranges, context=context, strata=states)
    subprocess.run([str(ROOT/'.venv-neural/bin/python'), __file__, 'worker'], check=True)

    with np.load(HISTORY/'actions.npz') as z:
        for key, vec in (('ids',ids), ('y',y), ('parent',parent)):
            np.testing.assert_array_equal(z[key], vec)
        uncovered = ~z['full'].any(1)
    wrong = y != parent[:n]
    mixed = frame.CryoSleep.eq(False).to_numpy() & positive[:, [1,2]].any(1) & positive[:, [0,3,4]].any(1)
    regions = dict(all=known, later=later, common=known & common[:n], persistent=known & persistent[:n],
                   uncovered=known & persistent[:n] & uncovered[:n])
    regions['uncovered_mix'] = regions['uncovered'] & mixed[:n]
    regions['uncovered_sleep'] = regions['uncovered'] & slept[:n] & (paid[:n] == 0)
    assert (regions['uncovered'] & wrong).sum() == 482

    def measure(flag):
        return {name: count(flag[:n], area, wrong) for name, area in regions.items()} | {'test': int(flag[n:].sum())}

    report, bank = {}, []
    methods = MODES + ('clean_tree_stack','stack_and_real','stack_and_sham')
    for tag, fold in zip(TAGS, folds, strict=True):
        with np.load(OUT/f'{tag}.npz') as z, np.load(CLEAN/f'{tag}.npz') as ref:
            np.testing.assert_array_equal(z['ids'], ids)
            np.testing.assert_array_equal(z['y'], y)
            np.testing.assert_array_equal(z['fold'], fold)
            np.testing.assert_array_equal(ref['fold'], fold)
            fitting, scores, tree = json.loads(str(z['fits'])), z['probability'], ref['probability'][:, 1]
        combined = np.column_stack((scores, tree, .65*tree + .35*scores[:, 4], .65*tree + .35*scores[:, 3]))
        altered = (combined >= .5) != parent[:, None]
        flags = dict(zip(methods, altered.T, strict=True))
        flags['protected_only'] = altered[:, 4] & ~altered[:, :4].any(1)
        flags['blend_only'] = altered[:, 6] & ~altered[:, 5] & ~altered[:, 7]
        bank.append(flags)
        label = (combined[:n] >= .5) == y[:, None]
        report[tag] = dict(correct={name: dict(zip(methods, label[scope].sum(0).tolist(), strict=True))
                                    for name, scope in regions.items()},
                           actions={name: measure(flag) for name, flag in flags.items()}, fits=fitting)
        np.savez_compressed(OUT/f'{tag}_aligned.npz', ids=ids, y=y, parent=parent, probability=combined, **flags)
        print(tag, report[tag]['correct']['all'], report[tag]['actions']['protected_only']['uncovered'], flush=True)
    repeated = {name: np.count_nonzero([b[name] for b in bank], axis=0) >= 2 for name in bank[0]}
    np.savez_compressed(OUT/'actions.npz', ids=ids, y=y, parent=parent, **repeated)
    results = {name: measure(flag) for name, flag in repeated.items()}
    REPORT.write_text(json.dumps(dict(reference=59199611,
        errors={key: int((mask & wrong).sum()) for key, mask in regions.items()}, splits=report, repeated=results,
        method='Train the same neural classifier with no auxiliary task or with reconstruction of entire hidden '
               'registration, charge, or berth blocks. Other booking members remain visible as they would at inference. '
               'Sham targets come from other bookings within observable coarse profile bins and do not use any labels. '
               'Protected optimization projects the shared reconstruction gradient onto the hyperplane perpendicular '
               'to the outcome gradient only when their dot product is negative. Independently assess the unprojected '
               'and protected variants using real and shuffled targets. Reserve whole later, query, and test bookings '
               'from outcome training and reconstruction training. The official incumbent is used for scoring only.'),
        indent=2) + '\n')
    print('repeated', {name: (r['all'], r['later'], r['uncovered'], r['test']) for name, r in results.items()}, flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['worker']:
        worker()
    else:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(1):
            run()
