"""Model joint outcomes with a booking latent state and separate cabin latent states."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'artifacts/dec02_nested_booking_cabin_outcomes'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/fit_nested_booking_cabin_outcomes_d02.json'
TAGS = ('reserved-raw-80971', 'booking_contiguous', 'berth_contiguous')
MODES = ('independent', 'booking_likelihood', 'true_marginal', 'shuffled_likelihood', 'nested_likelihood')


def packing(group, cabin):
    """Use an individual cabin for a missing record and preserve complete booking components."""
    orders, inverse, counts = np.unique(group, return_inverse=True, return_counts=True)
    members = np.empty((len(orders), counts.max()), dtype=int)
    membership = np.zeros_like(members)
    placebo = np.zeros_like(members)
    active = np.arange(members.shape[1]) < counts[:, None]
    order_by_booking = np.argsort(inverse, kind='stable')
    rows = np.split(order_by_booking, counts.cumsum()[:-1])
    rng = np.random.default_rng(42791)
    for j, selected in enumerate(rows):
        _, zones = np.unique(cabin[selected], return_inverse=True)
        members[j] = selected[0]
        members[j, :len(selected)] = selected
        membership[j, :len(selected)] = zones
        placebo[j, :len(selected)] = rng.permutation(zones)
        np.testing.assert_array_equal(np.sort(placebo[j, active[j]]), np.sort(membership[j, active[j]]))
    np.testing.assert_array_equal(np.sort(members[active]), np.arange(len(group)))
    return members, active, membership, placebo


def parameterized_likelihood(logits, book_log, cabin_log, membership, active, y):
    import torch
    from torch.nn import functional as F

    observed = y[:, :, None, None]
    item_log = observed * F.logsigmoid(logits) + (1. - observed) * F.logsigmoid(-logits)
    cabin_joint = torch.einsum('bmc,bmjk->bcjk', membership, item_log)
    totals = torch.logsumexp(cabin_joint + cabin_log[:, :, None, :], dim=3).sum(1)
    full = torch.logsumexp(totals + book_log, dim=1)
    cabin_weight = torch.einsum('bmc,bck->bmk', membership, cabin_log.exp())
    conditional = logits.sigmoid() * cabin_weight[:, :, None, :] * book_log.exp()[:, None, :, None]
    return full, conditional.sum(dim=(2, 3)) * active


def worker():
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(OUT/'design.npz') as z:
        ids, y, group, reserved, folds, raw, groups, live, actual, shuffled = [z[k] for k in
            ('ids', 'y', 'group', 'reserved', 'folds', 'raw', 'members', 'active', 'actual', 'shuffled')]
    n = len(y)
    labels = torch.tensor(np.r_[y, np.zeros(len(ids) - n)], dtype=torch.float32)
    active = torch.tensor(live)
    view = [F.one_hot(torch.tensor(value), num_classes=groups.shape[1]).float() * active[:, :, None]
            for value in (actual, shuffled)]
    poles = torch.tensor([-1., 1.])
    strength = 1.6

    class Outcome(nn.Module):
        def __init__(self):
            super().__init__()
            self.shared = nn.Sequential(nn.Linear(raw.shape[1], 48), nn.LayerNorm(48), nn.SiLU(), nn.Linear(48, 28), nn.SiLU())
            self.own = nn.Linear(28, 1)
            self.book = nn.Linear(28, 2)
            self.cabin = nn.Linear(28, 2)
            self.susceptibility = nn.Linear(28, 2)

        def forward(self, x, mask, partition, y, mode):
            h = self.shared(x)
            unary = self.own(h).squeeze(2)
            if mode == 0:
                return unary
            bag_size = mask.sum(1)
            book_mean = (h * mask[:, :, None]).sum(1) / bag_size[:, None]
            count = partition.sum(1)
            cabin_mean = torch.einsum('bmc,bmf->bcf', partition, h) / count.clamp_min(1.)[:, :, None]
            local_size = (partition * count[:, None]).sum(2)
            shift = strength * (self.susceptibility(h) - 2.).sigmoid()
            book_move = (shift[:, :, 0] * (bag_size[:, None] > 1))[:, :, None, None] * poles[None, None, :, None]
            cabin_move = (shift[:, :, 1] * (local_size > 1))[:, :, None, None] * poles[None, None, None, :]
            conditional = unary[:, :, None, None] + book_move + cabin_move * (mode >= 2)
            return parameterized_likelihood(conditional, self.book(book_mean).log_softmax(1),
                                            self.cabin(cabin_mean).log_softmax(2), partition, mask, y)

    for j, (tag, fold) in enumerate(zip(TAGS, folds, strict=True)):
        probability = np.full((len(ids), len(MODES)), np.nan)
        details = []
        for k in range(5):
            train = np.flatnonzero(~reserved[groups[:, 0]] & (fold[groups[:, 0]] != k))
            query = np.flatnonzero(fold[groups[:, 0]] == k)
            t, q = groups[train][live[train]], groups[query][live[query]]
            assert not reserved[t].any() and not np.isin(group[t], group[q]).any()
            np.testing.assert_array_equal(np.sort(q), np.flatnonzero(fold == k))
            np.testing.assert_array_equal(np.sort(t), np.flatnonzero(~reserved & (fold != k)))
            x = torch.tensor(((raw - raw[t].mean(0)) / raw[t].std(0).clip(.15)).clip(-6, 6), dtype=torch.float32)
            seed = 36901 + 23 * j + k
            diagnostics = {}
            for mode, name in enumerate(MODES):
                torch.manual_seed(seed)
                rnd = np.random.default_rng(seed)
                model = Outcome()
                opt = torch.optim.AdamW(model.parameters(), lr=.0017, weight_decay=.028)
                assigned = view[int(mode == 3)]
                snapshots = []
                likelihood = []
                for epoch in range(26):
                    for batch in np.array_split(rnd.permutation(train), int(np.ceil(len(train)/140))):
                        rows = groups[batch]
                        truth = labels[rows]
                        fit = model(x[rows], active[batch], assigned[batch], truth, mode)
                        mask = active[batch]
                        if mode == 0:
                            loss = F.binary_cross_entropy_with_logits(fit[mask], truth[mask])
                        elif mode == 2:
                            loss = F.binary_cross_entropy(fit[1][mask].clamp(.00001, .99999), truth[mask])
                        else:
                            loss = -fit[0].sum()/mask.sum()
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                    if epoch in (15, 20, 25):
                        with torch.no_grad():
                            batches = []
                            # The inference call does not condition on any passenger labels.
                            for query_batch in np.array_split(query, int(np.ceil(len(query)/512))):
                                rows = groups[query_batch]
                                empty = torch.zeros(rows.shape)
                                value = model(x[rows], active[query_batch], assigned[query_batch], empty, mode)
                                predicted = value.sigmoid() if mode == 0 else value[1]
                                batches.append(predicted[active[query_batch]].numpy())
                            snapshots.append(np.concatenate(batches))
                        likelihood.append(float(loss.detach().item()))
                probability[q, mode] = np.mean(snapshots, axis=0)
                diagnostics[name] = likelihood
            details.append(dict(fold=k, training_bookings=len(train), training_rows=len(t),
                                evaluation_bookings=len(query), evaluation_rows=len(q), batch_loss_at_snapshots=diagnostics))
        assert np.isfinite(probability).all()
        np.savez_compressed(OUT/f'{tag}.npz', ids=ids, y=y, fold=fold, probability=probability, details=json.dumps(details))
        print('fitted',tag,flush=True)


def run():
    import pandas as pd

    from age_hazard_evidence_n29 import FEES, count
    from paired_view_interactions_n28 import matrices
    from rebuild_reserved_order_models_d02 import OUT as CLEAN
    from route_archived_corrections_on_later_bookings_d02 import OUT as HISTORY
    from scored_missing_receipts_d01 import load

    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT/'data/raw'/f'{name}.csv', usecols=lambda c: c != 'Name')
                       for name in ('train','test')], ignore_index=True)
    np.testing.assert_array_equal(ids, frame.PassengerId)
    np.testing.assert_array_equal(y, frame.Transported.iloc[:n])
    with np.load(CLEAN/'design.npz') as z:
        for key, value in [('ids', ids), ('y', y)]:
            np.testing.assert_array_equal(z[key], value)
        group, reserved, folds = [z[k] for k in ('group','reserved','folds')]
    assert reserved[n:].all() and reserved[np.flatnonzero(later)].all()
    cabin = frame.Cabin.fillna(frame.PassengerId)
    cabin_group_count = pd.Series(group).groupby(cabin).nunique()
    assert cabin_group_count.max() == 1
    encoded = pd.factorize(cabin)[0]
    members, active, actual, sham = packing(group, encoded)
    cabin_count = pd.DataFrame(dict(cabin=encoded, group=group)).groupby('group').cabin.transform('nunique').to_numpy()
    size = np.bincount(group)[group]
    split_shared = (cabin_count > 1) & (cabin_count < size)
    multi = size > 1
    with_true_cabinmate = cabin.map(cabin.value_counts()).gt(1).to_numpy()
    self_views = matrices(frame.drop(columns='Transported'))
    cues = frame[FEES].gt(0).to_numpy()
    signals = np.column_stack((frame.CryoSleep.eq(True), frame.Age.lt(13), cues, np.log1p(frame[FEES].fillna(0))/6))
    peer = pd.DataFrame(signals).groupby(encoded).transform('sum').to_numpy() - signals
    peer /= np.maximum(1, np.bincount(encoded)[encoded]-1)[:, None]
    raw = np.column_stack((*self_views, peer))
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'design.npz', ids=ids, y=y, group=group, reserved=reserved, folds=folds, raw=raw,
                        members=members, active=active, actual=actual, shuffled=sham)
    subprocess.run([str(ROOT/'.venv-neural/bin/python'), __file__, 'worker'], check=True)

    with np.load(HISTORY/'actions.npz') as z:
        for key, value in [('ids', ids), ('y', y), ('parent', parent)]:
            np.testing.assert_array_equal(z[key], value)
        uncovered = ~z['full'].any(1)
    wrong = y != parent[:n]
    masks = dict(known=known, later=later, common=known & common[:n], persistent=known & persistent[:n],
                 uncovered=known & persistent[:n] & uncovered[:n], solo=known & ~multi[:n], multi=known & multi[:n],
                 split_shared=known & split_shared[:n], actual_cabinmate=known & with_true_cabinmate[:n])
    masks['uncovered_multi'] = masks['uncovered'] & multi[:n]
    assert (masks['uncovered'] & wrong).sum() == 482

    def measure(action):
        return {name: count(action[:n], mask, wrong) for name, mask in masks.items()} | {'test': int(action[n:].sum())}

    results, choices = {}, []
    names = MODES + ('clean_tree','blend_nested','blend_shuffled')
    for tag, fold in zip(TAGS, folds, strict=True):
        with np.load(OUT/f'{tag}.npz') as z, np.load(CLEAN/f'{tag}.npz') as baseline:
            np.testing.assert_array_equal(z['ids'], ids)
            np.testing.assert_array_equal(z['y'], y)
            np.testing.assert_array_equal(z['fold'], fold)
            np.testing.assert_array_equal(baseline['fold'], fold)
            p, detail, tree = z['probability'], json.loads(str(z['details'])), baseline['probability'][:,1]
        joined = np.column_stack((p, tree, .65*tree + .35*p[:,4], .65*tree + .35*p[:,3]))
        votes = (joined >= .5) != parent[:, None]
        options = dict(zip(names, votes.T, strict=True))
        options['nested_only'] = votes[:,4] & ~votes[:,:4].any(1)
        options['blend_only'] = votes[:,6] & ~votes[:,5] & ~votes[:,7]
        choices.append(options)
        results[tag] = dict(correct={key: dict(zip(names, ((joined[:n][mask] >= .5)==y[mask,None]).sum(0).tolist(), strict=True))
                                      for key,mask in masks.items()}, actions={key: measure(flag) for key, flag in options.items()}, fitting=detail)
        np.savez_compressed(OUT/f'{tag}_aligned.npz', ids=ids, y=y, parent=parent, probabilities=joined, **options)
        print(tag, results[tag]['correct']['known'], results[tag]['actions']['nested_only']['uncovered'], flush=True)
    repeated = {key: np.count_nonzero([choice[key] for choice in choices], axis=0)>=2 for key in choices[0]}
    np.savez_compressed(OUT/'actions.npz', ids=ids, y=y, parent=parent, **repeated)
    report = dict(reference=59199611, bookings=len(members), maximum_booking=int(active.sum(1).max()),
                  cabins_linking_bookings=int((cabin_group_count>1).sum()), bookings_with_partial_shared_cabin=len(np.unique(group[split_shared])),
                  passengers_in_partial_shared_cabin_bookings=int(split_shared.sum()),
                  errors={key: int((mask & wrong).sum()) for key, mask in masks.items()}, splits=results,
                  repeated={key: measure(flag) for key,flag in repeated.items()},
                  method='Train a classifier on fully observed early booking outcomes and exactly sum out latent booking '
                         'and within-booking cabin variables. Label independence, a booking-only state, marginal-only '
                         'training with the same architecture, and shuffled cabins with the same sizes are controls. '
                         'The classifier sees the same observed passenger, booking and cabin covariates across arms. '
                         'Inference integrates the latent probabilities without conditioning on any passenger outcome. '
                         'Actual shared-cabin records never join different booking IDs. Later and evaluation orders are '
                         'excluded from all supervised fits. The scored incumbent is used only to measure changes.')
    REPORT.write_text(json.dumps(report, indent=2) + '\n')
    print('repeated', {k:(a['known'],a['later'],a['uncovered'],a['test']) for k,a in report['repeated'].items()}, flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['worker']:
        worker()
    else:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(1):
            run()
