"""Estimate service budgets without booking partners, then test the other passengers' budget shortfall."""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from four_tied_releases_n30 import data
from paired_view_interactions_n28 import matrices
from parity_receipt_conditioning_n30 import OUT as SPLITS

OUT = ART / 'nov30_learned_party_budget_balance'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/learned_party_budget_balance_n30.json'


def regressor(objective):
    return lgb.LGBMRegressor(objective=objective, n_estimators=90, num_leaves=12,
                             min_child_samples=45, learning_rate=.065, reg_lambda=4,
                             verbosity=-1, n_jobs=1, force_col_wise=True)


def expectations(context, charges, t, pred):
    mu = np.empty((len(pred), 5))
    for j in range(5):
        available = t[np.isfinite(charges[t, j])]
        value = charges[available, j]
        cap = np.quantile(value, .995)
        model = regressor('poisson').fit(context[available], np.minimum(value, cap))
        mu[:, j] = model.predict(context[pred]).clip(.001)
    return mu


def balance(charges, mu, groups):
    # A missing service contributes neither money nor an expected charge to the observed group total.
    # Its expected allocation can still be forecast from other members through their budget deviations.
    known = np.isfinite(charges)
    actual = np.nan_to_num(charges)
    def group_sum(a):
        out = np.zeros((groups.max()+1, a.shape[1]))
        np.add.at(out, groups, a)
        return out[groups]
    others = group_sum(actual) - actual
    expected = group_sum(mu * known) - mu * known
    count_other = group_sum(known) - known
    peer_rate = np.log((others + 60) / (expected + 60))
    own_deviation = np.where(known, np.log((actual + 60) / (mu + 60)), 0)
    # Pool and reallocate each paid service in proportion to its out-of-booking budget estimate.
    # A fixed $60 pseudocount stabilises the ratio on small predicted budgets.
    total_mu = (expected + mu * known).clip(.001)
    reallocated = (others + actual) * mu * known / total_mu
    assert np.allclose(group_sum(reallocated), group_sum(actual))
    transfer = np.where(known, np.log((reallocated + 60) / (actual + 60)), 0)
    # These receipt-reconstruction fields intentionally exclude all current-passenger charges.
    peer_only = np.c_[np.log1p(count_other), np.log1p(others), np.log1p(expected), peer_rate]
    peer_observed = np.c_[np.log1p(count_other), np.log1p(others)]
    balance_x = np.c_[peer_rate, np.log1p(reallocated), transfer, peer_rate * own_deviation]
    return peer_only, peer_observed, balance_x


def fit(context, bills, charges, g, group_codes, y, t, q):
    assert not np.isin(g[t], g[q]).any()
    # Entire bookings are assigned to an inner partition so a person's own receipt and every
    # partner receipt are withheld together when fitting their expected service budgets.
    rng = np.random.default_rng(20771)
    left = np.isin(g[t], rng.permutation(np.unique(g[t]))[::2])
    mu = np.zeros_like(charges)
    for held in (left, ~left):
        a, h = t[~held], t[held]
        assert not np.isin(g[a], g[h]).any()
        estimate = expectations(context, charges, a, np.r_[h, q])
        mu[h] = estimate[:len(h)]
        mu[q] += .5 * estimate[len(h):]
    chosen = np.r_[t, q]
    # The Kaggle roster splits independent bookings; every used booking is present in full.
    np.testing.assert_array_equal(np.sort(chosen), np.flatnonzero(np.isin(g, g[chosen])))
    assert (mu[chosen] > 0).all()
    peer, observed, features = balance(charges[chosen], mu[chosen], group_codes[chosen])
    raw = np.c_[context[chosen], bills[chosen], np.log1p(mu[chosen])]
    designs = (raw, np.c_[raw, observed], np.c_[raw, features], np.c_[raw, observed, features])
    a = np.arange(len(t))
    h = np.arange(len(t), len(chosen))
    out = [tree().fit(x[a], y[t]).predict(x[h], raw_score=True) for x in designs]
    # Independently evaluate whether the other members predict a person's bill amounts.
    # The reconstruction fits do not receive that person's actual bill or their transport outcome.
    target = np.log1p(charges[chosen])
    control = np.c_[context[chosen], np.log1p(mu[chosen])]
    recon = np.full((len(q), 5, 2), np.nan)
    for j in range(5):
        available = a[np.isfinite(target[a, j])]
        for i, x in enumerate((control, np.c_[control, peer])):
            recon[:, j, i] = regressor('regression').fit(x[available], target[available, j]).predict(x[h])
    return np.column_stack(out), recon


def rules(v, b, conf, eligible):
    # Demand explicit support over the no-partner control when attributing an edit to peers.
    signed = v * np.where(b, -1., 1.)[:, None]
    own, raw_peer, balance, full = signed.T
    agree = (balance > 0) & (full > 0)
    return {k: eligible & mask for k, mask in dict(
        own=own > 0, ordinary_peer=raw_peer > 0, balance=balance > 0, full=full > 0,
        cross_control=agree & (own <= 0),
        budget_only=agree & (own <= 0) & (raw_peer <= 0),
        increment=agree & (balance-own > conf) & (full-raw_peer > conf),
        both_peer_views=agree & (raw_peer > 0) & (own <= 0),
    ).items()}


def run():
    f, y, _, ids, _, conf, base, masks, solo, same = data()
    n = len(y)
    g = f.PassengerId.str[:4].to_numpy()
    code = pd.factorize(g)[0]
    index = pd.Index(ids)
    reg, bills, berth, party = matrices(f)
    # Both controls know booking size, passenger slot and cabin occupancy. Neither uses peer charges.
    context = np.c_[reg, berth, party[:, :2]]
    charges = f[FEES].to_numpy()
    target = np.log1p(charges)
    b = base['random']
    wrong = y != b[:n]
    available = same['random'] & same['ordered'] & (b == base['ordered']) & ~solo
    with np.load(ART/'nov30_broad_repair_frontier/aligned.npz') as p:
        for key, val in [('ids', ids), ('y', y), ('b', b)]:
            np.testing.assert_array_equal(p[key], val)
        scope = p['scope']
        untouched = scope & ~p['any']
    assert (scope[:n] & wrong).sum() == 512 and (untouched[:n] & wrong).sum() == 483
    domains = dict(all=masks['random']['all'], fresh=masks['random']['new_orders'], scope512=scope[:n],
                   scope483=untouched[:n], from_transport=b[:n] & masks['random']['all'],
                   to_transport=~b[:n] & masks['random']['all'])
    def summary(flag):
        row = {s: count(flag[:n], mask, wrong) for s, mask in domains.items()}
        row.update(test=int(flag[n:].sum()), test512=int((flag & scope)[n:].sum()),
                   test483=int((flag & untouched)[n:].sum()), test_to_transport=int((flag & ~b)[n:].sum()))
        return row
    OUT.mkdir(exist_ok=True)
    votes, results, fit_scores = {}, {}, {}
    for tag in ('random', 'ordered', 'extra'):
        scores = np.full((len(ids), 4), np.nan)
        recon = np.full((len(ids), 5, 2), np.nan)
        for k in range(8):
            with np.load(SPLITS / f'{tag}_{k}.npz') as packet:
                t = packet['t']
                q = index.get_indexer(packet['ids'])
                np.testing.assert_array_equal(packet['labels'], y[t])
            assert (q >= 0).all() and np.isnan(scores[q]).all() and not np.isin(g[t], g[q]).any()
            np.testing.assert_array_equal(np.sort(np.r_[t, q[q<n]]), np.arange(n))
            path = OUT / f'{tag}_{k}.npz'
            if not path.exists():
                vals, rr = fit(context, bills, charges, g, code, y, t, q)
                np.savez_compressed(path, ids=ids[q], t=t, y=y[t], scores=vals, reconstruction=rr)
            with np.load(path) as packet:
                for key, val in [('ids', ids[q]), ('t', t), ('y', y[t])]:
                    np.testing.assert_array_equal(packet[key], val)
                scores[q], recon[q] = packet['scores'], packet['reconstruction']
        assert np.isfinite(scores).all() and np.isfinite(recon).all()
        votes[tag] = rules(scores, b, conf, available)
        results[tag] = {k: summary(v) for k, v in votes[tag].items()}
        use = ~solo[:n]
        errors = target[:n, :, None] - recon[:n]
        pooled_error = np.nanmean(np.square(errors[use]), axis=(0,1))
        fit_scores[tag] = dict(log_charge_rmse=np.sqrt(pooled_error).tolist(),
                               log_charge_rmse_by_service=np.sqrt(np.nanmean(errors[use]**2, axis=0)).tolist(),
                               multi_transport_accuracy=((scores[:n][use] > 0) == y[use, None]).mean(0).tolist())
        print(tag, results[tag]['budget_only'], fit_scores[tag]['log_charge_rmse'], flush=True)
    replicated = {}
    for k in votes['random']:
        ball = np.stack([v[k] for v in votes.values()])
        for threshold in (2, 3):
            replicated[f'{threshold}_{k}'] = ball.sum(0) >= threshold
    results['replicated'] = {k: summary(v) for k, v in replicated.items()}
    np.savez_compressed(OUT/'aligned.npz', ids=ids, y=y, **replicated)
    report = dict(method='Use individual registration, location, age/sleep and booking size to estimate five expected '
                  'bills with Poisson boosted regression. Inner-held-booking predictions supply expected amounts to '
                  'every outer training booking. Reallocate each actually observed service total proportional to estimated '
                  'budgets, compare individual and peer under/overspends, and predict outcomes alongside explicit '
                  'individual-only and actual-peer-total controls. Separately regress individual log charges on other '
                  'members’ observed and expected spending without seeing that person’s receipts. Ignore missing '
                  'service amounts in group totals and reconstruction losses. Three outer booking partitions include '
                  'all training and testing passengers; updates are eligible on four-way-agree multi-person bookings.',
                  individual_model_order=['self','ordinary_peer','adjusted_budget','both_peer_views'],
                  receipt_rmse_order=['self','with_peers'], services=FEES, diagnostics=fit_scores, results=results)
    REPORT.write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
