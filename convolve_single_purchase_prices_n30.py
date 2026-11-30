"""Infer whether a mixed invoice is an additive bundle of single-service tickets at the same origin."""
import json
from time import monotonic

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import fftconvolve
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from four_tied_releases_n30 import data
from paired_view_interactions_n28 import matrices
from parity_receipt_conditioning_n30 import OUT as SPLITS

OUT = ART / 'nov30_convolve_single_purchase_prices'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/convolve_single_purchase_prices_n30.json'
BINS = 2048
WIDTH = 8


def bins(amount):
    return np.minimum(np.nan_to_num(amount, nan=0).astype(int) // WIDTH, BINS-1)


def pmf(values, back=None):
    # Retain tail support and finite likelihoods even for training-fold gaps.
    levels = np.arange(BINS)
    prior = 1 / (1 + levels / 100.)**2 if back is None else back
    prior = prior / prior.sum()
    mass = np.bincount(values, minlength=BINS) + (15 if back is None else 60) * prior
    return mass / mass.sum()


def smoothed(mass, width):
    result = gaussian_filter1d(mass, width, mode='reflect')
    return result / result.sum()


def price_evidence(amount, origin, bank, query):
    amounts = bins(amount)
    pos = amount > 0
    source = bank[np.isfinite(amount[bank]).all(1) & (pos[bank].sum(1) == 1)]
    assert not np.intersect1d(source, query).size
    glob = [pmf(amounts[source[pos[source, j]], j]) for j in range(5)]
    glob_pooled = pmf(amounts[source][pos[source]])
    # total likelihood, actual split likelihood conditional on total, existence of a
    # sharp single-ticket price at the whole bill, and expected prices / residuals.
    out = np.zeros((len(query), 16))
    code = (pos * (1 << np.arange(5))).sum(1)
    for planet in np.unique(origin[query]):
        rows = source[origin[source] == planet]
        pooled = pmf(amounts[rows][pos[rows]], glob_pooled)
        sharp, wide = smoothed(pooled, 1), smoothed(pooled, 8)
        menus = [pmf(amounts[rows[pos[rows, j]], j], glob[j]) for j in range(5)]
        spectra = [[smoothed(p, h) for p in menus] for h in (1, 8)]
        for pattern in np.unique(code[query[origin[query] == planet]]):
            where = np.flatnonzero((origin[query] == planet) & (code[query] == pattern))
            items = np.flatnonzero((pattern & (1 << np.arange(5))) != 0)
            assert len(items) >= 2
            values = amounts[query[where]][:, items]
            total = values.sum(1)
            scores = []
            for i, dist in enumerate([spectra[0], spectra[1], [sharp]*5, [wide]*5]):
                law = np.ones(1)
                for j in items:
                    law = fftconvolve(law, dist[j])
                law = law.clip(1e-27)
                assert np.isclose(law.sum(), 1)
                ln_total = np.log(law[total])
                ln_items = sum(np.log(dist[j][values[:, a]]) for a, j in enumerate(items))
                scores.append((ln_total, ln_items-ln_total))
                if i == 0:
                    # E[item | the observed total] in the fitted menu mixture. This is a
                    # posterior conditional average, independent of the actual item breakdown.
                    expectations = np.zeros_like(values, dtype=float)
                    for a, j in enumerate(items):
                        others = np.ones(1)
                        for h in items[items != j]:
                            others = fftconvolve(others, dist[h])
                        moment = fftconvolve(dist[j] * np.arange(BINS), others)
                        mean = (moment[total] / law[total]).clip(0, BINS-1)
                        expectations[:, a] = mean
                        out[where, 6+j] = np.log1p(mean)
                        out[where, 11+j] = np.log1p(values[:, a]) - np.log1p(mean)
                    np.testing.assert_allclose(expectations.sum(1), total, rtol=2.e-5, atol=.002)
            (st, sa), (wt, wa), (pt, pa), (pw, pwa) = scores
            # Price-peak evidence against a smoothed price table at the same facility;
            # retain an origin-only comparator and a one-ticket budget spike control.
            out[where, 0] = st-wt
            out[where, 1] = sa-wa
            out[where, 2] = st-pt
            out[where, 3] = sa-pa
            out[where, 4] = (sa-wa)-(pa-pwa)
            clipped = np.minimum(total, BINS-1)
            out[where, 5] = np.log(sharp[clipped]/wide[clipped])
    assert np.isfinite(out).all()
    return out, len(source)


def fit(x, amount, origins, bank, y, t, q):
    merged = np.r_[t, q]
    z, source = price_evidence(amount, origins, bank, merged)
    # All outcome fitting records are mixed-family consumers and cannot enter
    # the single-facility price library, including those within the outer train fold.
    direct = x[merged]
    designs = (direct, np.c_[direct, z[:, [0, 5]]], np.c_[direct, z[:, :6]],
               np.c_[direct, z[:, 6:]], np.c_[direct, z])
    raw = [tree().fit(d[:len(t)], y[t]).predict(d[len(t):], raw_score=True) for d in designs]
    return np.column_stack(raw), z[len(t):], source


def rules(z, parent, conf, eligible):
    direction = np.where(parent, -1., 1.)[:, None]
    raw, total, conditional, allocation, full = (z * direction).T
    agree = (conditional > 0) & (allocation > 0) & (full > 0)
    return {k: v & eligible for k, v in dict(raw=raw>0, total=total>0, conditional=conditional>0,
        allocation=allocation>0, full=full>0, combined=agree,
        crossing=agree & (raw<=0), beyond_total=agree & (total<=0),
        isolated=agree & (raw<=0) & (total<=0),
        incremental=agree & (full-raw>conf) & (conditional-total>conf)).items()}


def run():
    start = monotonic()
    f, y, _, ids, _, conf, base, masks, _, same = data()
    n = len(y)
    idx = pd.Index(ids)
    groups = f.PassengerId.str[:4].to_numpy()
    x = np.column_stack(matrices(f))
    amount = f[FEES].to_numpy()
    positive = amount > 0
    mixed = positive[:, [1, 2]].any(1) & positive[:, [0, 3, 4]].any(1)
    origins = f.HomePlanet.fillna('?').to_numpy(str)
    b = base['random']
    eligible = mixed & ~b & same['random'] & same['ordered'] & (b==base['ordered'])
    wrong = b[:n] != y
    with np.load(ART/'nov30_broad_repair_frontier/aligned.npz') as p:
        for k, v in [('ids', ids), ('y', y), ('b', b)]:
            np.testing.assert_array_equal(p[k], v)
        scope = p['scope']
        frontier = scope & ~p['any'] & eligible
    zones = dict(all=eligible, scope512=scope & eligible, untouched183=frontier)
    for planet in ('Earth','Mars','Europa','?'):
        zones[planet] = eligible & (origins==planet)
        zones['untouched_'+planet] = frontier & (origins==planet)
    def summarize(flag):
        row = {}
        for k, mask in zones.items():
            gain = count(flag[:n], mask[:n] & masks['random']['all'], wrong)
            row[k] = dict(**gain, test=int((flag[n:] & mask[n:]).sum()))
        row['later'] = count(flag[:n], masks['random']['new_orders'], wrong)
        return row
    inventory = {k:dict(rows=int(z[:n].sum()), errors=int((z[:n]&wrong).sum()),
                        test=int(z[n:].sum())) for k,z in zones.items()}
    assert [inventory[k]['errors'] for k in ('untouched183','untouched_Earth','untouched_Mars')] == [183,108,52]
    OUT.mkdir(exist_ok=True)
    votes, results, log_scores = {}, {}, {}
    for tag in ('random', 'ordered', 'extra'):
        scores = np.zeros((len(ids), 5))
        evidence = np.full((len(ids), 16), np.nan)
        support = []
        for k in range(8):
            with np.load(SPLITS / f'{tag}_{k}.npz') as packet:
                t = packet['t']
                q = idx.get_indexer(packet['ids'])
                np.testing.assert_array_equal(packet['labels'], y[t])
            assert (q>=0).all() and not np.isin(groups[t],groups[q]).any()
            np.testing.assert_array_equal(np.sort(np.r_[t,q[q<n]]),np.arange(n))
            train, query = t[mixed[t]], q[mixed[q]]
            path = OUT/f'{tag}_{k}.npz'
            if not path.exists():
                v, e, s = fit(x, amount, origins, t, y, train, query)
                np.savez_compressed(path, ids=ids[query], t=t, y=y[t], mixed_train=train,
                                    scores=v, evidence=e, sources=s)
            with np.load(path) as packet:
                for key,val in [('ids',ids[query]),('t',t),('y',y[t]),('mixed_train',train)]:
                    np.testing.assert_array_equal(packet[key],val)
                assert np.isnan(evidence[query]).all()
                scores[query] = packet['scores']
                evidence[query] = packet['evidence']
                support.append(int(packet['sources']))
        assert np.isfinite(evidence[mixed]).all()
        votes[tag] = rules(scores,b,conf,eligible)
        results[tag] = {k:summarize(v) for k,v in votes[tag].items()}
        log_scores[tag] = dict(source_single_service_by_fold=support)
        for key,z in dict(all=mixed[:n], Earth=mixed[:n]&(origins[:n]=='Earth'),
                          Mars=mixed[:n]&(origins[:n]=='Mars')).items():
            log_scores[tag][key] = dict(sharp_vs_broad_total_logscore=float(evidence[:n][z,0].mean()),
                sharp_vs_broad_given_total_logscore=float(evidence[:n][z,1].mean()),
                transport_accuracy=((scores[:n][z]>0)==y[z,None]).mean(0).tolist())
        print(tag,results[tag]['isolated']['all'],results[tag]['isolated']['untouched183'],flush=True)
    jointly = {}
    for k in votes['random']:
        ballot = np.stack([v[k] for v in votes.values()])
        for m in (2,3):
            jointly[f'{m}_{k}'] = ballot.sum(0)>=m
    results['replicated'] = {k:summarize(v) for k,v in jointly.items()}
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,**jointly)
    REPORT.write_text(json.dumps(dict(inventory=inventory, scores=log_scores,results=results,
        method='For each observed mixed-service basket build a normalized additive price distribution by '
        'FFT convolution of empirical single-service payments from outside its held booking. Estimate '
        'facility- and origin-specific sharp/narrow or smooth/wide prices with nested pooled priors. The '
        'conditional price score removes the probability of the total. Conditional first moments allocate '
        'the fixed total across services; compare predicted and unexpected portions with the actual allocation. '
        'The control models see the exact same raw fields, then add total-price information only. Outcome '
        'models train on mixed receipts, entirely disjoint from the single-purchase price library. Amounts '
        'are represented on an 8-unit grid with a final overflow bin. Missing fees do not enter any basket '
        'total. Accuracy model order is raw, total, conditional price, conditional allocation, all. The '
        '183 known errors and correct regional peers use only the baseline mask and origin for routing.',
        elapsed_seconds=monotonic()-start),indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):
        run()
