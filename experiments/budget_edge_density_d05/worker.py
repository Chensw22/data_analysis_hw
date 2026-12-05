"""Reconstruct a conditional budget distribution from pairwise bin odds on a connected graph."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from catboost import CatBoostClassifier
from experiments.catboost_single_missing_d03.run import SETTINGS, CATEGORIES, FEES
from experiments.lightpfn_d02.run import load_manifest
from kaggle_workflow import sha256

ART = ROOT / "artifacts"
OUT = ART / "budget_edge_density_d05"
REPORT = ROOT / "reports" / OUT.name
BINS = 32
BITS = 5


def graph():
    low = []
    bits = []
    for j in range(BITS):
        low.extend(i for i in range(BINS) if not i & (1 << j))
        bits.extend([j] * (BINS // 2))
    low = np.asarray(low)
    bits = np.asarray(bits)
    high = low + (1 << bits)
    incidence = np.eye(BINS)[high] - np.eye(BINS)[low]
    inv = np.linalg.pinv(incidence)
    assert np.linalg.matrix_rank(incidence) == BINS - 1
    values = np.random.default_rng(31).normal(size=(20, BINS))
    np.testing.assert_allclose((values @ incidence.T) @ inv.T, values - values.mean(1)[:, None], atol=1e-12)
    return bits, low, high, incidence, inv


def rows(allocation=False):
    x, y, g, ids = load_manifest()
    charges = x[FEES].to_numpy(float)
    sums = np.sum(charges, axis=1)
    valid = np.isfinite(sums) & (sums > 0)
    denominator = np.broadcast_to(sums[:, None], charges.shape)
    variable = sums
    if allocation:
        personal = charges[:, [0, 3, 4]].sum(1)
        retail = charges[:, [1, 2]].sum(1)
        valid &= (personal > 0) & (retail > 0)
        variable = np.divide(personal, sums, out=np.zeros_like(sums), where=valid)
        denominator = np.column_stack([personal, retail, retail, personal, personal])
    shares = np.divide(charges, denominator, out=np.zeros_like(charges), where=valid[:, None])
    reg = x.drop(columns=[*FEES, "TotalPaid"]).copy()
    for c in CATEGORIES:
        reg[c] = reg[c].fillna("__MISSING__").astype(str)
    for j, c in enumerate(FEES):
        reg["Share" + c] = shares[:, j]
        reg["Used" + c] = (charges[:, j] > 0).astype(int)
    if allocation:
        reg["ReceiptTotal"] = sums
    return reg, y, g, ids, variable, valid, (charges > 0).sum(1)


def edge_table(x, bits, low):
    features = x.copy()
    features["HiddenBit"] = bits
    features["LowerBand"] = low
    features["UpperBand"] = low + (1 << bits)
    for j in range(BITS):
        features[f"BandBit{j}"] = np.where(j == bits, -1, (low >> j) & 1)
    return features


def clf(table, labels):
    model = CatBoostClassifier(**SETTINGS)
    model.fit(table, labels, cat_features=[c for c in table if c in CATEGORIES])
    return model


def learn(x, y, t, bands):
    bits = np.tile(np.arange(BITS), len(t))
    band = np.repeat(bands, BITS)
    low = band & ~(1 << bits)
    assert np.all((low == band) | ((low + (1 << bits)) == band))
    tab = edge_table(x.iloc[np.repeat(t, BITS)], bits, low)
    tab["CandidateOutcome"] = np.repeat(y[t], BITS)
    return clf(tab, (band >> bits) & 1)


def density(model, x, q):
    bits, low, _, inc, inv = graph()
    ln = np.empty((2, len(q), BINS))
    error = np.empty((2, len(q)))
    for start in range(0, len(q), 96):
        batch = q[start : start + 96]
        inds = np.repeat(batch, len(bits))
        xx = edge_table(x.iloc[inds], np.tile(bits, len(batch)), np.tile(low, len(batch)))
        for c in (0, 1):
            xx["CandidateOutcome"] = c
            v = model.predict(xx, prediction_type="RawFormulaVal", thread_count=2).reshape(len(batch), -1)
            z = v @ inv.T
            ln[c, start : start + len(batch)] = z - logsumexp(z, axis=1)[:, None]
            error[c, start : start + len(batch)] = np.sqrt(np.mean((v - z @ inc.T) ** 2, axis=1))
    np.testing.assert_allclose(np.exp(ln).sum(2), 1, atol=1e-12)
    return ln, error


def run(tag, allocation=False):
    protocol = REPORT / ("allocation_protocol.json" if allocation else "protocol.json")
    x, y, groups, ids, total, valid, count = rows(allocation)
    with np.load(ART / "tabicl_hierarchical_regions_d04" / f"{tag}_geometry.npz") as z:
        t, q = z["train"], z["q"]
        np.testing.assert_array_equal(z["ids"], ids[q])
    assert not np.intersect1d(groups[t], groups[q]).size
    active_t = t[valid[t]]
    ix = q[valid[q]]
    edges = np.quantile(total[active_t], np.arange(1, BINS) / BINS)
    band = np.searchsorted(edges, total, side="right")
    assert (np.bincount(band[active_t], minlength=BINS) > 0).all()
    suffix = "_allocation" if allocation else ""
    dest = OUT / f"{tag}{suffix}.npz"
    if dest.exists():
        with np.load(dest) as z:
            assert z["protocol"].item() == sha256(protocol)
            np.testing.assert_array_equal(z["ids"], ids[ix])
            np.testing.assert_array_equal(z["cuts"], edges)
        return
    actual = band[active_t]
    fake = actual.copy()
    rng = np.random.default_rng(2731)
    cells = pd.DataFrame(
        dict(outcome=y[active_t], home=x.HomePlanet.to_numpy()[active_t], count=count[active_t])
    )
    if allocation:
        gross = x.ReceiptTotal.to_numpy()[active_t]
        cells["total_quartile"] = np.searchsorted(np.quantile(gross, [0.25, 0.5, 0.75]), gross)
    for indices in cells.groupby(list(cells), sort=True).indices.values():
        fake[indices] = rng.permutation(actual[indices])
    base = clf(x.iloc[active_t], y[active_t]).predict_proba(x.iloc[ix])[:, 1]
    direct = []
    mass = []
    residual = []
    for v in (actual, fake):
        mod = clf(x.iloc[active_t].assign(BudgetBand=v), y[active_t])
        direct.append(mod.predict_proba(x.iloc[ix].assign(BudgetBand=band[ix]))[:, 1])
        model = learn(x, y, active_t, v)
        scores, cycle = density(model, x, ix)
        mass.append(scores)
        residual.append(cycle)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        s=active_t,
        active=ix,
        ids=ids[ix],
        labels=y[active_t],
        cuts=edges,
        training_band=[actual, fake],
        band=band[ix],
        base=base,
        direct=direct,
        logmass=mass,
        cycle=residual,
        protocol=sha256(protocol),
    )
    tmp.replace(dest)
    print(tag, len(ix), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for tag in (s for s in sys.argv[1:] if s != "--allocation"):
        run(tag, allocation="--allocation" in sys.argv)
