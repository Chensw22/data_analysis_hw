"""Score hypothetical labels by their effect on independent donor-booking predictions."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
from experiments.booking_density_insertion_d05.run import EPS
from experiments.local_receipt_geometry_d05.run import main
from scored_context_incumbent import ART

OUT = ART / "booking_witness_insertion_d05"
METHOD = """Split the distinct donor bookings in half. In one half fit a probability calibration on the leave-one-booking-out log ratio of eighth-neighbor radii from both transport classes. For either hypothesized query outcome insert it into that class. Compute the exact change in the sum of Bernoulli log losses on the OTHER half, including witnesses of either outcome, with the calibration fixed. Add the query's own class loss; average the energies after exchanging the two halves. A matched control shuffles witness outcomes in eight spatial clusters and predicted-risk quintiles, preserving the individual classifier, all neighborhoods and the query's class loss. The final readout's fit/calibration bookings are separate from both donor halves."""


def probability_model(x, y):
    mat = np.column_stack([np.ones(len(x)), x])

    def loss(b):
        score = mat @ b
        penalty = np.array([1.0, 2.0])
        return (np.logaddexp(0, score) - y * score).sum() + 0.5 * penalty @ (b * b), mat.T @ (
            expit(score) - y
        ) + penalty * b

    fit = minimize(loss, np.zeros(2), jac=True, method="L-BFGS-B")
    assert fit.success, fit.message
    return fit.x


def radii(cloud, query, labels=None):
    arrays = []
    for c, x in enumerate(cloud):
        # Self appears first only in its own class for a source booking.
        distances = cKDTree(x).query(query, k=9 if labels is not None else 8)[0]
        ix = np.full(len(query), 7) + (labels == c if labels is not None else 0)
        rows = np.arange(len(query))
        arrays.append(np.stack([distances[rows, ix - 1], distances[rows, ix]]))
    return np.stack(arrays)


def ratio(r):
    return np.log(r[0] + EPS) - np.log(r[1] + EPS)


def energy(z, y, source, witness, ask, seed):
    clouds = [z[source[y[source] == j]] for j in (0, 1)]
    base = radii(clouds, z[source], y[source])
    intercept, slope = probability_model(ratio(base[:, 1]), y[source])
    prev, original = radii(clouds, z[witness]).transpose(1, 0, 2)
    score = intercept + slope * ratio(original)
    old = np.logaddexp(0, score)
    cluster = KMeans(n_clusters=8, n_init=3, random_state=124).fit_predict(z[witness])
    strata = cluster * 5 + np.digitize(score, np.quantile(score, [0.2, 0.4, 0.6, 0.8]))
    fake = y[witness].copy()
    rng = np.random.default_rng(seed)
    for s in np.unique(strata):
        m = np.flatnonzero(strata == s)
        fake[m] = rng.permutation(fake[m])
    own = intercept + slope * ratio(radii(clouds, z[ask])[:, 1])
    losses = np.stack([np.logaddexp(0, own), np.logaddexp(0, -own)], axis=1)
    outputs = []
    for start in range(0, len(ask), 192):
        end = start + 192
        d = cdist(z[ask[start:end]], z[witness])
        both = []
        for label in (0, 1):
            new = np.maximum(prev[label], np.minimum(d, original[label]))
            diff = (1 - 2 * label) * slope * (np.log(new + EPS) - np.log(original[label] + EPS))
            residual = (np.logaddexp(0, score + diff) - old).sum(1)
            outcome = np.stack(
                [losses[start:end, label] + residual - diff @ truth for truth in (y[witness], fake)]
            )
            both.append(outcome)
        outputs.append(np.stack(both, axis=2))
    return np.concatenate(outputs, axis=1)


def measure(z, donors, y, ask):
    a, b = np.array_split(np.random.default_rng(481).permutation(donors), 2)
    return np.mean([energy(z, y, a, b, ask, 184), energy(z, y, b, a, ask, 381)], axis=0)


def verify():
    rng = np.random.default_rng(371)
    x = rng.normal(size=(200, 3))
    y = rng.integers(0, 2, len(x))
    source, witness, ask = np.split(np.arange(200), [110, 180])
    result = energy(x, y, source, witness, ask, 433)[0]
    clouds = [x[source[y[source] == c]] for c in (0, 1)]
    a, b = probability_model(ratio(radii(clouds, x[source], y[source])[:, 1]), y[source])
    s = a + b * ratio(radii(clouds, x[witness])[:, 1])
    native = a + b * ratio(radii(clouds, x[ask])[:, 1])

    def loss(eta):
        return (np.logaddexp(0, eta) - y[witness] * eta).sum()

    for j, i in enumerate(ask[:3]):
        for c in (0, 1):
            new = list(clouds)
            new[c] = np.vstack([new[c], x[i]])
            held = a + b * ratio(radii(new, x[witness])[:, 1])
            target = loss(held) - loss(s) + np.logaddexp(0, native[j]) - c * native[j]
            np.testing.assert_allclose(result[j, c], target, atol=1e-11)


if __name__ == "__main__":
    with threadpool_limits(1):
        verify()
        main(
            measure=measure,
            out=OUT,
            version="rank_first_witness_loss_insertion",
            method=METHOD,
            control="risk-matched witness outcomes",
        )
