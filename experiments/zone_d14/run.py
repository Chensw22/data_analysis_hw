"""A continuous Gaussian Markov exposure model for unbilled Earth residents.

Each occupied booking/side is one node, even if several passengers share that
cabin. Uneven differences in registration order and physical berth determine
the correlation between successive nodes. All development folds were reused.
"""

from pathlib import Path
import sys
import hashlib
import json
import resource

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy import sparse
from scipy.sparse.linalg import spsolve
from threadpoolctl import threadpool_limits
from experiments.challenge_d13.readout import setup
from experiments.receipt_index_directions_d05.run import FEES, get_rows
from online_iteration_d11 import odds

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/zone_d14"


def data():
    ids, group, y, current, matched, views, anchors, _ = setup()
    n = len(y)
    with np.load(ROOT / "artifacts/local_d14/reference.npz") as z:
        ref = z["primary"]
        for name, v in [("ids", ids), ("y", y), ("group", group), ("known", anchors["fold"][2])]:
            np.testing.assert_array_equal(z[name], v)
    np.testing.assert_allclose(current[n:], ref[n:], atol=1e-12, rtol=0)
    np.testing.assert_allclose(current[:n][matched], ref[:n][matched], atol=1e-12, rtol=0)
    ref[n:] = current[n:]
    return ids, group, y, matched, dict(fold=ref, alt=anchors["alt"][1]), views


def graph(ids, g, physical):
    x = pd.concat(
        [
            pd.read_csv(ROOT / f"data/official/{part}.csv").drop(columns="Transported", errors="ignore")
            for part in ("train", "test")
        ],
        ignore_index=True,
    )
    np.testing.assert_array_equal(x.PassengerId, ids)
    home = x.HomePlanet.fillna(x.HomePlanet.groupby(g).transform("first"))
    lane = x.Cabin.str[:1]
    star = x.Cabin.str[-1].eq("S").to_numpy(bool)
    cab = pd.to_numeric(x.Cabin.str.split("/").str[1]).to_numpy(float)
    paid = x[FEES].fillna(0.0).sum(axis=1).to_numpy() > 0
    asleep = x.CryoSleep.map({True: 1.0, False: 0.0}).fillna(0.5).to_numpy()
    size = np.bincount(g)[g]
    population = home.eq("Earth").to_numpy(bool) & lane.eq("G").to_numpy(bool)
    eligible = population & ~paid
    rows = np.flatnonzero(population)
    # A single node per booking, positioned by the median observed cabin
    # among its deck G members. Gaps are measured on both observed clocks.
    order, inverse = np.unique(g[rows], return_inverse=True)
    nr = len(order)
    node_pos = pd.Series(cab[rows]).groupby(inverse).median().to_numpy()
    node_side = pd.Series(star[rows]).groupby(inverse).first().to_numpy()
    parents = np.arange(nr)
    dist = np.full(nr, np.inf)
    pressure = np.zeros((nr, 4))
    for side in (False, True):
        chain = np.flatnonzero(node_side == side)
        parents[chain[1:]] = chain[:-1]
        step = np.maximum(np.diff(node_pos[chain]), 0.5)
        advance = np.diff(order[chain]).astype(float)
        phase = advance / np.mean(advance)
        spatial = step / np.mean(step)
        dist[chain[1:]] = (1.0 - physical) * phase + physical * spatial
        # Before/after differences quantify how tightly consecutive parties
        # were registered, conditional on progression down the cabin list.
        density = np.clip(np.log((phase + 0.1) / (spatial + 0.1)), -2.0, 2.0)
        for j, width in enumerate((4, 24)):
            avg = pd.Series(density).rolling(width, min_periods=1).mean().to_numpy()
            back = pd.Series(density[::-1]).rolling(width, min_periods=1).mean().to_numpy()
            pressure[chain[1:], 2 * j] = avg
            pressure[chain[:-1], 2 * j + 1] = back[::-1]
    row_node = np.zeros(len(g), int)
    row_node[rows] = inverse
    W = sparse.csr_matrix((np.ones(len(rows)), (rows, inverse)), shape=(len(g), nr))

    def precision(length):
        rho = np.exp(-dist / length)
        norm = 1 / np.sqrt(1.0 - rho**2)
        D = sparse.diags(norm) - sparse.csr_matrix((rho * norm, (np.arange(nr), parents)), shape=(nr, nr))
        return D.T @ D

    # Demographic fixed effects with a separate billing response for the
    # auxiliary paid group. No labels enter this design.
    age = x.Age.fillna(27.0).to_numpy()
    route = pd.get_dummies(x.Destination.fillna("?"), dtype=float).to_numpy()
    basis = np.exp(
        -0.5
        * ((age[:, None] - np.array([1, 7, 12, 17, 22, 29, 39, 57])) / np.array([3, 3, 3, 4, 5, 8, 12, 16]))
        ** 2
    )
    z = np.c_[route, basis, asleep, age <= 5, size == 1, np.log(size)]
    side = star.astype(float) - 0.5
    dem = np.c_[np.ones(len(g)), 0.75 * z, side, 0.24 * side[:, None] * z, 0.2 * (asleep[:, None] - 0.5) * z]
    bill = x[FEES].fillna(0.0).to_numpy()
    total = bill.sum(1)
    pay = np.c_[
        dem,
        0.45 * np.log1p(bill),
        bill / (total[:, None] + 1.0),
        0.4 * (bill > 0),
        0.5 * np.log1p(total),
        x[FEES].isna().to_numpy(),
    ]
    fixed = np.c_[dem * (~paid)[:, None], pay * paid[:, None]]
    shift = pressure[row_node]
    hydro = np.c_[0.17 * shift, 0.18 * side[:, None] * shift, 0.12 * shift * paid[:, None]]

    # Shared smooth latent trajectory and shorter departures from it.
    # The short term is distinct for payers and nonpayers.
    def build(aux, local):
        f = np.c_[fixed, hydro] if local else fixed
        design = [sparse.csr_matrix(f), 1.1 * W]
        prior = [sparse.eye(f.shape[1]), precision(130.0)]
        if local:
            design.append(0.32 * W.multiply((~paid)[:, None]))
            prior.append(precision(12.0))
        if aux:
            design.append(0.5 * W.multiply(paid[:, None]))
            prior.append(precision(60.0))
        return sparse.hstack(design, format="csr"), sparse.block_diag(prior, format="csc")

    models = {
        key: (build(aux, local), population if aux else eligible)
        for key, aux, local in [
            ("solo_field", False, True),
            ("shared_field", True, True),
            ("long_field", True, False),
        ]
    }
    return (
        models,
        eligible,
        dict(
            all=eligible,
            sleep=eligible & (asleep == 1),
            solo=eligible & (size == 1),
            party=eligible & (size > 1),
        ),
    )


def fit(x, prior, t, q, y):
    a = x[t]
    beta = np.zeros(a.shape[1])
    for _ in range(18):
        p = expit(a @ beta)
        grad = a.T @ (p - y[t]) + prior @ beta
        if max(abs(grad)) < 1e-7:
            break
        h = prior + a.T @ a.multiply((p * (1.0 - p))[:, None])
        beta -= spsolve(h.tocsc(), grad, permc_spec="COLAMD")
    assert np.linalg.norm(grad) < 1e-5
    return x[q] @ beta


def forecasts(s, physical=0.5, explore=False):
    ids, g, y, matched, bases, views = s
    models, eligible, gates = graph(ids, g, physical)
    print(
        "target train/test, party train/test",
        eligible[: len(y)].sum(),
        eligible[len(y) :].sum(),
        gates["party"][: len(y)].sum(),
        gates["party"][len(y) :].sum(),
        flush=True,
    )
    for name, ((x, prior), train) in models.items():
        if not explore and name == "solo_field":
            continue
        predicted = {k: np.full(len(ids), np.nan) for k in bases}
        for tag, (q, _) in views.items():
            t, expected = get_rows(tag)
            np.testing.assert_array_equal(q, expected)
            assert not np.intersect1d(g[t], g[q]).size
            prefix = "alt" if tag.startswith("alt") else "fold"
            a = t[train[t]]
            b = q[eligible[q]]
            predicted[prefix][b] = fit(x, prior, a, b, y)
        changes = {}
        for prefix, p in predicted.items():
            mask = eligible & np.isfinite(bases[prefix])
            if prefix == "alt":
                mask[len(y) :] = False
            np.testing.assert_array_equal(np.isfinite(p), mask)
            changes[prefix] = np.where(eligible, p - odds(bases[prefix]), 0.0)
            changes[prefix][~np.isfinite(bases[prefix])] = np.nan
        for label, gate in gates.items():
            for ratio in (0.25, 0.5, 0.75, 1.0):
                key = name + "_" + label + "_" + str(round(100 * ratio))
                if explore or key in SELECTED:
                    yield key, {p: z * gate * ratio for p, z in changes.items()}


def score(s, d):
    ids, g, y, matched, bases, views = s
    n = len(y)

    def compare(k, mask):
        a = odds(bases[k][:n][mask])
        b = a + d[k][:n][mask]
        before = (a >= 0) == y[mask]
        after = (b >= 0) == y[mask]
        sign = np.where(y[mask], -1.0, 1.0)
        gain = (np.logaddexp(0, sign * a) - np.logaddexp(0, sign * b)).sum()
        return (int((~before & after).sum()), int((before & ~after).sum()), round(float(gain), 3))

    stats = {k: compare(k, np.isfinite(b[:n])) for k, b in bases.items()}
    stats["fold4"] = compare("fold", matched)
    for prefix in bases:

        def foldscore(j):
            a, b, _ = compare(prefix, views[prefix + str(j)][0])
            return a - b

        stats[prefix + "_net"] = [foldscore(j) for j in range(5)]
        assert sum(stats[prefix + "_net"]) == stats[prefix][0] - stats[prefix][1]
    p = bases["fold"][n:]
    new = odds(p) + d["fold"][n:] >= 0
    stats["changes"] = int((new != (p >= 0.5)).sum())
    return stats, new


# Initial scan: 3 model structures x 3 groups x 4 mixing rates.
# We then explored 12 more cases restricted to multi-person bookings after
# observing that solo passengers were driving most harmful changes.
SELECTED = ("long_field_party_100", "shared_field_party_75")


def main():
    s = data()
    ids, g, y, matched, bases, views = s
    n = len(y)
    target = ids[n:]
    OUT.mkdir(exist_ok=True, parents=True)
    signatures = {
        json.loads(f.read_text()).get("file_sha256")
        for f in (ROOT / "reports").glob("*/online_attempts/*.json")
    }
    for src in (ROOT / "artifacts").glob("proposal_d14_*/submission.csv"):
        signatures.add(hashlib.sha256(src.read_bytes()).hexdigest())
    retained = {}
    for name, d in forecasts(s, explore="--scan" in sys.argv):
        r, p = score(s, d)
        print(name, r, flush=True)
        if name not in SELECTED:
            continue
        table = pd.DataFrame(dict(PassengerId=target, Transported=p))
        signature = hashlib.sha256(table.to_csv(index=False).encode()).hexdigest()
        if not all(r[k][0] > r[k][1] and r[k][2] > 0 for k in bases):
            continue
        if r["changes"] == 0:
            continue
        packet = dict(ids=target, delta=d["fold"][n:], fold=d["fold"][:n], alt=d["alt"][:n])
        assert packet["ids"].shape == packet["delta"].shape == (4277,)
        assert np.isfinite(packet["delta"]).all()
        for key in bases:
            np.testing.assert_array_equal(np.isfinite(packet[key]), np.isfinite(bases[key][:n]))
        assert not np.any(np.isin(g[:n], g[n:]))
        path = OUT / (name + ".npz")
        print(name, "sha", signature, "duplicate", signature in signatures, flush=True)
        if not path.exists():
            if signature in signatures:
                continue
            np.savez_compressed(path, **packet)
        with np.load(path) as z:
            for k, v in packet.items():
                np.testing.assert_array_equal(z[k], v)
            np.testing.assert_array_equal(expit(z["delta"]) + bases["fold"][n:] >= 1.0, p)
        signatures.add(signature)
        retained[name] = p
    if len(retained) == 2:
        print("between retained", np.sum(retained[SELECTED[0]] != retained[SELECTED[1]]), flush=True)
    if "--stress" in sys.argv:
        # Evaluate dependence on timing vs physical position. These checks
        # never replace the locked equal-weight release geometry.
        for physical in (0.25, 0.75):
            for name, d in forecasts(s, physical):
                r, p = score(s, d)
                print(physical, name, r, "diff from balanced", np.sum(p != retained[name]), flush=True)
    print("peak RSS MiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
