"""Replay frozen angular and donor-vote methods on a separately trained split and reference."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from sklearn.metrics import adjusted_rand_score, log_loss
from threadpoolctl import threadpool_limits
from experiments.angular_booking_depth_d05.run import measure
from experiments.booking_conformity_ranks_d04.run import representatives, spacing, rank_features, readout
from experiments.directional_donor_balance_d05.run import balanced
from experiments.receipt_heterogeneity_d05.evaluate import odds
from experiments.replicated_exclusion_d05.run import states
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.causilo_full_control_d03.run import comparison
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "independent_booking_partition_d05"
REPORT = ROOT / "reports" / OUT.name


def run(k, ids, y, g, state):
    source = OUT / f"fold{k}.npz"
    dest = OUT / f"fold{k}_readouts.npz"
    if dest.exists():
        with np.load(dest) as z:
            assert z["source"].item() == sha256(source)
        return
    with np.load(source) as z:
        t, q, s = z["t"], z["q"], z["anchor"]
        np.testing.assert_array_equal(z["ids"], ids[q])
        np.testing.assert_array_equal(z["labels"], y[t])
        np.testing.assert_array_equal(z["anchor_labels"], y[s])
        assert not np.isin(g[t], g[q]).any() and np.isin(s, t).all()
        np.testing.assert_array_equal(np.union1d(t, q), np.arange(len(y)))
        eta = np.empty(len(y))
        eta[t], eta[q] = odds(z["train_p"]), odds(z["tree"])
        coords = np.empty((len(y), z["coordinates"].shape[1]))
        coords[np.r_[t, q]] = z["coordinates"]
        prior = expit((odds(z["tree"]) + odds(z["regional"])) / 2)
        assert z["protocol"].item() == sha256(REPORT / "protocol.json")
        assert np.isin(z["regional_support"], t).all()
    rng = np.random.default_rng(441)
    donor = representatives(s, g, rng)
    rest = t[~np.isin(g[t], g[s])]
    cal, fit = np.array_split(rng.permutation(representatives(rest, g, rng)), 2)
    roster = np.r_[donor, cal, fit]
    assert np.unique(g[roster]).size == len(roster)
    ask = np.r_[cal, fit, q]
    radius, offset = spacing(coords, donor, y, ask)
    angular = measure(coords, donor, y, ask)
    vote, _, _ = balanced(coords, donor, ask, y, eta)
    c = np.arange(len(cal))
    f = np.arange(len(cal), len(cal) + len(fit))
    end = np.arange(len(cal) + len(fit), len(ask))
    saved = []
    for h, s in ((c, f), (f, c)):
        ix = np.r_[s, end]

        def ranks(v):
            return rank_features(v[h], v[ix], y[ask[h]], state[ask[h]], state[ask[ix]])

        base = ranks(radius)

        def infer(mat):
            return readout(mat, offset[ix], y[ask[s]], len(s))

        native = infer(base)
        angle = [infer(np.c_[base, ranks(v)[:, 1:]]) for v in angular]
        weights = np.array([[infer(np.c_[base, x[ix]]) for x in a] for a in vote])
        saved.append(np.stack([native, *angle, *expit(odds(weights).mean(0))]))
    p = expit(odds(np.stack(saved)).mean(0))
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        ids=ids[q],
        q=q,
        labels=y[q],
        t=t,
        donor=donor,
        cal=cal,
        fit=fit,
        source=sha256(source),
        p=p,
        parent=prior,
    )
    tmp.replace(dest)
    print(f"evaluated fold {k}", flush=True)


def report(ids, y, known):
    pp = np.full((5, len(y)), np.nan)
    parent = np.full(len(y), np.nan)
    raw = np.full((3, len(y)), np.nan)
    assigned = np.full(len(y), -1)
    per = {}
    for k in range(5):
        src = OUT / f"fold{k}.npz"
        target = OUT / f"fold{k}_readouts.npz"
        with np.load(src) as a, np.load(target) as z:
            q = z["q"]
            assert not np.isfinite(parent[q]).any()
            np.testing.assert_array_equal(z["ids"], ids[q])
            np.testing.assert_array_equal(z["labels"], y[q])
            assert z["source"].item() == sha256(src)
            pp[:, q] = z["p"]
            parent[q] = z["parent"]
            assigned[q] = k
            raw[:, q] = [a["ordinary"], a["regional"], a["tree"]]
            per[k] = dict(rows=len(q), pca_variance=float(a["variance"]))
    assert np.isfinite(pp).all() and np.isfinite(parent).all()
    held = replay(parent, pp[0], pp[1:], 0.25, 1e-7)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        original = z["folds"][0, : len(y)]
    result = dict(
        protocol=sha256(REPORT / "protocol.json"),
        folds=per,
        adjusted_rand_to_original=float(adjusted_rand_score(original, assigned)),
        reference="Equal log-odds blend of regional four-view TabICL and full native CatBoost, each trained within the new outer fold.",
    )
    for label, m in (
        ("all", np.ones(len(y), bool)),
        ("previously_evaluated", known),
        ("previously_excluded", ~known),
    ):
        result[label] = dict(
            base_models={
                name: dict(
                    correct=int(((v[m] >= 0.5) == y[m]).sum()),
                    log_loss=float(log_loss(y[m], v[m])),
                    rows=int(m.sum()),
                )
                for name, v in zip(("ordinary", "regional", "tree", "blend"), [*raw, parent], strict=True)
            },
            readouts={
                name: dict(
                    native=comparison(y[m], pp[0, m], pp[i + 1, m]),
                    transfer=comparison(y[m], parent[m], held[i, m]),
                )
                for i, name in enumerate(("angular", "angular_reflected", "balanced", "balanced_shuffled"))
            },
        )
    (REPORT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["all"]["base_models"])
    print({k: (v["native"]["net"], v["transfer"]["net"]) for k, v in result["all"]["readouts"].items()})


if __name__ == "__main__":
    ids, y, _, known, _ = load_booking_conformity()
    g = ids.astype("U4")
    with threadpool_limits(1):
        state = states(ids)
        for arg in sys.argv[1:]:
            if arg == "report":
                report(ids, y, known)
            else:
                run(int(arg), ids, y, g, state)
