"""Cross-fit a Fisher-weighted nuisance projection of local directional donor votes."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.directional_donor_balance_d05.run import balanced, spacing, states
from experiments.directional_vote_permutation_d05.run import data
from experiments.receipt_cross_partials_d05.run import fit
from experiments.independent_booking_partition_d05.assess import assess
from experiments.receipt_heterogeneity_d05.evaluate import odds
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "orthogonal_donor_votes_d05"
REPORT = ROOT / "reports" / OUT.name
METHODS = ("orthogonal", "direct", "unit", "scaled")


def standardize(z, fit):
    return (z - z[fit].mean(0)) / z[fit].std(0).clip(0.15)


def nuisance(rad, offset, eta, state, disc):
    raw = np.column_stack([eta, offset, np.log(np.maximum(rad, 1e-6))])
    low, high = np.quantile(raw[disc], [0.01, 0.99], axis=0)
    raw = np.clip(raw, low, high)
    thresholds = np.quantile(raw[disc], [0.2, 0.5, 0.8], axis=0)
    curves = [raw, *[np.maximum(raw - v, 0) for v in thresholds]]
    s = (state[:, None] == np.unique(state[disc])[None, :]).astype(float)
    return np.column_stack([np.ones(len(raw)), standardize(np.column_stack(curves), disc), s])


def run(tag, ids, y, state):
    t, q, z, donor, cal, fitrows, _, eta, source = data(tag, ids, y)
    positions = np.r_[cal, fitrows, q]
    a = np.arange(len(cal))
    b = np.arange(len(cal), len(cal) + len(fitrows))
    end = np.arange(len(a) + len(b), len(positions))
    rad, offset = spacing(z, donor, y, positions)
    v, _, _ = balanced(z, donor, positions, y, eta)
    teacher = eta[positions]
    target = np.zeros(len(positions))
    target[: len(a) + len(b)] = y[np.r_[cal, fitrows]]
    assert len(np.unique(ids[np.r_[donor, cal, fitrows]].astype("U4"))) == len(donor) + len(cal) + len(
        fitrows
    )
    arms = []
    baseline = []
    for disc, est in ((a, b), (b, a)):
        c = nuisance(rad, offset, teacher, state[positions], disc)
        beta = fit(c[disc], teacher[disc], target[disc])
        prior = teacher + c @ beta
        fisher = expit(prior[disc]) * expit(-prior[disc])
        gram = (c[disc].T * fisher) @ c[disc] + np.eye(c.shape[1])
        baseline.append(expit(prior[end]))
        byform = []
        for form in v:
            byarm = []
            for raw in form:
                vote = standardize(np.column_stack([raw, raw * (2 * expit(teacher) - 1)[:, None]]), disc)
                projection = np.linalg.solve(gram, (c[disc].T * fisher) @ vote[disc])
                residual = vote - c @ projection
                # The residual-weighted design satisfies the ridge normal equations on its fitting bank.
                np.testing.assert_allclose(
                    (c[disc].T * fisher) @ residual[disc], projection, atol=1e-8, rtol=1e-8
                )
                predict = []
                for design in (residual, vote):
                    coef = fit(design[est], prior[est], target[est], intercept=False)
                    predict.append(expit(prior[end] + design[end] @ coef))
                byarm.append(predict)
            byform.append(byarm)
        arms.append(byform)
    tmp = OUT / f"{tag}.tmp.npz"
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        ids=ids[q],
        labels=y[t],
        donor=donor,
        cal=cal,
        fit=fitrows,
        source=source,
        protocol=sha256(REPORT / "protocol.json"),
        base=baseline,
        p=arms,
    )
    tmp.replace(OUT / f"{tag}.npz")
    print(tag, len(q), flush=True)


def read(tag, ids, y, t, q):
    a, b, _, donor, cal, fitrows, _, _, source = data(tag, ids, y)
    np.testing.assert_array_equal(a, t)
    np.testing.assert_array_equal(b, q)
    with np.load(OUT / f"{tag}.npz") as z:
        for k, v in (
            ("t", t),
            ("q", q),
            ("ids", ids[q]),
            ("labels", y[t]),
            ("donor", donor),
            ("cal", cal),
            ("fit", fitrows),
            ("source", source),
        ):
            np.testing.assert_array_equal(z[k], v)
        assert z["protocol"].item() == sha256(REPORT / "protocol.json")
        p = z["p"]
        before = expit(odds(z["base"]).mean(0))
    assert p.shape == (2, 2, 2, 2, len(q)) and ((p > 0) & (p < 1)).all()
    logits = odds(p).mean(0)
    combined = logits.mean(0).swapaxes(0, 1)
    return np.broadcast_to(before, (4, len(q))), expit(np.concatenate([combined, logits[:, :, 0]]))


if __name__ == "__main__":
    ids, y, *_ = load_booking_conformity()
    state = states(ids)
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        for tag in sys.argv[1:]:
            if tag == "report":
                assess(OUT, REPORT, read, METHODS, "rank_first_orthogonal_donor_votes")
            else:
                run(tag, ids, y, state)
