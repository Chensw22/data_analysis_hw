"""Reconstruct the joint law of a transport label and a teacher vote from marginal moments."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from experiments.receipt_heterogeneity_d05.evaluate import odds, shared_delta
from experiments.view_disagreement_codes_d05.evaluate import raw, OUT, REPORT, evaluate
from kaggle_workflow import sha256

SIGNS = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])


def recover(margins):
    moments = 1 - 2 * margins
    raw = (1 + moments @ SIGNS.T) / 4
    sorted_mass = np.sort(raw, axis=-1)[..., ::-1]
    thresholds = (np.cumsum(sorted_mass, axis=-1) - 1) / np.arange(1, 5)
    count = (sorted_mass > thresholds).sum(-1)
    threshold = np.take_along_axis(thresholds, (count - 1)[..., None], axis=-1)
    p = np.maximum(raw - threshold, 0.0)
    np.testing.assert_allclose(p.sum(-1), 1, atol=1e-12)
    return p, raw


def check():
    rng = np.random.default_rng(674)
    truth = rng.dirichlet([0.6, 1.4, 2, 0.8], size=256)
    recovered, _ = recover((1 - truth @ SIGNS) / 2)
    np.testing.assert_allclose(recovered, truth, atol=1e-13)
    corners = np.eye(4)
    np.testing.assert_allclose(recover((1 - corners @ SIGNS) / 2)[0], corners)
    # A violating triple lies one face away from the tetrahedron.
    np.testing.assert_allclose(
        recover(np.array([[0.0, 0.0, 1.0]]))[0], [[1 / 3, 1 / 3, 1 / 3, 0]], atol=1e-12
    )


def decode(p, v):
    joint = p.reshape(*p.shape[:-1], 2, 2)
    yes = joint[..., 1, :].sum(-1)
    error = joint[..., 0, 1] + joint[..., 1, 0]
    side = np.where(v, 1 - error, error)
    base = (odds(yes) + odds(side)) / 2
    sel = np.take_along_axis(joint, v[None, :, None, None].astype(int), axis=-1)[..., 0]
    con = sel[..., 1] / sel.sum(-1)
    return base, odds(con)


def forecast(tag, ids, y, t, q):
    codes, j = raw(tag, ids, y, t, q)
    source = OUT / f"{tag}.npz"
    with np.load(source) as z, np.load(OUT / f"{tag}_moments.npz") as a:
        s = z["s"]
        v = z["teacher_vote"][len(s) :]
        for k, val in (("t", t), ("s", s), ("labels", y[s]), ("q", q), ("ids", ids[q])):
            np.testing.assert_array_equal(a[k], val)
        assert a["source"].item() == sha256(source) and a["protocol"].item() == sha256(
            REPORT / "moments_protocol.json"
        )
        extra = a["vote"].reshape(2, len(q), 2, 4)
        direct = a["direct"]
    sel = np.take_along_axis(j, codes[None, None, :, None, None], axis=-1)[..., 0]
    interpreted = sel[:, :, :, 1] / sel.sum(3)
    vote = np.take_along_axis(extra, codes[None, :, None, None], axis=-1)[..., 0]
    p_v = vote[:, :, 1] / vote.sum(2)
    p_y = interpreted[:, 0]
    p_e = np.where(v, 1 - interpreted[:, 1], interpreted[:, 1])
    reconstructed, unconstrained = recover(np.stack([p_y, p_v, p_e], axis=-1))
    np.testing.assert_allclose(direct.sum(-1), 1, atol=1e-6)
    models = [
        (len(s) * p + 0.25) / (len(s) + 1) for p in (reconstructed, direct / direct.sum(-1, keepdims=True))
    ]
    base, new = (np.stack(vals) for vals in zip(*(decode(p, v) for p in models), strict=True))
    delta = new - base
    orig = base.mean(0)
    out = expit(orig + np.concatenate([shared_delta(*delta)[None], delta]))
    log_score = np.zeros((2, len(q)))
    if tag != "full":
        target = (2 * y[q].astype(int) + v).astype(int)
        log_score = np.stack([np.log(p[:, np.arange(len(q)), target]) for p in models]).mean(0)
    return expit(orig), out, log_score, codes, (unconstrained, reconstructed, direct, expit(new), expit(base))


def main():
    check()
    diagnostics = {}

    def measured(tag, ids, y, t, q):
        result = forecast(tag, ids, y, t, q)
        unconstrained, projected = result[-1][:2]
        if tag != "full":
            diagnostics[tag] = dict(
                rows=len(q),
                infeasible=(unconstrained.min(-1) < 0).sum(1).tolist(),
                mean_adjustment=abs(projected - unconstrained).sum(-1).mean(1).tolist(),
            )
        return result

    evaluate(
        measured,
        "moments",
        ("shared", "reconstructed", "direct"),
        "moments_protocol.json",
        "_moments",
        "observed_outcome_vote_log_loss",
    )
    (REPORT / "moment_consistency.json").write_text(json.dumps(diagnostics, indent=2) + "\n")


if __name__ == "__main__":
    main()
