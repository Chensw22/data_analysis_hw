"""Condition both encodings on the disagreement pattern of honest teachers."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.receipt_heterogeneity_d05.evaluate import odds, shared_delta
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "view_disagreement_codes_d05"
REPORT = ROOT / "reports" / OUT.name


def raw(tag, ids, y, t, q):
    teachers = OUT / f"{tag}_teachers.npz"
    with np.load(teachers) as tc, np.load(OUT / f"{tag}.npz") as z:
        s = z["s"]
        pos = np.searchsorted(t, s)
        for a, b in (
            (s, t[pos]),
            (ids[s], z["support"]),
            (y[s], z["labels"]),
            (t, z["t"]),
            (q, z["q"]),
            (ids[q], z["ids"]),
            (ids[np.r_[t, q]], tc["ids"]),
            (y[t], tc["labels"]),
        ):
            np.testing.assert_array_equal(a, b)
        assert z["source"].item() == sha256(teachers) and z["protocol"].item() == sha256(
            REPORT / "protocol.json"
        )
        p = tc["prob"]
        assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
        keep = np.r_[pos, np.arange(len(t), len(t) + len(q))]
        v = p[:, keep] >= 0.5
        full = v[0]
        code = (v[0] != v[1]).astype(int) + 2 * (v[0] != v[2]).astype(int)
        np.testing.assert_array_equal(code[: len(s)], z["codes"][0])
        np.testing.assert_array_equal(code[len(s) :], z["query_code"])
        np.testing.assert_array_equal(full, z["teacher_vote"])
        for c in (0, 1):
            for a in (0, 1):
                sel = (y[s] == c) & (full[: len(s)] == a)
                np.testing.assert_array_equal(*np.sort(z["codes"][:, sel], axis=1))
        joint = z["joint"].reshape(2, 2, len(q), 2, 4)
    np.testing.assert_allclose(joint.sum((3, 4)), 1, atol=1e-6)
    # Relabel the error axis to an outcome axis using the observed full-teacher decision.
    bit = full[len(s) :]
    joint[:, 1] = np.where(bit[None, :, None, None], joint[:, 1, :, ::-1, :], joint[:, 1])
    return code[len(s) :], joint


def forecast(tag, ids, y, t, q):
    code, joint = raw(tag, ids, y, t, q)
    selected = np.take_along_axis(joint, code[None, None, :, None, None], axis=4)[..., 0]
    selected_mass = selected.sum(3)
    assert (selected_mass > 0).all()
    marginal = joint[:, :, :, 1].sum(3)
    conditional = selected[:, :, :, 1] / selected_mass
    diff = (odds(conditional) - odds(marginal)).swapaxes(0, 1)
    base = odds(marginal).mean(1)
    head = expit(base + np.concatenate([shared_delta(*diff)[None], diff]))
    return expit(base), head, np.log(selected_mass).mean(1), code, (marginal, conditional)


def evaluate(
    reader=forecast,
    kind="codes",
    methods=("shared", "outcome", "error"),
    protocol="protocol.json",
    suffix="",
    loss_name="observed_pattern_log_loss",
):
    ids, y, parent, known, late = load_booking_conformity()
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    old = np.full((2, len(y)), np.nan)
    proper = old.copy()
    codes = np.full(len(y), -1, int)
    native, held = (np.full((len(methods), 2, len(y)), np.nan) for _ in range(2))
    report = dict(reference=59376537, protocol=sha256(REPORT / protocol), folds={})
    for k in range(5):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        a, b, l, c, _ = reader(f"fold{k}", ids, y, t, q)
        old[:, q] = a
        native[:, :, q] = b
        held[:, :, q] = replay(parent[q], a, b, 0.25, 1e-7)
        codes[q] = c
        proper[:, q] = l
        report["folds"][str(k)] = comparison(y[q], parent[q], held[0, 0, q])
    np.testing.assert_array_equal(np.isfinite(held), np.broadcast_to(known, held.shape))
    for name, m in (
        ("overall", known),
        ("later", late),
        ("agreement", known & (codes == 0)),
        ("disagreement", known & (codes != 0)),
    ):
        report[name] = {
            meth: {
                arm: dict(
                    transfer=comparison(y[m], parent[: len(y)][m], held[i, j, m]),
                    native=comparison(y[m], old[j, m], native[i, j, m]),
                )
                for j, arm in enumerate(("real", "shuffled"))
            }
            for i, meth in enumerate(methods)
        }
    loss = -proper[:, known].mean(1)
    report[loss_name] = loss.tolist()
    a, b = [v["transfer"]["net"] for v in report["overall"][methods[0]].values()]
    report["full_fit"] = bool(
        a > max(0, b) and report["later"][methods[0]]["real"]["transfer"]["net"] >= 0 and loss[0] < loss[1]
    )
    if report["full_fit"] and (OUT / f"full{suffix}.npz").is_file():
        q = np.arange(len(y), len(ids))
        t = np.arange(len(y))
        prior, heads, *_ = reader("full", ids, y, t, q)
        p = parent[q]
        pred = replay(p, prior[0], heads[0, 0], 0.25, 1e-7)
        report["changed"] = int(((p >= 0.5) != (pred >= 0.5)).sum())
        freeze(
            ids[q],
            p,
            prior[0],
            heads[0, 0],
            pred,
            report,
            version=f"rank_first_view_disagreement_{kind}",
            weight=0.25,
        )
    (REPORT / f"{kind}_results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        kind,
        a,
        b,
        report["later"][methods[0]]["real"]["transfer"]["net"],
        loss,
        report["full_fit"],
        flush=True,
    )


if __name__ == "__main__":
    evaluate()
