"""Measure the transported outcome models on identical solo passengers and score their transfer."""

import json
from pathlib import Path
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

OUT = ART / "solo_domain_transport_d05"
REPORT = ROOT / "reports" / OUT.name
VARIANTS = {
    "weights": ("", "protocol.json", "rank_first_solo_outcome_transport", ("shared", "conditional", "joint")),
    "condition": (
        "_condition",
        "conditioning_protocol.json",
        "rank_first_solo_domain_conditioning",
        ("shared", "controlled", "status_likelihood", "joint"),
    ),
    "context": (
        "_context",
        "context_protocol.json",
        "rank_first_solo_transported_context",
        ("cross_model", "context_shared", "conditional", "joint"),
    ),
}


def shifts(scores):
    base = scores[0]
    direct = odds(scores[[1, 3]]) - odds(base)
    joint = odds(scores[[2, 4]]) - odds(base)
    return base, np.stack([shared_delta(direct, joint), direct, joint])


def read(tag, kind, ids, y, t, q, size):
    suffix, protocol, *_ = VARIANTS[kind]
    with np.load(OUT / f"{tag}{suffix}.npz") as z:
        assert z["protocol"].item() == sha256(REPORT / protocol)
        ix = q[size[q] == 1]
        for key, val in (("active", ix), ("ids", ids[ix]), ("t", t), ("q", q), ("labels", y[t])):
            np.testing.assert_array_equal(z[key], val)
        diagnostics = {}
        if kind == "condition":
            status = z["statuses"]
            np.testing.assert_array_equal(status[0], size[t] == 1)
            for c in (0, 1):
                np.testing.assert_array_equal(
                    status[:, y[t] == c].sum(1), np.repeat(status[0, y[t] == c].sum(), 2)
                )
            base, direct, domain, joint = (z[s] for s in ("base", "controlled", "domain", "joint"))
            raw = joint.reshape(2, len(ix), 2, 2)
            np.testing.assert_allclose(raw.sum((2, 3)), 1)
            condition = raw[:, :, 1, 1] / raw[:, :, 1].sum(2)
            marginal = raw[:, :, :, 1].sum(2)
            a, b, c = (
                odds(direct) - odds(base),
                np.log(domain[:, 1] / domain[:, 0]),
                odds(condition) - odds(marginal),
            )
            move = np.stack([shared_delta(shared_delta(a, b), c), a, b, c])
        else:
            base, move = shifts(z["scores"])
            if kind == "context":
                source = OUT / f"{tag}.npz"
                assert z["source"].item() == sha256(source)
                supports = z["support"]
                for s in supports:
                    np.testing.assert_array_equal(np.sort(z["solo"]), s[size[s] == 1])
                    assert np.isin(s, t).all()
                with np.load(source) as w:
                    np.testing.assert_array_equal(z["ids"], w["ids"])
                    _, tree = shifts(w["scores"])
                move = np.concatenate([shared_delta(tree[0], move[0])[None], move])
                diagnostics["group_support_overlap_with_baseline"] = [
                    int(np.intersect1d(s[size[s] > 1], supports[0]).size) for s in supports
                ]
            else:
                weights = z["weights"]
                for c in (0, 1):
                    group = (y[t] == c) & (size[t] > 1)
                    solo = (y[t] == c) & (size[t] == 1)
                    mass = weights[:, group].sum(1)
                    np.testing.assert_allclose(mass, solo.sum())
                    diagnostics[f"group_effective_rows_class_{c}"] = (
                        mass**2 / (weights[:, group] ** 2).sum(1)
                    ).tolist()
                assert np.isfinite(z["ratios"]).all()
                for split in np.unique(z["inner"]):
                    a = z["inner"] == split
                    assert not np.intersect1d(ids[t[a]].astype("U4"), ids[t[~a]].astype("U4")).size
    new = expit(odds(base) + move)
    assert np.isfinite(new).all()
    return ix, base, new, diagnostics


def run(
    kind,
    *,
    reader=read,
    out=OUT,
    report_dir=REPORT,
    variant=None,
    required_positive=(),
    required_nonnegative=(),
):
    suffix, proto, version, methods = VARIANTS[kind] if variant is None else variant
    ids, y, parent, known, late = load_booking_conformity()
    _, g, count = np.unique(ids.astype("U4"), return_inverse=True, return_counts=True)
    size = count[g]
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    old = np.full(len(y), np.nan)
    new, held = (np.full((len(methods), 2, len(y)), np.nan) for _ in range(2))
    report = dict(reference=59376537, protocol=sha256(report_dir / proto), folds={}, diagnostics={})
    for k in range(5):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        ix, a, b, diagnostics = reader(f"fold{k}", kind, ids, y, t, q, size)
        old[ix], new[:, :, ix] = a, b
        held[:, :, q] = parent[q]
        held[:, :, ix] = replay(parent[ix], a, b, 0.25, 1e-7)
        report["folds"][str(k)] = comparison(y[q], parent[q], held[0, 0, q])
        report["diagnostics"][str(k)] = diagnostics
    active = known & (size[: len(y)] == 1)
    np.testing.assert_array_equal(np.isfinite(old), active)
    np.testing.assert_array_equal(np.isfinite(held), np.broadcast_to(known, held.shape))
    for phase, mask in (("overall", known), ("later", late), ("solo", active)):
        sel = mask & active
        report[phase] = {
            name: {
                arm: dict(
                    native_solo=comparison(y[sel], old[sel], new[i, j, sel]),
                    transfer=comparison(y[mask], parent[: len(y)][mask], held[i, j, mask]),
                )
                for j, arm in enumerate(("real", "permuted"))
            }
            for i, name in enumerate(methods)
        }
    m = methods[0]
    pos, null = [v["transfer"]["net"] for v in report["overall"][m].values()]
    native = report["overall"][m]["real"]["native_solo"]
    report["full_fit"] = (
        pos > max(0, null)
        and report["later"][m]["real"]["transfer"]["net"] >= 0
        and (native["net"] > 0 or native["after_log_loss"] < native["before_log_loss"])
    )
    for method in required_positive:
        gain, control = [v["transfer"]["net"] for v in report["overall"][method].values()]
        report["full_fit"] = report["full_fit"] and gain > max(0, control)
    for method in required_nonnegative:
        report["full_fit"] = report["full_fit"] and report["overall"][method]["real"]["transfer"]["net"] >= 0
    if report["full_fit"] and (out / f"full{suffix}.npz").is_file():
        q = np.arange(len(y), len(ids))
        ix, a, b, _ = reader("full", kind, ids, y, np.arange(len(y)), q, size)
        before = parent[q].copy()
        after = before.copy()
        qi = np.searchsorted(q, ix)
        before[qi], after[qi] = a, b[0, 0]
        pred = replay(parent[q], before, after, 0.25, 1e-7)
        assert ((pred[size[q] > 1] >= 0.5) == (parent[q][size[q] > 1] >= 0.5)).all()
        report.update(eligible_test=len(ix), test_changes=int(((pred >= 0.5) != (parent[q] >= 0.5)).sum()))
        freeze(ids[q], parent[q], before, after, pred, report, version=version, weight=0.25)
    (report_dir / f"{kind}_results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(kind, pos, null, report["full_fit"], flush=True)


if __name__ == "__main__":
    for kind in sys.argv[1:]:
        run(kind)
