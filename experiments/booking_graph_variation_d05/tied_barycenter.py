"""Compare fixed symmetric pools of the four tied public forecasts, with and without the graph."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.special import expit, xlogy
from experiments.booking_graph_variation_d05.anchor_sensitivity import (
    graph,
    exception,
    difficulty,
    receipt,
    comparison,
    replay,
    get_rows,
    odds,
    REPORT,
)
from experiments.causilo_regional_background_d04.run import freeze
from scored_context_incumbent import load_booking_conformity
from hashlib import sha256


def information_center(scores):
    lo = scores.min(0)
    hi = scores.max(0)
    width = hi - lo

    def entropy(p):
        return -xlogy(p, p) - xlogy(1 - p, 1 - p)

    # At the information-radius center the two extreme Bernoulli models have equal divergence.
    z = np.divide(entropy(lo) - entropy(hi), width, out=odds((lo + hi) / 2).copy(), where=width > 1e-8)
    center = expit(z)

    def divergence(p):
        return -entropy(p) - xlogy(p, center) - xlogy(1 - p, 1 - center)

    np.testing.assert_allclose(divergence(hi), divergence(lo), atol=2e-11)
    return center


def main():
    ids, y, anchor, known, late = load_booking_conformity()
    refs = [anchor]
    for loader in (exception, difficulty, receipt):
        i, l, s, k, last = loader()
        for a, b in ((i, ids), (l, y), (k, known), (last, late)):
            np.testing.assert_array_equal(a, b)
        refs.append(s)
    refs = np.stack(refs)
    ix = np.flatnonzero(np.isfinite(anchor))
    p = refs[:, ix]
    models = {"linear": p.mean(0), "odds": expit(odds(p).mean(0)), "minimax_kl": information_center(p)}
    baseline = np.full(len(ids), np.nan)
    native = np.full((2, len(ids)), np.nan)
    for tag in [*(f"fold{k}" for k in range(5)), "full"]:
        t, q = get_rows(tag)
        b, h = graph(tag, ids, y, t, q)
        baseline[q] = b[0]
        native[:, q] = h[0]
    held = ix < len(y)
    qtest = ix[~held]
    np.testing.assert_array_equal(qtest, np.arange(len(y), len(ids)))
    checks = [json.loads(f.read_text()) for f in (ROOT / "reports").glob("*/online_attempts/*.json")]
    scheduled = json.loads((REPORT / "morning_release.json").read_text())["csv_sha256"]

    def inspect(v):
        record = {}
        for k, m in (("overall", known), ("later", late)):
            q = np.flatnonzero(m)
            pos = np.searchsorted(ix, q)
            record[k] = comparison(y[q], anchor[q], v[pos])
        decision = (
            pd.DataFrame(dict(PassengerId=ids[qtest], Transported=v[~held] >= 0.5))
            .to_csv(index=False)
            .encode()
        )
        digest = sha256(decision).hexdigest()
        record.update(
            test_changed=int(((v[~held] >= 0.5) != (anchor[qtest] >= 0.5)).sum()),
            csv_sha256=digest,
            duplicate=[r.get("submission_ref") for r in checks if r.get("file_sha256") == digest],
            identical_to_scheduled=digest == scheduled,
        )
        return record

    result = dict(
        parents=["59376537", "59379002", "59382556", "59382812"],
        checked_receipts=len(checks),
        primary="Equal arithmetic probability mean of four verified public ties. Compare fixed log-odds mean and minimax Bernoulli KL. Compare each reference with its own graph and matched reallocated-conductance controls. Primary is chosen before looking at these pools' held outcomes.",
    )
    result["parent_results"] = {k: inspect(p[i]) for i, k in enumerate(result["parents"])}
    result["pools"] = {}
    for name, v in models.items():
        updated = replay(v, baseline[ix], native[:, ix], 0.25, 1e-7)
        result["pools"][name] = {
            k: inspect(val) for k, val in zip(("base", "graph", "sham"), (v, *updated), strict=True)
        }
    # Pooling alone must beat every constituent in held accuracy, and match the strongest later score.
    primary = result["pools"]["linear"]["base"]
    eligible = primary["overall"]["net"] > max(r["overall"]["net"] for r in result["parent_results"].values())
    eligible &= primary["later"]["net"] >= max(r["later"]["net"] for r in result["parent_results"].values())
    result["eligible_pool"] = bool(
        eligible and not primary["duplicate"] and not primary["identical_to_scheduled"]
    )
    if result["eligible_pool"]:
        v = models["linear"][~held]
        ref = anchor[qtest]
        restored = replay(ref, ref, v, 1, 1e-7)
        freeze(
            ids[qtest], ref, ref, v, restored, result, version="rank_first_tied_probability_pool", weight=1
        )
    (REPORT / "tied_barycenter.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        {
            name: [
                (p[k]["overall"]["net"], p[k]["test_changed"], p[k]["duplicate"]) for k in ("base", "graph")
            ]
            for name, p in result["pools"].items()
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
