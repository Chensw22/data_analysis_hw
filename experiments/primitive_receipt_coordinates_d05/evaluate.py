"""Compare exactly reversible views against a common whole-bill factorization."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from experiments.budget_edge_density_d05.evaluate import evaluate
from experiments.receipt_heterogeneity_d05.evaluate import odds, shared_delta
from experiments.causilo_full_control_d03.run import comparison
from scored_context_incumbent import ART
from kaggle_workflow import sha256

OUT = ART / "primitive_receipt_coordinates_d05"
REPORT = ROOT / "reports" / OUT.name


def read(tag, kind, data, ids, y, t, q):
    s = t[data[2][t]]
    ix = q[data[2][q]]
    values = []
    diag = {}
    for family in ("tree", "context"):
        context = (
            s if family == "tree" else np.sort(np.random.default_rng(334).choice(s, 2048, replace=False))
        )
        with np.load(OUT / f"{tag}_{family}.npz") as z:
            for k, v in (
                ("s", context),
                ("t", t),
                ("q", q),
                ("context", ids[context]),
                ("ids", ids[ix]),
                ("active", ix),
                ("labels", y[context]),
            ):
                np.testing.assert_array_equal(z[k], v)
            assert z["protocol"].item() == sha256(REPORT / "protocol.json")
            p = dict(zip(z["names"].tolist(), z["p"], strict=True))
        values.append(p)
        if tag != "full":
            diag[family + "_global_vs_raw"] = comparison(y[ix], p["raw"], p["global"])
            diag[family + "_partitions"] = {
                k: comparison(y[ix], p["global"], v) for k, v in p.items() if k.startswith("pair")
            }
    true = "pair_12"
    null = "pair_01"
    tree, ctx = values
    base = (odds(tree["global"]) + odds(ctx["global"])) / 2
    dt, dc = (np.stack([odds(p[k]) - odds(p["global"]) for k in (true, null)]) for p in values)
    moves = np.stack([shared_delta(dt, dc), dt, dc])
    forecasts = expit(base + moves)
    proper = np.log(np.stack([1 - forecasts[0], forecasts[0]], axis=1))
    return ix, np.tile(expit(base), (2, 1)), forecasts, proper, diag


if __name__ == "__main__":
    evaluate(
        "primitive",
        read,
        OUT,
        REPORT,
        "protocol.json",
        ("two_models", "tree", "context"),
        "rank_first_primitive_basket_coordinates",
        "_context",
        outcome_comparison=True,
        paid=True,
    )
