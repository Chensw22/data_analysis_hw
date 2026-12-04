"""Compare query-attention-weighted support bias against uniform and booking-shuffled controls."""
import json
import os
from pathlib import Path
import subprocess
import sys

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.special import expit, logit, softmax
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from scored_context_incumbent import ART, load_crossed_region

STUDY = "tabicl_attention_bias_d04"
OUT, REPORT = ART / STUDY, ROOT / "reports" / STUDY
ARMS = ("attention", "uniform", "attention_booking_shuffle", "uniform_booking_shuffle")
RELEASE = "rank_first_tabicl_attention_support_bias"
PILOT = ("fold4", "fold0")


def log_odds_shifts(observed, expected, displaced):
    # Equal weights exactly recover the previous 0.5-event smoothing in 2048 rows.
    # Placebo can pair a negative residual with a nearly zero expected fraction.
    n = 2048
    bound = .5 / (n + 1)
    def smoothed(rate):
        return logit(np.clip((n * rate + .5) / (n + 1), bound, 1. - bound))
    return smoothed(observed) - smoothed(expected), smoothed(expected + displaced) - smoothed(expected)


def extract(path):
    with np.load(path) as data:
        q, k, stats = data["query_projection"], data["key_projection"], data["head_stats"]
        query, support = data["query"], data["support"]
        values = data["support_values"]
        assert q.shape[:3] == (4, 8, len(query)) and k.shape[:3] == (4, 8, len(support))
        assert len(support) == 2048 and np.array_equal(values[:, 0].astype(bool), values[:, 0])
        check = np.unique(np.linspace(0, len(query)-1, min(len(query), 11), dtype=int))
        # Independently restore native softmax weights in float64 from all 32 stored Q/K projections.
        w = softmax(q[:, :, check].astype(float) @ k.astype(float).swapaxes(-1, -2) / np.sqrt(k.shape[-1]), axis=-1)
        check_stats = w @ values
        np.testing.assert_allclose(stats[:, :, check, :3], check_stats, rtol=3e-5, atol=4e-6)
        np.testing.assert_allclose(stats[:, :, check, 3], 1. / np.sum(w*w, axis=-1), rtol=3e-5, atol=4e-5)
        # The expectation of each source column is linear in the normalized weights.
        rates = stats[:, :, :, :3].mean(axis=(0, 1), dtype=float)
        real, placebo = log_odds_shifts(*rates.T)
        flat_real, flat_placebo = log_odds_shifts(*values.mean(axis=0))
        out = np.column_stack((real, np.full(len(query), flat_real), placebo, np.full(len(query), flat_placebo)))
        info = dict(rows=len(query), heads=stats.shape[1], views=stats.shape[0], support=len(support),
                    max_head_output_error=float(data["reconstruction_error"].max()),
                    max_weight_sum_error=float(data["normalization_error"].max()),
                    max_classifier_probability_error=float(data["replay_error"]),
                    median_head_effective_rows=float(np.median(stats[:, :, :, 3])),
                    independently_rebuilt_query_rows=len(check),
                    shuffle_fraction_outside_domain=int(np.count_nonzero((rates[:,1]+rates[:,2]<0) |
                                                                         (rates[:,1]+rates[:,2]>1))))
    return query, out, info


def panels(tag, base, ids):
    k = "full" if tag == "full" else tag[-1]
    by_panel = {}
    with np.load(ART/"tabicl_row_representation_d03"/f"{tag}_geometry.npz") as g:
        query, assign = g["query"], g["assign"]
    for name in ("ordinary", "0", "1", "2", "3", "4", "5"):
        dest = OUT / f"{tag}_{name}.npz"
        if not dest.exists():
            subprocess.run([str(ROOT/".venv-tabpfn/bin/python"), "-Bu", str(Path(__file__).with_name("panel.py")),
                            k, name], check=True)
        active, offsets, by_panel[name] = extract(dest)
        if name == "ordinary":
            np.testing.assert_array_equal(active, query)
            ordinary = offsets
            regional = np.full_like(ordinary, np.nan)
        else:
            slots = assign == int(name)
            np.testing.assert_array_equal(active, query[slots])
            regional[slots] = offsets
    assert np.isfinite(regional).all()
    forecast = replay(base[query, None], expit(regional), expit(ordinary), .5, 1e-7)
    np.savez_compressed(OUT/f"{tag}_aligned.npz", query=query, ids=ids[query], base=base[query], arms=ARMS,
                        ordinary=ordinary, regional=regional, forecast=forecast)
    return query, forecast, ordinary, regional, by_panel


def comparisons(y, base, probability):
    return {name:comparison(y, base, probability[:, i]) for i, name in enumerate(ARMS)}


def qualified(summary):
    return summary["attention"]["net"] > max(0, *(summary[a]["net"] for a in ARMS[1:]))


def main():
    ids, y, base, known, late = load_crossed_region()
    n = len(y)
    all_p = np.full((n, len(ARMS)), np.nan)
    earlier = json.loads((ROOT/"reports/tabicl_support_prevalence_d04/results.json").read_text())
    report = dict(reference=59326492, folds={}, diagnostics={}, method=
                  "Subtract half the regional-minus-ordinary support prior bias in log odds. For each query "
                  "average the 4 native views x 8 native final sample-layer heads' normalized weights. "
                  "Use the training label frequency minus its booking-held 3-fold teacher expectation, "
                  "expressed as a log-odds difference. Controls are identical uniform support, and whole "
                  "booking residual shuffles among same-size groups under the original and uniform weights.",
                  extraction="TabICL 2.2.0 has no sklearn training-row attention API. Intercept its final "
                  "ICL encoder block and observe official projected Q/K/V after optional rotary embeddings "
                  "and before SDPA. Apply the native SSMax query scaling and 1/sqrt(head dimension). "
                  "Normalize each head across exactly 2048 training keys. Check native output on every "
                  "held row of every head, and independently reconstruct stored projections in NumPy on up "
                  "to 11 query rows per context. Encoder preprocessing changes columns and class codes only.",
                  predeclared_gate="Require aggregate net gain above champion, uniform bias and both "
                                   "booking-shuffle controls on the 4/0 pilot, with fold 4 nonnegative. "
                                   "Apply the same criteria to the five folds before freezing full test.")
    for tag in (*PILOT, "fold1", "fold2", "fold3", "full"):
        q, p, ordinary, regional, diagnostic = panels(tag, base, ids)
        report["diagnostics"][tag] = diagnostic
        if tag == "full":
            np.testing.assert_array_equal(q, np.arange(n, len(ids)))
            report["status"] = "frozen"
            report["changed_test"] = int(((base[q] >= .5) != (p[:, 0] >= .5)).sum())
            freeze(ids[q], base[q], expit(regional[:,0]), expit(ordinary[:,0]), p[:,0], report, version=RELEASE)
        else:
            fold_result = comparisons(y[q], base[q], p)
            for arm, original in (("uniform","centered"), ("uniform_booking_shuffle","shuffled")):
                control = earlier["folds"][tag[-1]][original]
                assert fold_result[arm]["net"] == control["net"]
                np.testing.assert_allclose(fold_result[arm]["after_log_loss"], control["after_log_loss"], atol=1e-12)
            all_p[q] = p
            used = np.isfinite(all_p[:,0])
            summary = comparisons(y[used], base[:n][used], all_p[used])
            report["folds"][tag], report["combined"] = fold_result, summary
            if tag == "fold3":
                np.testing.assert_array_equal(used, known)
            if tag in ("fold0", "fold3"):
                report["status"] = "continue" if (qualified(summary) and report["folds"]["fold4"]["attention"]["net"] >= 0) else "retired"
            else:
                report["status"] = "running"
            print(tag, {a:fold_result[a]["net"] for a in ARMS}, report["status"], flush=True)
        (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
        if report["status"] == "retired":
            break


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
