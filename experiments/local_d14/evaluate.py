"""Historical replay and paired evaluation for local December 14 candidates."""

from pathlib import Path
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.antithetic_feature_signs_d11.run import WEIGHT, sources
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.challenge_d13.readout import setup
from experiments.receipt_index_directions_d05.run import get_rows
from kaggle_workflow import sha256
from online_iteration_d11 import odds, replay
from scored_neighborhood_incumbent import adjustments

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts"
OUT = ART / "local_d14"
REPORT = ROOT / "reports/local_d14"
SEEDS = (614, 8614, 14614, 20614)
MODELS = {
    "censor": "bills_d14/censor_pay",
    "retail": "bills_d14/retail_both",
    "party": "manifest_d14/signed_0_zero_half",
    "share": "manifest_d14/spend_2_pay",
    "local": "support_d14/level_local_joint",
    "donor": "local_d14/registration",
    "hidden": "local_d14/hidden",
}
# Compare the two receipt corrections together, then add companions with
# no positive charges (disjoint population). Also try the full local refit.
RECIPES = {k: (k,) for k in MODELS} | {
    "bills": ("censor", "retail"),
    "complement": ("censor", "retail", "party"),
    "party_both": ("party", "share"),
    "stack": ("censor", "retail", "party", "local"),
    "pooled": ("censor5", "retail5"),
    "pooled_censor": ("censor5",),
    "pooled_party": ("censor5", "retail5", "party"),
}


def reference(s, check_only=False):
    ids, g, y, current, held, views, anchors, gates = s
    n = len(y)
    i, labels, members, known, _ = load_members()
    prior, proxy, valid = anchors["fold"]
    for actual, expected in [(i, ids), (labels, y), (known, valid)]:
        np.testing.assert_array_equal(actual, expected)
    digest = sha256(WEIGHT)
    assert digest == "b378d856b0d4cf894426b5d2023db186c44b5e0d1b9261046ccb1f433bc99bf2"
    ref = np.full(len(ids), np.nan)
    delta = adjustments(ids, prior)
    for tag in ["full", "fold4"] + ([] if check_only else [f"fold{k}" for k in range(4)]):
        t, q = get_rows(tag)
        np.testing.assert_array_equal(q, views[tag][0])
        assert np.isnan(ref[q]).all() and not np.intersect1d(g[t], g[q]).size
        if tag in ("full", "fold4"):
            with np.load(ART / f"native_symmetry_d12/category_order/{tag}_reversed_export.npz") as z:
                np.testing.assert_array_equal(z["q"], q)
                np.testing.assert_array_equal(z["ids"], ids[q])
                old, new = z["old"], z["new"]
        else:
            a, b = np.full((2, len(ids)), np.nan)
            for c in range(6):
                train, r, roster, prob, source = sources(tag, c)
                assert np.isin(train, t).all() and np.isnan(a[r]).all()
                with np.load(OUT / f"{tag}_{c}.npz") as z:
                    for key, values in dict(
                        q=r, support=train, ids=roster, old=prob, source=source, weight_sha256=digest
                    ).items():
                        np.testing.assert_array_equal(z[key], values)
                    np.testing.assert_array_equal(roster, ids[r])
                    a[r], b[r] = prob, z["p"]
            for field in (a, b):
                np.testing.assert_array_equal(np.flatnonzero(np.isfinite(field)), np.sort(q))
            old, new = a[q], b[q]
        before = replay(
            dict(recipe="four_members", weight=0.5, old=old, new=new, members=members[:, q], parent=prior[q])
        )
        ref[q] = expit(odds(before) + delta[q])
        if tag in ("full", "fold4"):
            np.testing.assert_allclose(ref[q], current[q], atol=1e-12, rtol=0)
            np.testing.assert_array_equal(ref[q] >= 0.5, current[q] >= 0.5)
        print(tag, len(q), "different from proxy", np.sum((ref[q] >= 0.5) != (proxy[q] >= 0.5)))
    if check_only:
        return
    np.testing.assert_array_equal(np.isfinite(ref[:n]), known)
    assert known.sum() == 8532 and held.sum() == 1033
    print("primary", ((ref[:n][known] >= 0.5) == y[known]).sum(), "of", known.sum())
    np.savez_compressed(OUT / "reference.npz", ids=ids, y=y, primary=ref, known=known, group=g)
    return ref


def inputs(s):
    ids, _, y, _, _, views, anchors, _ = s
    n = len(y)
    shifts = {}
    for name, path in MODELS.items():
        with np.load(ART / (path + ".npz")) as z:
            np.testing.assert_array_equal(z["ids"], ids[n:])
            shifts[name] = {k: z[k] for k in ("fold", "alt", "delta")}
            assert z["delta"].shape == (4277,) and np.isfinite(z["delta"]).all()
            for prefix in anchors:
                np.testing.assert_array_equal(np.isfinite(z[prefix]), anchors[prefix][2])
    for prefix in ("fold", "alt", "delta"):
        for name in ("censor", "retail", "share"):
            product = shifts[name][prefix] * shifts["party"][prefix]
            assert (product[np.isfinite(product)] == 0).all()
    return shifts


def add_pooled(ids, shifts):
    # The original fit and four equally weighted new seeds, identical strengths.
    fits = []
    for seed in SEEDS:
        with np.load(OUT / f"bills_{seed}.npz") as z:
            np.testing.assert_array_equal(z["ids"], ids[-4277:])
            fits.append({k: z[k] for k in ("fold", "alt", "delta")})
    for j, name in enumerate(("censor", "retail")):
        shifts[name + "5"] = {
            k: np.mean([v] + [r[k][:, j] for r in fits], axis=0) for k, v in shifts[name].items()
        }


def compare(y, base, change, q):
    logits = odds(base[q])
    before = (base[q] >= 0.5) == y[q]
    after = (logits + change[q] >= 0) == y[q]
    # Total log likelihood gain, in nats.
    sign = np.where(y[q], -1, 1)
    gain = np.logaddexp(0, sign * logits) - np.logaddexp(0, sign * (logits + change[q]))
    return dict(
        fixed=int(sum(after & ~before)),
        harmed=int(sum(before & ~after)),
        net=int(after.sum() - before.sum()),
        log_gain=round(float(gain.sum()), 3),
    )


def summary(s, ref, shifts):
    ids, g, y, current, held, views, anchors, _ = s
    n = len(y)
    results = {}
    for name, parts in RECIPES.items():
        d = {k: sum(shifts[p][k] for p in parts) for k in ("fold", "alt", "delta")}
        flip = (odds(current[n:]) + d["delta"] >= 0) != (current[n:] >= 0.5)
        row = dict(changed=int(flip.sum()), matched=compare(y, ref, d["fold"], np.flatnonzero(held)))
        for pref, base in (("fold", ref), ("alt", anchors["alt"][1])):
            row[pref] = compare(y, base, d[pref], np.flatnonzero(anchors[pref][2]))
            net = [compare(y, base, d[pref], views[f"{pref}{k}"][0])["net"] for k in range(5)]
            assert sum(net) == row[pref]["net"]
            row[pref]["net_by_fold"] = net
        print(
            name,
            row["changed"],
            [(row[k]["fixed"], row[k]["harmed"], row[k]["log_gain"]) for k in ("fold", "alt", "matched")],
        )
        results[name] = row
    return results


if __name__ == "__main__":
    import sys

    with threadpool_limits(1):
        s = setup()
        ref = reference(s, "--check" in sys.argv)
        if ref is not None:
            d = inputs(s)
            add_pooled(s[0], d)
            summary(s, ref, d)
