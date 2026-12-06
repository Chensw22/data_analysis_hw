"""Use joint density and its outcome contrast as separate, out-of-booking CatBoost inputs."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from catboost import CatBoostClassifier
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.catboost_single_missing_d03.run import CATEGORIES, SETTINGS
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.iced_density_d06.evaluate import OUT as SOURCE, REPORT as DENSITY, read as read_density
from experiments.lightpfn_d02.run import load_manifest
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256

OUT = ROOT / "artifacts/iced_tree_readout_d06"
REPORT = ROOT / "reports" / OUT.name
NAMES = ("raw", "density_mean", "margin", "shuffled")


def run(tag, x, y, groups, ids):
    tq, _, _ = read_density(tag, ids, y)
    source = SOURCE / f"{tag}_calibrated.npz"
    with np.load(source) as z:
        q, s, t, cal = (z[k] for k in ("q", "s", "t", "cal"))
        energy = z["energy"].astype(np.float64)
    np.testing.assert_array_equal(tq, q)
    tr, ask = get_rows(tag)
    np.testing.assert_array_equal(t, tr)
    np.testing.assert_array_equal(q, ask)
    np.testing.assert_array_equal(cal, t[~np.isin(groups[t], groups[s])])
    assert not np.isin(groups[q], groups[t]).any() and energy.shape == (2, len(cal) + len(q), 2)
    rows = np.r_[cal, q]
    base = x.iloc[rows].copy()
    for c in CATEGORIES:
        base[c] = base[c].fillna("__MISSING__").astype(str)
    pred = []
    for mode in NAMES:
        if mode == "density_mean":
            base["DensityMean"] = energy[0].mean(1)
        if mode in ("margin", "shuffled"):
            e = energy[0 if mode == "margin" else 1]
            base["DensityMargin"] = e[:, 1] - e[:, 0]
        model = CatBoostClassifier(**(SETTINGS | {"thread_count": 1}))
        model.fit(base.iloc[: len(cal)], y[cal], cat_features=[c for c in base.columns if c in CATEGORIES])
        p = model.predict_proba(base.iloc[len(cal) :])[:, 1]
        assert np.isfinite(p).all() and p.shape == q.shape
        pred.append(p)
    tmp = OUT / f"{tag}.tmp.npz"
    np.savez_compressed(
        tmp,
        p=pred,
        ids=ids[q],
        q=q,
        t=t,
        s=s,
        cal=cal,
        training_labels=y[cal],
        protocol=sha256(REPORT / "protocol.json"),
        energies=sha256(source),
    )
    tmp.replace(OUT / f"{tag}.npz")
    print(tag, len(cal), len(q), flush=True)


def read(tag, ids, y):
    t, q = get_rows(tag)
    with np.load(OUT / f"{tag}.npz") as z:
        for k, val in [
            ("q", q),
            ("ids", ids[q]),
            ("t", t),
            ("training_labels", y[z["cal"]]),
            ("protocol", sha256(REPORT / "protocol.json")),
            ("energies", sha256(SOURCE / f"{tag}_calibrated.npz")),
        ]:
            np.testing.assert_array_equal(z[k], val)
        return q, z["p"]


def report():
    ids, y, members, known, later = load_members()
    ref = members.mean(0)
    pred = np.full((4, len(y)), np.nan)
    for i in range(5):
        q, p = read(f"fold{i}", ids, y)
        pred[:, q] = p
    np.testing.assert_array_equal(np.isfinite(pred), np.broadcast_to(known, pred.shape))
    pilot = np.asarray(json.loads((DENSITY / "results.json").read_text())["real"]["table"]["query_ids"])
    assert len(np.unique(pilot)) == 128
    assert np.isin(pilot, ids[: len(y)][known]).all()
    masks = {"overall": known, "later": later, "outside_pilot": known & ~np.isin(ids[: len(y)], pilot)}
    data = {}
    for scope, mask in masks.items():
        v = pred[:, mask]
        base = ref[: len(y)][mask]
        data[scope] = {}
        for name, one in zip(NAMES, v, strict=True):
            data[scope][name] = dict(
                native=comparison(y[mask], v[1], one),
                transfer=comparison(y[mask], base, replay(base, v[1], one, 0.25, 1e-7)),
            )

    def beats(scope):
        v = data[scope]
        return v["margin"]["transfer"]["net"] > max(0, v["shuffled"]["transfer"]["net"])

    raw = data["overall"]["margin"]["native"]
    eligible = (
        beats("overall")
        and beats("outside_pilot")
        and data["later"]["margin"]["transfer"]["net"] >= 0
        and (raw["net"] > 0 or raw["after_log_loss"] < raw["before_log_loss"])
    )
    result = dict(protocol=sha256(REPORT / "protocol.json"), eligible=bool(eligible), **data)
    (REPORT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        "margin",
        raw["net"],
        data["overall"]["margin"]["transfer"]["net"],
        "sham",
        data["overall"]["shuffled"]["transfer"]["net"],
        eligible,
        flush=True,
    )
    if eligible and (OUT / "full.npz").is_file():
        q, p = read("full", ids, y)
        np.testing.assert_array_equal(q, np.arange(len(y), len(ids)))
        score = replay(ref[q], p[1], p[2], 0.25, 1e-7)
        freeze(ids[q], ref[q], p[1], p[2], score, result, version="rank_first_iced_tree_margin", weight=0.25)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    if sys.argv[1] == "report":
        report()
    else:
        x, y, groups, ids = load_manifest()
        for tag in sys.argv[1:]:
            run(tag, x, y, groups, ids)
