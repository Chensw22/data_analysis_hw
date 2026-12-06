"""Check a loss-gradient coreset in the original 2048-context Causilo classifier."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from experiments.gradient_context_d06 import run as selection
from experiments.causilo_joint_4096_d05.run import WEIGHT, RELEASE
from experiments.causilo_regional_background_d04.run import freeze
from experiments.native_graph_context_d05.run import causilo
from kaggle_workflow import sha256

OUT = selection.OUT
REPORT = selection.REPORT
NAMES = selection.NAMES[:3]


def worker(tag):
    import torch

    torch.set_num_threads(1)
    x, y, _, ids = selection.load_manifest()
    t, q = selection.get_rows(tag)
    src = OUT / f"{tag}.npz"
    if not src.exists():
        from threadpoolctl import threadpool_limits

        with threadpool_limits(limits=1):
            selection.run(tag, x, y, ids)
    long = ROOT / "artifacts/causilo_joint_4096_d05" / f"{tag}.npz"
    with np.load(src) as z, np.load(long) as ref:
        for key, target in (("t", t), ("q", q), ("ids", ids[q]), ("labels", y[t])):
            np.testing.assert_array_equal(z[key], target)
            np.testing.assert_array_equal(ref[key], target)
        np.testing.assert_array_equal(z["route"], ref["route"])
        assert z["protocol"].item() == sha256(REPORT / "protocol.json")
        assert ref["weight"].item() == sha256(RELEASE / "model.safetensors") == WEIGHT
        support, route, pools = z["support"], z["route"], ref["pools"]
    assert not np.isin(ids[t].astype("U4"), ids[q].astype("U4")).any()
    for c, selected in enumerate(support):
        batches = np.sort(selected, axis=1)
        ask = q[route == c]
        assert batches.shape == (3, 2048) and np.isin(batches, pools[c]).all()
        np.testing.assert_array_equal(y[batches].sum(1), [y[batches[0]].sum()] * 3)
        for name, s in zip(NAMES, batches, strict=True):
            assert len(np.unique(s)) == 2048
            path = OUT / f"native_{tag}_{c}_{name}.npz"
            if path.exists():
                with np.load(path) as z:
                    for key, expected in (
                        ("s", s),
                        ("q", ask),
                        ("ids", ids[ask]),
                        ("labels", y[s]),
                        ("support_source", sha256(src)),
                        ("protocol", sha256(REPORT / "native_protocol.json")),
                    ):
                        np.testing.assert_array_equal(z[key], expected)
                continue
            p = causilo(x, y, s, ask) if len(ask) else np.empty(0)
            assert p.shape == ask.shape and np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp,
                p=p,
                s=s,
                q=ask,
                ids=ids[ask],
                labels=y[s],
                weight=WEIGHT,
                support_source=sha256(src),
                protocol=sha256(REPORT / "native_protocol.json"),
            )
            tmp.replace(path)
        print(tag, c, len(ask), flush=True)


def read(tag, ids, y):
    t, q = selection.get_rows(tag)
    path = OUT / f"{tag}.npz"
    scores = np.full((3, len(q)), np.nan)
    with np.load(path) as src, np.load(ROOT / "artifacts/causilo_joint_4096_d05" / f"{tag}.npz") as long:
        for c, selected in enumerate(src["support"]):
            mask = src["route"] == c
            for j, name in enumerate(NAMES):
                with np.load(OUT / f"native_{tag}_{c}_{name}.npz") as z:
                    s = np.sort(selected[j])
                    for key, target in (
                        ("ids", ids[q[mask]]),
                        ("s", s),
                        ("q", q[mask]),
                        ("labels", y[s]),
                        ("support_source", sha256(path)),
                        ("weight", WEIGHT),
                        ("protocol", sha256(REPORT / "native_protocol.json")),
                    ):
                        np.testing.assert_array_equal(z[key], target)
                    scores[j, mask] = z["p"]
        assert np.isfinite(scores).all()
        return q, scores, long["p"][0], long["base"]


def report(tags):
    ids, y, members, known, later = selection.load_members()
    staged = [read(tag, ids, y) for tag in tags]
    q = np.concatenate([v[0] for v in staged])
    assert len(q) == len(np.unique(q))
    pred = np.hstack([v[1] for v in staged])
    longer = np.concatenate([v[2] for v in staged])
    near = np.concatenate([v[3] for v in staged])
    parent = members[:, q].mean(0)
    result = {"protocol": sha256(REPORT / "native_protocol.json"), "folds": tags}
    for label, rows in (("overall", np.ones(len(q), bool)), ("later", later[q])):
        base = parent[rows]
        result[label] = {}
        for name, p in zip((*NAMES, "full", "nearest"), [*pred, longer, near], strict=True):
            result[label][name] = dict(
                native=selection.comparison(y[q[rows]], pred[0, rows], p[rows]),
                transfer=selection.comparison(
                    y[q[rows]], base, selection.replay(base, pred[0, rows], p[rows], 0.25, 1e-7)
                ),
                mean_abs_gap_to_full=float(np.abs(p[rows] - longer[rows]).mean()),
            )
    all_scores = result["overall"]
    real = all_scores["supervised"]
    result["extend"] = (
        real["mean_abs_gap_to_full"]
        < min(all_scores[k]["mean_abs_gap_to_full"] for k in ("geometry", "shuffled"))
        or real["transfer"]["net"] > 0
    )
    complete = set(tags) == {f"fold{k}" for k in range(5)}
    if complete:
        np.testing.assert_array_equal(np.sort(q), np.flatnonzero(known))
    result["eligible"] = bool(
        complete
        and real["transfer"]["net"] > max(0, all_scores["shuffled"]["transfer"]["net"])
        and result["later"]["supervised"]["transfer"]["net"] >= 0
        and (
            real["native"]["net"] > 0 or real["native"]["after_log_loss"] < real["native"]["before_log_loss"]
        )
    )
    name = "native_results" if complete else "native_pilot"
    (REPORT / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(name, result["extend"], result["eligible"], flush=True)
    return result


def export():
    result = json.loads((REPORT / "native_results.json").read_text())
    assert result["eligible"]
    ids, y, members, _, _ = selection.load_members()
    q, scores, _, _ = read("full", ids, y)
    np.testing.assert_array_equal(q, np.arange(len(y), len(ids)))
    parent = members[:, q].mean(0)
    prediction = selection.replay(parent, scores[0], scores[1], 0.25, 1e-7)
    freeze(
        ids[q],
        parent,
        scores[0],
        scores[1],
        prediction,
        result,
        version="rank_first_gradient_context",
        weight=0.25,
    )


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report(sys.argv[2:])
    elif sys.argv[1] == "export":
        export()
    else:
        for tag in sys.argv[1:]:
            worker(tag)
