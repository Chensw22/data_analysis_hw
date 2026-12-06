"""Verify the frozen full forecast and compare count likelihoods and individual accuracy on both partitions."""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from run import OUT, REPORT, ROOT, get_rows, load, sha256
from experiments.causilo_full_control_d03.run import comparison
from kaggle_workflow import validate_submission

ARMS = ("independent", "paired", "shuffled")
BASES = ("tree", "incumbent")


def read(tag, ids, y, reference):
    path = OUT / (tag + ".npz")
    t, q = get_rows(tag)
    with np.load(path) as z:
        for key, val in (
            ("t", t),
            ("q", q),
            ("ids", ids[q]),
            ("labels", y[t]),
            ("protocol", sha256(REPORT / "protocol.json")),
            (
                "code",
                [sha256(Path(__file__).with_name("run.py")), sha256(Path(__file__).with_name("model.py"))],
            ),
        ):
            np.testing.assert_array_equal(z[key], val)
        p, groups, mass = z["p"], z["group_rows"], z["mass"]
        np.testing.assert_array_equal(p[1, 0], reference[q])
        assert np.isfinite(p).all() and np.all((p > 0) & (p < 1)) and p.shape == (2, 3, len(q))
        np.testing.assert_allclose(mass.sum(axis=-1), 1, atol=1e-13)
        used = groups[groups >= 0]
        np.testing.assert_array_equal(np.sort(used), np.sort(z["local"]))
        assert np.isin(used, q).all() and len(np.unique(used)) == len(used)
        skip = ~np.isin(q, used)
        for a in (1, 2):
            np.testing.assert_array_equal(p[:, 0, skip], p[:, a, skip])
        loc = np.full(len(ids), -1, int)
        loc[q] = np.arange(len(q))
        sizes = (groups >= 0).sum(1)
        k = np.arange(mass.shape[-1])
        full_means = mass @ k
        sum_err = float(abs(full_means - full_means[:, :1]).max())
        achieved = (mass @ (k * (k - 1))) / (sizes * (sizes - 1))
        goal_err = float(abs(achieved[:, 1:] - z["goal"]).max())
        for x, g in enumerate(groups):
            rows = g[g >= 0]
            assert len(np.unique(ids[rows].astype("U4"))) == 1
            np.testing.assert_allclose(p[:, :, loc[rows]].sum(2), full_means[:, :, x], atol=3e-8, rtol=0)
        assert sum_err < 3e-8 and goal_err < 3e-8
        return (
            q,
            p,
            groups,
            mass,
            dict(
                sha256=sha256(path),
                method_rows=len(used),
                bookings=len(groups),
                max_mean_error=sum_err,
                max_pair_probability_error=goal_err,
            ),
        )


def force_full():
    ids, y, ref, _, _ = load()
    q, p, g, mass, manifest = read("full", ids, y, ref)
    np.testing.assert_array_equal(q, np.arange(len(y), len(ids)))
    changed = {}
    for arm in (1, 2):
        name = ARMS[arm]
        csv = OUT / (name + ".csv")
        scores = p[1, arm]
        pd.DataFrame(dict(PassengerId=ids[q], Transported=scores >= 0.5)).to_csv(csv, index=False)
        cert = validate_submission(csv, ROOT / "data/official/test.csv")
        np.testing.assert_array_equal(pd.read_csv(csv).Transported, scores >= 0.5)
        duplicates = set()
        for f in (ROOT / "reports").glob("*/online_attempts/*.json"):
            z = json.loads(f.read_text())
            if z.get("file_sha256") == cert["sha256"]:
                duplicates.add(str(z["submission_ref"]))
        changed[name] = dict(
            **cert,
            changes=int(((scores >= 0.5) != (ref[q] >= 0.5)).sum()),
            scored_matches=sorted(duplicates),
            csv=str(csv.relative_to(ROOT)),
        )
    (REPORT / "test_freeze.json").write_text(
        json.dumps(dict(reference=59446939, packet=manifest, outputs=changed), indent=2) + "\n"
    )


def compare(prefix, ids, y, parent, known, late):
    out = dict(folds={}, packets={})
    assembled = np.full((2, 3, len(y)), np.nan)
    rows = []
    losses = []
    for k in range(5):
        tag = f"{prefix}{k}"
        q, p, groups, mass, meta = read(tag, ids, y, parent)
        out["packets"][tag] = meta
        assert np.isnan(assembled[:, :, q]).all()
        assembled[:, :, q] = p
        count = np.array([y[g[g >= 0]].sum() for g in groups])
        l = -np.log(mass[:, :, np.arange(len(count)), count])
        losses.append(l)
        rows.append(groups)
        out["folds"][tag] = {a: comparison(y[q], p[1, 0], p[1, i]) for i, a in enumerate(ARMS) if i}
    np.testing.assert_array_equal(np.isfinite(assembled).all(axis=(0, 1)), known)
    total = np.concatenate(losses, axis=-1)
    group_rows = np.concatenate(rows)
    for label, mask in (("overall", known), ("later", late)):
        complete = np.all((group_rows < 0) | mask[group_rows.clip(min=0)], axis=1)
        x = assembled[:, :, mask]
        out[label] = {}
        for j, name in enumerate(BASES):
            out[label][name] = {a: comparison(y[mask], x[j, 0], x[j, i]) for i, a in enumerate(ARMS) if i}
            out[label][name]["count_nll"] = {
                a: float(np.mean(total[j, i, complete])) for i, a in enumerate(ARMS)
            }
        out[label]["complete_multi_bookings"] = int(complete.sum())
    return out


def history():
    freeze = json.loads((REPORT / "test_freeze.json").read_text())
    assert freeze["packet"]["sha256"] == sha256(OUT / "full.npz")
    outcome = {}
    for prefix in ("fold", "alt"):
        ids, y, ref, known, late = load(alternate=prefix == "alt")
        outcome[prefix] = compare(prefix, ids, y, ref, known, late)
    a, b = (outcome[k]["overall"]["incumbent"] for k in ("fold", "alt"))
    nll = a["count_nll"]
    candidate = (
        all(v["paired"]["net"] > max(0, v["shuffled"]["net"]) for v in (a, b))
        and outcome["fold"]["later"]["incumbent"]["paired"]["net"] >= 0
        and nll["paired"] < min(nll["independent"], nll["shuffled"])
        and freeze["outputs"]["paired"]["changes"] > 0
        and not freeze["outputs"]["paired"]["scored_matches"]
    )
    out = dict(
        protocol=sha256(REPORT / "protocol.json"),
        test_freeze=sha256(REPORT / "test_freeze.json"),
        reference=59446939,
        prior_score=0.83633,
        partitions=outcome,
        eligible=bool(candidate),
    )
    (REPORT / "results.json").write_text(json.dumps(out, indent=2) + "\n")
    print("eligible", candidate, "historical", a, "alternate", b, flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["freeze"]:
        force_full()
    else:
        history()
