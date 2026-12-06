"""Verify complete forecasts before evaluating conditional comparisons and passenger-level lifts."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from run import ARMS, OUT, REPORT, ROOT, get_rows, load, sha256
from experiments.causilo_full_control_d03.run import comparison
from kaggle_workflow import validate_submission

EDGE_ARMS = ("offset", "age_cabin", "paired", "shuffled", "independent")


def read(tag, ids, y, parent):
    t, q = get_rows(tag)
    path = OUT / (tag + ".npz")
    with np.load(path) as z:
        for k, v in (
            ("t", t),
            ("q", q),
            ("ids", ids[q]),
            ("labels", y[t]),
            ("parent", parent[q]),
            ("protocol", sha256(REPORT / "protocol.json")),
            ("run", sha256(Path(__file__).with_name("run.py"))),
        ):
            np.testing.assert_array_equal(z[k], v)
        shifts, e, edge = z["shifts"], z["e"], z["edge_logits"]
        priors = np.stack([parent[q], z["p"]])
        assert shifts.shape == (len(ARMS), len(q)) and np.isin(e, q).all()
        inactive = ~np.isin(q, e)
        np.testing.assert_array_equal(shifts[:, inactive], 0)
        p = np.stack(
            [
                np.where(shifts == 0, v, expit(logit(np.clip(v, 1e-7, 1 - 1e-7)) + 0.25 * shifts))
                for v in priors
            ]
        )
        assert p.shape == (2, len(ARMS), len(q)) and np.isfinite(p).all()
        return q, priors, p, shifts, e, edge, dict(**json.loads(z["audit"].item()), sha256=sha256(path))


def freeze(ids, y, parent):
    q, priors, p, shifts, e, edge, audit = read("full", ids, y, parent)
    np.testing.assert_array_equal(q, np.arange(len(y), len(ids)))
    certs = {}
    for i, arm in enumerate(ARMS[:3]):
        csv = OUT / (arm + ".csv")
        pd.DataFrame(dict(PassengerId=ids[q], Transported=p[0, i] >= 0.5)).to_csv(csv, index=False)
        c = validate_submission(csv, ROOT / "data/official/test.csv")
        dup = set()
        for file in (ROOT / "reports").glob("*/online_attempts/*.json"):
            rec = json.loads(file.read_text())
            if rec.get("file_sha256") == c["sha256"]:
                dup.add(str(rec.get("submission_ref")))
        certs[arm] = dict(
            **c,
            changes=int(((p[0, i] >= 0.5) != (parent[q] >= 0.5)).sum()),
            scored_matches=sorted(dup),
            csv=str(csv.relative_to(ROOT)),
        )
    packet = OUT / "test_probabilities.npz"
    np.savez_compressed(
        packet, ids=ids[q], base=parent[q], corrections=shifts, probabilities=p[0], arms=ARMS, weight=0.25
    )
    with np.load(packet) as z:
        rr = np.where(
            z["corrections"] == 0, z["base"], expit(logit(z["base"]) + z["weight"] * z["corrections"])
        )
        np.testing.assert_array_equal(rr, z["probabilities"])
        np.testing.assert_array_equal(rr[0] >= 0.5, pd.read_csv(OUT / "paired.csv").Transported)
    output = dict(
        reference=59446939, audit=audit, certificates=certs, packet=sha256(packet), reload_difference=0
    )
    (REPORT / "test_freeze.json").write_text(json.dumps(output, indent=2) + "\n")


def partition(prefix):
    ids, y, parent, valid, late = load(alternate=prefix == "alt")
    forecast = np.full((2, len(ARMS), len(y)), np.nan)
    priors = np.full((2, len(y)), np.nan)
    edges, diffs = [], []
    out = dict(folds={}, packets={})
    for k in range(5):
        tag = f"{prefix}{k}"
        q, base, p, shifts, e, logits, audit = read(tag, ids, y, parent)
        assert np.isnan(priors[:, q]).all()
        priors[:, q] = base
        forecast[:, :, q] = p
        edges.append(e)
        diffs.append(logits)
        out["packets"][tag] = audit
        out["folds"][tag] = {a: comparison(y[q], base[0], p[0, i]) for i, a in enumerate(ARMS)}
    np.testing.assert_array_equal(np.isfinite(priors).all(0), valid)
    e = np.concatenate(edges)
    v = np.column_stack(diffs)
    for scope, mask in (("overall", valid), ("later", late)):
        bundle = {}
        for k, n in enumerate(("incumbent", "teacher")):
            bundle[n] = {
                arm: comparison(y[mask], priors[k, mask], forecast[k, i, mask]) for i, arm in enumerate(ARMS)
            }
        discord = mask[e].all(1) & (y[e[:, 0]] != y[e[:, 1]])
        target = y[e[discord, 0]]
        bundle["query_edges"] = int(mask[e].all(1).sum())
        bundle["discordant_edges"] = len(target)
        bundle["conditional"] = {
            n: dict(
                log_loss=float((np.logaddexp(0, w[discord]) - target * w[discord]).mean()),
                correct=int(((w[discord] >= 0) == target).sum()),
            )
            for n, w in zip(EDGE_ARMS, v, strict=True)
        }
        out[scope] = bundle
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["freeze"]:
        ids, y, parent, _, _ = load()
        freeze(ids, y, parent)
    else:
        frozen = json.loads((REPORT / "test_freeze.json").read_text())
        assert frozen["audit"]["sha256"] == sha256(OUT / "full.npz")
        out = {prefix: partition(prefix) for prefix in ("fold", "alt")}
        arms = [out[p]["overall"]["incumbent"] for p in ("fold", "alt")]
        r = [a["paired"]["net"] for a in arms]
        cond = out["fold"]["overall"]["conditional"]
        full = frozen["certificates"]["paired"]
        decision = (
            min(r) >= 0
            and sum(r) > 0
            and out["fold"]["later"]["incumbent"]["paired"]["net"] >= 0
            and all(
                a["paired"]["net"] > a["shuffled"]["net"] and a["paired"]["net"] >= a["independent"]["net"]
                for a in arms
            )
            and cond["paired"]["log_loss"] < cond["age_cabin"]["log_loss"]
            and full["changes"] > 0
            and not full["scored_matches"]
        )
        out.update(
            eligible=bool(decision),
            protocol=sha256(REPORT / "protocol.json"),
            test_freeze=sha256(REPORT / "test_freeze.json"),
            reference=59446939,
        )
        (REPORT / "results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
        print(
            "eligible",
            decision,
            "native/matched/independent transfer",
            [tuple(a[n]["net"] for n in ARMS[:3]) for a in arms],
            "conditional NLL",
            cond,
            "full",
            full,
            flush=True,
        )
