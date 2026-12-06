"""Test a learned optional match as a replacement or additional booking covariate."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.booking_party_matching_d06.export_secondary import (
    NAMES,
    PROPOSAL,
    features,
)
from experiments.booking_party_matching_d06.pairs import manifest
from experiments.catboost_single_missing_d03.run import CATEGORIES, SETTINGS
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.optional_booking_links_d06.links import render
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_partner_incumbent import load

ART = ROOT / "artifacts/optional_booking_links_d06"
REPORT = ROOT / "reports" / ART.name
ARMS = ("replace", "sham_replace", "augment", "sham_augment")


def tables():
    full, left, right, g, ids = manifest(ROOT)
    raw, hard, y, groups, order = features()
    np.testing.assert_array_equal(g, groups)
    np.testing.assert_array_equal(ids, order)
    fname = ART / "links.npz"
    spec = sha256(REPORT / "protocol.json")
    if not fname.exists():
        real, sham, details = render(full, left, right)
        tmp = fname.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp, real=real, sham=sham, details=json.dumps(details), spec=spec
        )
        tmp.replace(fname)
    with np.load(fname) as z:
        assert z["spec"] == spec
        links = np.stack([z["real"], z["sham"]])
        details = json.loads(z["details"].item())
    summary = np.full((max(g) + 2, len(NAMES)), np.nan)
    for k, v in full.items():
        summary[k] = v.summary
    base = pd.concat([raw, hard], axis=1)
    substitutions = []
    additions = []
    active = links[:, g] >= 0
    for permitted, link in zip(active, links, strict=True):
        extra = pd.DataFrame(summary[link[g]], columns=NAMES)
        replaced = hard.copy()
        replaced.loc[permitted, :] = extra.loc[permitted, :].to_numpy()
        substitutions.append(pd.concat([raw, replaced], axis=1))
        additions.append(pd.concat([base, extra.add_prefix("optional_")], axis=1))
    details["linked_train"] = active[:, : len(y)].sum(1).tolist()
    details["linked_test"] = active[:, len(y) :].sum(1).tolist()
    (REPORT / "geometry.json").write_text(json.dumps(details, indent=2) + "\n")
    print("links", details, flush=True)
    return base, substitutions, additions, active, y, g, ids


def forecast(tag, data):
    base, sub, adds, active, y, g, ids, parents = data
    t, q = get_rows(tag)
    t = t[np.argsort(ids[t], kind="stable")]
    assert not np.intersect1d(g[t], g[q]).size
    path = ART / (tag + ".npz")
    if not path.exists():
        predictions = []
        for tab in (base, *adds):
            pool = Pool(
                tab.iloc[t],
                y[t],
                cat_features=[c for c in tab if c in CATEGORIES],
                group_id=g[t],
                thread_count=1,
            )
            clf = CatBoostClassifier(**dict(SETTINGS, thread_count=1)).fit(pool)
            for query in [base, *sub] if tab is base else [tab]:
                predictions.append(
                    clf.predict_proba(query.iloc[q], thread_count=1)[:, 1]
                )
        ref = (
            ART.parent / PROPOSAL / "prediction_packet.npz"
            if tag == "full"
            else ART.parent / "booking_party_matching_d06" / (tag + ".npz")
        )
        with np.load(ref) as z:
            np.testing.assert_array_equal(z["ids"], ids[q])
            np.testing.assert_array_equal(
                z["new" if tag == "full" else "real"], predictions[0]
            )
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            q=q,
            t=t,
            ids=ids[q],
            labels=y[t],
            p=predictions,
            links=sha256(ART / "links.npz"),
        )
        tmp.replace(path)
    with np.load(path) as z:
        for k, v in (
            ("q", q),
            ("t", t),
            ("labels", y[t]),
            ("ids", ids[q]),
            ("links", sha256(ART / "links.npz")),
        ):
            np.testing.assert_array_equal(z[k], v)
        p = z["p"]
    effect = (logit(p[1:]) - logit(p[0])) * np.tile(active[:, q], (2, 1))
    center = parents[int(tag.startswith("alt"))][q]
    return (
        q,
        center,
        replay(center, 0.5, expit(effect), 0.25, 1e-7),
        effect,
        sha256(path),
    )


def main():
    layout = tables()
    y, g, ids = layout[-3:]
    order, labels, parent, known, later = load()
    _, _, alt, allrows, _ = load(alternate=True)
    np.testing.assert_array_equal(ids, order)
    np.testing.assert_array_equal(y, labels)
    data = (*layout, (parent, alt))
    r = dict(spec=sha256(REPORT / "protocol.json"), reference="59446939")
    qt, bt, mt, et, r["full"] = forecast("full", data)
    r["test_changes"] = ((mt >= 0.5) != (bt >= 0.5)).sum(1).tolist()
    print("full", r["test_changes"], flush=True)
    for prefix, scope in (("fold", known), ("alt", allrows)):
        r[prefix] = {"folds": {}}
        batches = []
        for k in (4, 0, 1, 2, 3):
            tag = prefix + str(k)
            q, center, moved, _, digest = forecast(tag, data)
            net = [comparison(y[q], center, p)["net"] for p in moved]
            r[prefix]["folds"][tag] = dict(net=net, packet=digest)
            print(tag, net, flush=True)
            batches.append((q, center, moved))
        q, center, moved = (
            np.concatenate(v, axis=-1) for v in zip(*batches, strict=True)
        )
        np.testing.assert_array_equal(np.sort(q), np.flatnonzero(scope))
        for name, sel in (("overall", np.ones(len(q), bool)), ("later", later[q])):
            r[prefix][name] = {
                a: comparison(y[q[sel]], center[sel], v[sel])
                for a, v in zip(ARMS, moved, strict=True)
            }
    r["eligible"] = []
    for i in (0, 2):
        a = ARMS[i]
        h, v = [r[k]["overall"][a]["net"] for k in ("fold", "alt")]
        beats = any(
            r[k]["overall"][a]["net"] > r[k]["overall"][ARMS[i + 1]]["net"]
            for k in ("fold", "alt")
        )
        if (
            min(h, v) >= 0
            and h + v > 0
            and beats
            and r["fold"]["later"][a]["net"] >= 0
            and r["test_changes"][i]
        ):
            r["eligible"].append(a)
    for a in r["eligible"]:
        i = ARMS.index(a)
        freeze(
            ids[qt],
            bt,
            np.full(len(qt), 0.5),
            expit(et[i]),
            mt[i],
            r,
            version="rank_first_optional_booking_" + a,
            weight=0.25,
        )
    (REPORT / "results.json").write_text(json.dumps(r, indent=2) + "\n")
    print("eligible", r["eligible"], flush=True)


if __name__ == "__main__":
    ART.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
