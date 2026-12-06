"""Remove modeled background odds before comparing naturally observed receipt baskets."""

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
from experiments.basket_dominance_projection_d06.run import project
from experiments.booking_party_matching_d06.export_secondary import PROPOSAL, features
from experiments.catboost_single_missing_d03.run import CATEGORIES, FEES, SETTINGS
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_partner_incumbent import load

ART = ROOT / "artifacts/basket_standardization_d06"
REPORT = ROOT / "reports" / ART.name
ARMS = ("standardized", "plain", "shuffled")


def prototypes(bills):
    logs = np.log1p(bills)
    dist = lambda x: np.square(logs - x).sum(1)
    selected = [int(np.argmin(dist(np.median(logs, axis=0))))]
    best = dist(logs[selected[0]])
    for _ in range(11):
        i = int(np.argmax(best))
        if best[i] == 0:
            break
        selected.append(i)
        best = np.minimum(best, dist(logs[i]))
    cluster = np.column_stack([dist(logs[i]) for i in selected]).argmin(1)
    mass = np.bincount(cluster, minlength=len(selected)) / len(bills)
    np.testing.assert_allclose(mass.sum(), 1.0)
    return bills[selected], mass


def graph(q, group, bill, age, key, eligible):
    signed = bill[q] * [-1, 1, 1, -1, -1]
    logbill = np.log1p(bill[q])
    edge = []
    for c in np.unique(key[q[eligible[q]]]):
        rows = np.flatnonzero((key[q] == c) & eligible[q])
        for a in rows:
            choices = rows[
                (np.abs(age[q[rows]] - age[q[a]]) <= 8)
                & (group[q[rows]] != group[q[a]])
            ]
            diff = signed[choices] - signed[a]
            for direction in (1, -1):
                test = direction * diff
                targets = choices[(test >= 0).all(1) & (test > 0).any(1)]
                distance = np.square(logbill[targets] - logbill[a]).sum(1)
                best = targets[np.argsort(distance, kind="stable")[:4]]
                edge.extend((a, b) if direction == 1 else (b, a) for b in best)
    return np.array(sorted(set(edge)), dtype=int).reshape(-1, 2)


def generate(tag, data):
    frame, y, group, ids, bill, age, key, eligible, parents = data
    t, q = get_rows(tag)
    t = t[np.argsort(ids[t], kind="stable")]
    assert not np.intersect1d(group[t], group[q]).size
    train = Pool(
        frame.iloc[t],
        y[t],
        group_id=group[t],
        cat_features=[c for c in frame if c in CATEGORIES],
        thread_count=1,
    )
    model = CatBoostClassifier(**dict(SETTINGS, thread_count=1)).fit(train)
    test = model.predict_proba(frame.iloc[q], thread_count=1)[:, 1]
    ref = (
        ART.parent / PROPOSAL / "prediction_packet.npz"
        if tag == "full"
        else ART.parent / "booking_party_matching_d06" / (tag + ".npz")
    )
    with np.load(ref) as z:
        np.testing.assert_array_equal(z["ids"], ids[q])
        np.testing.assert_array_equal(z["new" if tag == "full" else "real"], test)
    edges = graph(q, group, bill, age, key, eligible)
    active = np.unique(edges.ravel())
    bg = np.full(len(q), 0.5)
    sham = bg.copy()
    rng = np.random.default_rng(77319)
    templates = 0
    for c in np.unique(key[q[active]]):
        rows = active[key[q[active]] == c]
        donor = t[eligible[t] & (key[t] == c)]
        if len(donor) == 0:
            donor = t[eligible[t]]
        receipts, mass = prototypes(bill[donor])
        templates += len(mass)
        counterfactual = frame.iloc[np.tile(q[rows], len(mass))].copy()
        inserted = np.repeat(receipts, len(rows), axis=0)
        counterfactual[FEES] = inserted
        counterfactual["TotalPaid"] = inserted.sum(1)
        estimates = model.predict_proba(counterfactual, thread_count=1)[:, 1].reshape(
            len(mass), len(rows)
        )
        bg[rows] = mass @ estimates
        sham[rows] = rng.permutation(bg[rows])
    base = parents[int(tag.startswith("alt"))][q]
    old, new, audits = [], [], []
    for b in (bg, np.full(len(q), 0.5), sham):
        norm = expit(logit(base) - logit(b))
        shifted, audit = project(norm, edges)
        old.append(norm)
        new.append(shifted)
        audits.append(audit)
    path = ART / (tag + ".npz")
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        ids=ids[q],
        labels=y[t],
        base=base,
        old=old,
        new=new,
        background=bg,
        edges=edges,
        templates=templates,
        report=json.dumps(audits),
        spec=sha256(REPORT / "protocol.json"),
    )
    tmp.replace(path)


def predict(tag, data):
    _, y, _, ids, *_, parents = data
    t, q = get_rows(tag)
    path = ART / (tag + ".npz")
    if not path.exists():
        generate(tag, data)
    base = parents[int(tag.startswith("alt"))][q]
    with np.load(path) as z:
        for k, v in (
            ("t", t[np.argsort(ids[t], kind="stable")]),
            ("q", q),
            ("ids", ids[q]),
            ("labels", y[z["t"]]),
            ("base", base),
            ("spec", sha256(REPORT / "protocol.json")),
        ):
            np.testing.assert_array_equal(z[k], v)
        old, new, audit = z["old"], z["new"], json.loads(z["report"].item())
    return q, base, replay(base, old, new, 0.5, 1e-7), old, new, audit, sha256(path)


def main():
    raw, extra, y, g, ids = features()
    bill = raw[FEES].to_numpy(float)
    age = raw.Age.to_numpy(float)
    valid = (
        np.isfinite(age)
        & np.isfinite(bill).all(1)
        & (bill > 0).any(1)
        & (raw.CryoSleep.to_numpy() == "False")
        & (raw.HomePlanet.to_numpy() != "?")
        & (raw.Destination.to_numpy() != "?")
    )
    key = pd.factorize(
        pd.MultiIndex.from_arrays(
            [raw.HomePlanet, raw.Destination, raw.BookingSize > 1]
        )
    )[0]
    rows, labels, base, known, later = load()
    _, _, alt, allrows, _ = load(alternate=True)
    np.testing.assert_array_equal(rows, ids)
    np.testing.assert_array_equal(labels, y)
    data = (
        pd.concat([raw, extra], axis=1),
        y,
        g,
        ids,
        bill,
        age,
        key,
        valid,
        (base, alt),
    )
    r = dict(spec=sha256(REPORT / "protocol.json"), reference="59446939")
    qtest, base_test, test, old_full, new_full, r["full_audits"], r["full"] = predict(
        "full", data
    )
    r["test_changes"] = ((test >= 0.5) != (base_test >= 0.5)).sum(1).tolist()
    print("full", r["test_changes"], flush=True)
    for prefix, scope in (("fold", known), ("alt", allrows)):
        r[prefix] = {"folds": {}}
        batches = []
        for k in (4, 0, 1, 2, 3):
            tag = prefix + str(k)
            q, center, moved, _, _, a, digest = predict(tag, data)
            net = [comparison(y[q], center, p)["net"] for p in moved]
            batches.append((q, center, moved))
            r[prefix]["folds"][tag] = dict(net=net, audits=a, packet=digest)
            print(tag, net, flush=True)
        q, center, moved = (
            np.concatenate(v, axis=-1) for v in zip(*batches, strict=True)
        )
        np.testing.assert_array_equal(np.sort(q), np.flatnonzero(scope))
        for name, sel in (("overall", np.ones(len(q), bool)), ("later", later[q])):
            r[prefix][name] = {
                a: comparison(y[q[sel]], center[sel], v[sel])
                for a, v in zip(ARMS, moved, strict=True)
            }
    gains = np.array(
        [[r[s]["overall"][a]["net"] for a in ARMS] for s in ("fold", "alt")]
    )
    real, plain, sham = gains.T
    controls = (real.sum() > plain.sum() and (real > sham).any()) or (
        real.sum() > sham.sum() and (real > plain).any()
    )
    r["eligible"] = bool(
        real.min() >= 0
        and real.sum() > 0
        and r["fold"]["later"][ARMS[0]]["net"] >= 0
        and controls
        and r["test_changes"][0]
    )
    if r["eligible"]:
        freeze(
            ids[qtest],
            base_test,
            old_full[0],
            new_full[0],
            test[0],
            r,
            version="rank_first_basket_standardization",
            weight=0.5,
        )
    (REPORT / "results.json").write_text(json.dumps(r, indent=2) + "\n")
    print("eligible", r["eligible"], flush=True)


if __name__ == "__main__":
    ART.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
