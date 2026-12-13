"""Transfer the complete local model to compact, with matched and historical replays."""

import json
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.local_d14.priority import (
    ART,
    ROOT,
    REPORT,
    CACHE,
    NAMES,
    REPORT_FILE,
    profiles,
    prepare,
    components,
    audit,
    schedule_inputs,
    schedule,
    collect,
    adjustments,
    odds,
    variants,
    compare,
    sha256,
    archive,
    replay,
    freeze,
)
from experiments.local_d14.fare_peers import load, PANELS
from experiments.local_d14.block_priority import proposals, refit
from experiments.local_d14.block_validation import BLOCK_DIR, WIDTH, predictions, shifts
from experiments.zone_d14.assess import paired

SOURCE = CACHE / "fare_peers.npz"
DETAILS = REPORT / "selective_full.json"
WEIGHT = 0.75
METHOD = "From compact move 75 percent of the remaining logit gap to the full fare_peers prediction. For Earth payers take only positive gaps. For all other passengers take only negative gaps."


def change(base, target, cell, weight=WEIGHT, rule="wide"):
    gap = odds(target) - odds(base)
    up = (cell < 2) & (gap > 0)
    down = (cell >= 2) & (gap < 0)
    masks = dict(wide=up | down, dual=up | ((cell == 2) & down), earth=up, opposite=~(up | down))
    return weight * np.where(masks[rule], gap, 0.0)


def evaluate(y, g, cell, vs, p, folds):
    q = vs["compact"]
    delta = change(q, p, cell)
    after = expit(odds(q) + delta)
    ix = np.flatnonzero(np.isfinite(q))
    np.testing.assert_array_equal(np.sort(np.concatenate(folds)), ix)
    outside = np.all([(v >= 0.5) == (q >= 0.5) for v in vs.values()], axis=0)
    out = {}
    for key, v in vs.items():
        d = odds(after) - odds(v)
        row = compare(y, v, d, ix)
        row["by_fold"] = [compare(y, v, d, j)["net"] for j in folds]
        assert sum(row["by_fold"]) == row["net"]
        row["interval"] = paired(g, y, v, d)["interval"]
        row["block_interval"] = paired((g - 1) // WIDTH, y, v, d)["interval"]
        out[key] = row
    out["outside"] = compare(y, q, delta, ix[outside[ix]])
    controls = dict(
        replace=odds(p) - odds(q), balanced=odds(vs["balanced"]) - odds(q) + change(vs["balanced"], p, cell)
    )
    for k in ("dual", "earth", "opposite"):
        controls[k] = change(q, p, cell, rule=k)
    for a in (0.5, 0.625, 0.875, 1.0):
        controls[str(a)] = change(q, p, cell, a)
    out["against_compact"] = {k: list(compare(y, q, d, ix).values())[2:] for k, d in controls.items()}
    return out


def legacy(ids, x, y, g, cell, bases, parts, region):
    features = components(x, y, g, ids, cell)
    inputs = schedule_inputs(ids, g, y, x, bases, parts, ("fold", "alt"))
    bases["rerouted"] = audit()[1]
    models = {s: collect(s, ids, g, y, cell, bases[s], parts) for s in inputs}
    expected = json.loads(REPORT_FILE.read_text())["validation"]
    for key, src in (("fold", "fold"), ("rerouted", "fold"), ("alt", "alt")):
        base = bases[key]
        d = schedule(base, region[src], *inputs[src])
        d["20"] = adjustments(base, models[src])["20"]
        tag = "legacy" if src == "fold" else "alternate"
        terms = [v[0][tag] for v in features]
        opts = variants(d, inputs[src][1], odds(region[src]) - odds(base), terms)
        for k in NAMES:
            row = compare(y, base, opts[k], np.flatnonzero(np.isfinite(base)))
            assert all(expected[key][k][v] == row[v] for v in row)
        yield key, dict(base=base, **{k: expit(odds(base) + opts[k]) for k in NAMES}), parts[src]


def matched(ids, x, y, g, cell, blocks):
    n = len(y)
    for tag in ("fresh", "block"):
        inner = [(t, q, y[t] - d) for key, t, q, d, w in blocks if key == tag]
        folds = [q for _, q, _ in inner]
        if tag == "fresh":
            with np.load(CACHE / "aligned.npz") as z, np.load(CACHE / "payer_age.npz") as a:
                for source in (z, a):
                    np.testing.assert_array_equal(ids, source["ids"])
                gl, region = [z[k][:n] for k in ("global_pair", "regional")]
                expert = np.where(cell[:n] < 2, z["ranked"][:n], np.nan)
                prior = a["aligned"][:n]
            use = schedule_inputs(ids, g, y, x, dict(fresh=prior), dict(fresh=folds), ["fresh"])["fresh"]
        else:
            gl, region, expert, _ = predictions(x, y, g, ids, cell, blocked=True)
            with np.load(BLOCK_DIR / "comparison.npz") as z:
                prior = z["payer_age"]
            use, _ = refit(x, y, g, ids)
        d, _ = shifts(x, y, g, ids, cell, inner)
        for label, base in dict(global_pair=gl, blend=(gl + region) * 0.5, payer_age=prior).items():
            opts = proposals(base, region, expert, use, d)
            if tag == "block" or label == "payer_age":
                expected = (
                    json.loads((REPORT / "block_priority.json").read_text())["validation"][label]
                    if tag == "block"
                    else json.loads(REPORT_FILE.read_text())["validation"]["aligned"]
                )
                for k in NAMES:
                    row = compare(y, base, opts[k], np.arange(n))
                    assert all(row[v] == expected[k][v] for v in row)
            vs = dict(base=base, **{k: expit(odds(base) + opts[k]) for k in NAMES})
            yield tag + "_" + label, vs, folds, "aligned" if tag == "fresh" else "block"


def export(ids, base, cell, p, report):
    sources = [SOURCE, REPORT_FILE]
    old = {}
    for k in NAMES:
        path = ART / f"proposal_d14_{k}/prediction_packet.npz"
        with np.load(path) as z:
            np.testing.assert_array_equal(z["ids"], ids)
            np.testing.assert_allclose(base, z["parent"], rtol=0, atol=1e-12)
            old[k] = replay(z)
        sources.append(path)
    q = old["compact"]
    change_now = change(q, p, cell)
    final = expit(odds(q) + change_now)
    labels = final >= 0.5
    flip = labels != (base >= 0.5)
    prior = archive(ids)
    nearest = min(int(np.sum(labels != v)) for v in prior.values())
    assert nearest > 0 and all(
        not np.array_equal(labels, pd.read_csv(file).Transported)
        for file in ART.glob("proposal_d14_*/submission.csv")
        if file.parent.name != "proposal_d14_compact_wide"
    )
    outside = np.all([(v >= 0.5) == (base >= 0.5) for v in old.values()], axis=0)
    report["test"] = dict(
        changed=int(flip.sum()),
        novel=int((flip & outside).sum()),
        nearest_previous=nearest,
        changes_by_cell=np.bincount(cell[flip], minlength=6).tolist(),
        distances={k: int(np.sum(labels != (v >= 0.5))) for k, v in old.items()},
        sensitivity={
            str(w): int(np.sum((odds(q) + change(q, p, cell, w) >= 0) != labels))
            for w in (0.5, 0.625, 0.875, 1.0)
        },
    )
    rows = report["validation"]
    assert len(rows) == 18 and all(
        v[k]["net"] > 0 and v[k]["log_gain"] > 0 for v in rows.values() for k in ("base", "compact")
    )
    evidence = dict(
        reference="59789584",
        exploratory=True,
        method=METHOD,
        sources={str(path.relative_to(ROOT)): sha256(path) for path in sources},
        validation={k: [v["base"]["net"], v["compact"]["net"]] for k, v in rows.items()},
        fields=["net_over_reference", "net_over_compact"],
        details=str(DETAILS.relative_to(ROOT)),
    )
    packet = dict(ids=ids, parent=base, old=base, new=final, weight=1.0, recipe="increment")
    name = freeze("compact_wide", packet, evidence, batch="d14")
    csv = ART / name / "submission.csv"
    np.testing.assert_array_equal(pd.read_csv(csv).Transported, labels)
    report["test"].update(proposal=name, sha256=sha256(csv))


def run():
    x, y, g, ids, _, _, blocks = load()
    n = len(y)
    roster, groups, truth, _, bases, splits, region = prepare()
    for a, b in [(ids, roster), (g, groups), (y, truth)]:
        np.testing.assert_array_equal(a, b)
    cell = profiles(x, g)[0]
    with np.load(SOURCE) as z:
        for k, v in dict(ids=ids, y=y, group=g).items():
            np.testing.assert_array_equal(z[k], v)
        local = {k: z["chosen" if k == "mixed" else k] for k in PANELS}
    for p in local.values():
        np.testing.assert_allclose(p[n:], local["mixed"][n:], rtol=0, atol=1e-12)
    report = dict(
        method=METHOD,
        weight=WEIGHT,
        limits="Exploratory comparison of signs, scopes, parent and weights on the same labels. Historical and rerouted use 8532 people with potential cross-fold calibration effects. The alternate uses 8693. These three replays combine different training partitions with fixed rules. The other six comparisons match all components within their own folds. Intervals resample fixed predictions and exclude selection uncertainty. The 18 comparisons are correlated.",
        controls="Net and log likelihood gain vs compact. Outside restricts to rows unchanged by both prior proposals.",
        validation={},
    )

    def record(label, vs, folds, k):
        r = evaluate(y, g[:n], cell[:n], vs, local[k][:n], folds)
        report["validation"][label] = r
        print(label, r["base"]["net"], r["compact"]["net"], r["compact"]["log_gain"], r["outside"]["net"])

    for key, vs, folds in legacy(ids, x, y, g, cell, bases, splits, region):
        for k in PANELS:
            record(key + "_" + k, vs, folds, k)
    for key, vs, folds, k in matched(ids, x, y, g, cell, blocks):
        record(key, vs, folds, k)
    export(ids[n:], bases["test"], cell[n:], local["mixed"][n:], report)
    DETAILS.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["test"])


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
