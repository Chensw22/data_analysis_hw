"""A majority vote between the reference, compact, and full local model."""

import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from online_iteration_d11 import freeze, replay
from experiments.local_d14 import earth_transfer, trappist, service_transfer
from experiments.local_d14.roster_contrasts import (
    ART,
    CACHE,
    REPORT,
    ROOT,
    archive,
    compare,
    odds,
    profiles,
    sha256,
)

LOCAL = CACHE / "trappist.npz"
COMPACT = ART / "proposal_d14_compact/prediction_packet.npz"
LEAD = ART / "proposal_d14_trappist/prediction_packet.npz"
METHOD = "Take the median probability across the incumbent, compact and the full local model. Keep a compact flip only if the local model also changes the classification."


def vote(b, c, p):
    v = np.median([b, c, p], axis=0)
    assert np.array_equal(v >= 0.5, ((b >= 0.5) & (c >= 0.5)) | (((b >= 0.5) | (c >= 0.5)) & (p >= 0.5)))
    return v


def bins(cell, b):
    # Direction within the four populations, determined without labels.
    group = np.select([cell < 2, cell == 4, cell == 5], [0, 1, 2], default=3)
    return 2 * group + (b >= 0.5)


def counts(cell, b, p):
    flip = np.isfinite(b) & ((b >= 0.5) != (p >= 0.5))
    return np.bincount(bins(cell, b)[flip], minlength=8)


def adjust(y, cell, b, p, test_counts):
    changed = counts(cell, b, p)
    before = (b >= 0.5) == y
    after = (p >= 0.5) == y
    net = np.bincount(bins(cell, b), weights=(after.astype(int) - before) * np.isfinite(b), minlength=8)
    return dict(
        changed=int(changed.sum()),
        missing=int(test_counts[changed == 0].sum()),
        weighted=round(float((net / changed.clip(1)) @ test_counts), 3),
    )


def summary(y, g, cell, b, c, p, folds, test_counts):
    v = vote(b, c, p)
    changes = (c >= 0.5) != (b >= 0.5)
    assert not np.any(((v >= 0.5) != (b >= 0.5)) & ~changes)
    result = {}
    for label, prior in (("base", b), ("compact", c)):
        r = service_transfer.summary(g, y, prior, odds(v) - odds(prior), folds)
        result[label] = r
    mix = {k: adjust(y, cell, b, u, test_counts[k]) for k, u in (("compact", c), ("vote", v))}
    ix = np.flatnonzero(np.isfinite(b))
    control = np.where(((c >= 0.5) != (v >= 0.5)), b, c)
    result.update(mix=mix, label_only=compare(y, c, odds(control) - odds(c), ix))
    return result


def prepare(ids, cell, b):
    with np.load(LOCAL) as z:
        np.testing.assert_array_equal(z["ids"][-len(ids) :], ids)
        p = z["chosen"][-len(ids) :]
    with np.load(COMPACT) as z, np.load(LEAD) as first:
        for packet in (z, first):
            np.testing.assert_array_equal(packet["ids"], ids)
            np.testing.assert_allclose(packet["parent"], b, atol=1e-12, rtol=0)
        c = replay(z)
        lead = replay(first)
    v = vote(b, c, p)
    ct = {k: counts(cell, b, u) for k, u in (("compact", c), ("vote", v))}
    flip = (v >= 0.5) != (b >= 0.5)
    before = (c >= 0.5) != (b >= 0.5)
    assert not (flip & ~before).any()
    details = dict(
        changed=int(flip.sum()),
        removed=int((before & ~flip).sum()),
        shared_with_first=int((flip & ((lead >= 0.5) != (b >= 0.5))).sum()),
        counts={k: r.tolist() for k, r in ct.items()},
    )
    return v, ct, details


def run():
    x, y, g, ids, refs, _, blocks = trappist.load()
    n = len(y)
    cell = profiles(x, g)[0]
    base = refs["legacy"][n:]
    v, ct, test = prepare(ids[n:], cell[n:], base)
    print(test, flush=True)
    expected = json.loads((REPORT / "trappist.json").read_text())["transfer"]["validation"]
    rows = {}
    with np.load(LOCAL) as z:
        local = {k: z["chosen" if k == "mixed" else k][:n] for k in trappist.PANELS}
    for tag, k, folds, b, c, _ in earth_transfer.references(ids, x, y, g, cell, blocks):
        r = summary(y, g, cell[:n], b, c, local[k], folds, ct)
        net = expected[tag]["base"][0] - expected[tag]["compact"][0]
        assert r["base"]["net"] - r["compact"]["net"] == net
        rows[tag] = r
        print(tag, r["compact"]["net"], r["compact"]["log_gain"], flush=True)
    assert rows.keys() == expected.keys()
    prior = archive(ids[n:])
    nearest = min(int(((v >= 0.5) != p).sum()) for p in prior.values())
    assert nearest > 0 and all(
        np.any((v >= 0.5) != pd.read_csv(p).Transported)
        for p in ART.glob("proposal_d14_*/submission.csv")
        if p.parent.name != "proposal_d14_compact_vote"
    )
    evidence = dict(
        reference="59789584",
        exploratory=True,
        method=METHOD,
        sources={str(p.relative_to(ROOT)): sha256(p) for p in (LOCAL, COMPACT, LEAD)},
        fields=["over_reference", "over_compact", "log_gain_over_compact"],
        validation={
            k: [r["base"]["net"], r["compact"]["net"], r["compact"]["log_gain"]] for k, r in rows.items()
        },
        details="reports/local_d14/compact_vote.json",
    )
    packet = dict(ids=ids[n:], parent=base, old=base, new=v, weight=1.0, recipe="increment")
    name = freeze("compact_vote", packet, evidence, batch="d14")
    path = ART / name / "submission.csv"
    np.testing.assert_array_equal(pd.read_csv(path).Transported, v >= 0.5)
    test.update(proposal=name, sha256=sha256(path), nearest=nearest)
    report = dict(
        test=test,
        method=METHOD,
        limits="Screened interpolation weights and agreement rules on reused labels. Nine matched comparisons use proxy anchors. Twelve historical comparisons mix partitions, and eight omit 161 labels. Conditioning on fitted probabilities understates selection uncertainty.",
        mix="Separate up and down changes for Earth payers, Earth zero, other zero and other payers. Multiply net per flip by test counts. A composition check only. Counts differ sharply between local and test references.",
        control="Keep compact probabilities except where the vote cancels a flip. Compare with compact. The vote and this control have identical class predictions.",
        validation=rows,
    )
    (REPORT / "compact_vote.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
