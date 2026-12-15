"""Separate downstream versions from hard vote and late-rule differences on the test roster."""

import json
import numpy as np
import pandas as pd
from scipy.special import logit
from threadpoolctl import threadpool_limits
from experiments.local_d15.vote_bridge import ROOT, et, sv, equal, fr, kv
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay as adjust
from online_iteration_d11 import replay

PROTOCOL = "87dfd618"
KEYS = (
    "rank_first_crossfit_conformity_ranks",
    "rank_first_tied_probability_mean",
    "rank_first_cross_booking_partner_features",
    "d11_antithetic_feature_signs",
    "d12_second_category_order_reversed",
    "d13_neighborhood",
)


def sequence(ids):
    probs = []
    digests = {}
    for i, name in enumerate(KEYS):
        folder = "proposal_" + name
        path = ROOT / "artifacts" / folder
        record = json.loads((ROOT / "reports" / folder / "manifest.json").read_text())
        packet = path / "prediction_packet.npz"
        assert fr.cv.b.sha256(packet) == record["model_sha256"]
        assert fr.cv.b.sha256(path / "submission.csv") == record["sha256"]
        digests[name] = record["model_sha256"]
        with np.load(packet) as z:
            equal(z["ids"], ids)
            if i == 1:
                members = z["members"]
                equal(members[0], probs[0])
                p = members.mean(0)
            else:
                if i > 1:
                    # The two category variants are alternatives, both based on the partner model.
                    parent = 2 if i in (3, 4) else i - 1
                    equal(z["parent"], probs[parent])
                if i in (3, 4):
                    # These two updates apply to individual members, then restore the partner term.
                    equal(z["members"], members)
                if i in (0, 2):
                    p = adjust(z["parent"], z["old"], z["new"], z["weight"].item(), z["clip"].item())
                else:
                    p = replay(z)
        csv = pd.read_csv(path / "submission.csv")
        equal(csv.PassengerId, ids)
        equal(csv.Transported, p >= 0.5)
        probs.append(p)
    return np.stack(probs), digests


def metrics(row, ref, active, scope):
    return dict(
        all=int((row != ref).sum()),
        earth_zero=int(((row != ref) & active).sum()),
        extra=int((row & ~ref & scope).sum()),
        missing=int((~row & ref & scope).sum()),
    )


def run():
    x, y, g, ids = fr.cv.b.load_manifest()
    t, q = sv.get_rows("full")
    equal(t, np.arange(len(y)))
    equal(q, np.arange(len(y), len(ids)))
    assert not np.intersect1d(g[t], g[q]).size
    use = fr.cv.at.profiles(x, g)[0][q] == 4
    order = ids[q]
    p, hashes = sequence(order)
    eta, raw, _ = sv.layers("full", ids, y, t, q)
    vote = sv.binary_vote.official_vote(order)
    rebuilt = sv.reference(eta, vote)
    equal(rebuilt >= 0.5, p[0] >= 0.5)
    inner = et.refits(None, "test", x, y, g, ids, np.zeros(len(q), int), raw)
    names, ref = fr.four_choice.scored()
    equal(names, order)
    official = ref >= 0.5
    np.testing.assert_allclose(p[-1], kv.late_transfer.official(order), rtol=0, atol=1e-12)
    protect = (p[-1] >= 0.5) != official
    equal(protect.sum(), 34)
    assert fr.cv.b.sha256(fr.CACHE) == json.loads((fr.cv.REPORT / "full_roster.json").read_text())["sha256"]
    with np.load(fr.CACHE) as z:
        equal(z["ids"], order)
        stages = np.stack([z[k] for k in et.STAGES])
        scope = use & (z["ranked"] >= 0.5) & (z["combined"] < 0.5) & ~protect
    equal(scope.sum(), 109)
    fold = np.zeros(len(q), int)
    early = p >= 0.5
    late = np.stack([et.decisions(fold, stages, inner, b)[0] >= 0.5 for b in p])
    for b, d in zip(p, late, strict=True):
        check = kv.independent(logit(b) - np.log(2.0), b, stages, inner, True)[0]
        equal(check, d)
    final = np.where(protect, official, late)
    scores = {}
    for k, name in enumerate(KEYS):
        scores[name] = dict(
            raw=metrics(early[k], official, use, scope),
            after_late=metrics(late[k], official, use, scope),
            protected=metrics(final[k], official, use, scope),
            late_changes=int((early[k] != late[k]).sum()),
        )
    for tag, mask in [("earth_zero", use), ("scope", scope)]:
        diff = (final != official) & mask
        for j, name in enumerate(KEYS[1:], 1):
            fixed = diff[0] & diff[j - 1] & ~diff[j:].any(0)
            scores[name]["resolved_" + tag] = int(fixed.sum())
        unresolved = diff[0] & diff[-1]
        assert sum(v.get("resolved_" + tag, 0) for v in scores.values()) + unresolved.sum() == diff[0].sum()
        print(tag, diff.sum(1), flush=True)
    first = scores[KEYS[0]]["after_late"]
    equal([first["earth_zero"], first["extra"], first["missing"]], [5, 1, 1])
    equal(final[-1], official)
    report = dict(
        protocol=PROTOCOL,
        hashes=hashes,
        version_parents=dict(zip(KEYS, [None, KEYS[0], KEYS[1], KEYS[2], KEYS[2], KEYS[4]], strict=True)),
        protected=int(protect.sum()),
        protected_earth_zero=int(protect[use].sum()),
        scores=scores,
        limits="No test outcomes. Resolution follows version order. The sign and category variants share the partner base. Protected means forcing the 34 archived changes after the late rule, solely to account for version differences. The remaining training rows do not thereby acquire held-out predictions.",
    )
    (fr.cv.REPORT / "vote_downstream.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
