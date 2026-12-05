"""Reproduce scored Causilo context predictions from their validation and competition exports."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from experiments.lightpfn_d02.combine_context_exports import VERSION, replay
from kaggle_workflow import sha256
from scored_causilo_incumbent import ART, ROOT, load as load_previous


def verified_packet(name, filename, reference, score):
    folder = ART / name
    report = ROOT / "reports" / name
    path, = (report / "online_attempts").glob("*.json")
    receipt = json.loads(path.read_text())
    assert receipt["submission_ref"] == reference
    assert receipt["evaluation"]["Status"] == "COMPLETE" and receipt["evaluation"]["Public Score"] == score
    assert receipt["file_sha256"] == sha256(folder / "submission.csv")
    packet = folder / filename
    assert sha256(packet) == json.loads((report / "manifest.json").read_text())["model_sha256"]
    return packet, pd.read_csv(folder / "submission.csv")


def load():
    ids, y, parent, known, later = load_previous()
    n = len(y)
    with np.load(ART / "causilo_spending_context_full.npz") as spending, np.load(
            ART / "causilo_cluster_context_d02/aligned.npz") as clusters:
        np.testing.assert_array_equal(ids, spending["ids"])
        np.testing.assert_array_equal(ids[:n], clusters["ids"])
        np.testing.assert_array_equal(clusters["evaluated"], known)
        local = replay(parent[:n], spending["revised"][:n], clusters["half_delta"])
    np.testing.assert_array_equal(np.isfinite(local), known)
    name = f"proposal_{VERSION}"
    packet, submitted = verified_packet(name, "context_inputs.npz", "59257434", "0.83282")
    with np.load(packet) as data:
        np.testing.assert_array_equal(data["ids"], ids[n:])
        np.testing.assert_allclose(data["anchor"], parent[n:], atol=1e-12, rtol=0)
        out = replay(data["anchor"], data["spending"], data["cluster"])
    np.testing.assert_array_equal(submitted.PassengerId, ids[n:])
    np.testing.assert_array_equal(submitted.Transported, out >= .5)
    return ids, y, np.r_[local, out], known, later


def load_cluster():
    ids, y, parent, known, later = load_previous()
    n = len(y)
    packet, submitted = verified_packet("proposal_rank_first_cluster_context", "prediction_packet.npz",
                                         "59258194", "0.83329")

    def adjust(previous, ordinary, conditioned, weight, clip):
        lp, lo, lc = (logit(np.clip(x, clip, 1. - clip)) for x in (previous, ordinary, conditioned))
        return expit(lp + weight * (lc - lo))

    with np.load(packet) as data:
        np.testing.assert_array_equal(data["ids"], ids[n:])
        np.testing.assert_allclose(parent[n:], data["parent"], atol=1e-12, rtol=0)
        weight, clip = data["weight"].item(), data["clip"].item()
        out = adjust(data["parent"], data["original"], data["conditional"], weight, clip)
    with np.load(ART / "causilo_cluster_context_d02/aligned.npz") as z:
        np.testing.assert_array_equal(ids[:n], z["ids"])
        np.testing.assert_array_equal(y, z["y"])
        np.testing.assert_array_equal(known, z["evaluated"])
        local = adjust(parent[:n], z["original"], z["conditioned"], weight, clip)
        np.testing.assert_allclose(local, z["half_delta"], atol=1.e-12, rtol=0)
        np.testing.assert_array_equal(np.isfinite(local), known)
    np.testing.assert_array_equal(submitted.PassengerId, ids[n:])
    np.testing.assert_array_equal(submitted.Transported, out >= .5)
    return ids, y, np.r_[local, out], known, later


def load_four_member():
    ids, y, parent, known, later = load_cluster()
    n = len(y)
    name = "proposal_rank_first_four_member_cluster_exploratory"
    packet, submitted = verified_packet(name, "prediction_packet.npz", "59260190", "0.83376")

    def adjust(previous, cluster4, ordinary4, cluster1, ordinary1, weight, clip):
        lp, lc4, lo4, lc1, lo1 = (logit(np.clip(p, clip, 1 - clip))
                                   for p in (previous, cluster4, ordinary4, cluster1, ordinary1))
        return expit(lp + weight * ((lc4 - lo4) - (lc1 - lo1)))

    with np.load(packet) as full:
        np.testing.assert_array_equal(full["ids"], ids[n:])
        np.testing.assert_array_equal(full["parent"], parent[n:])
        weight, clip = full["weight"].item(), full["clip"].item()
        out = adjust(parent[n:], full["cluster4"], full["ordinary4"], full["cluster1"], full["ordinary1"],
                     weight, clip)
    np.testing.assert_array_equal(submitted.PassengerId, ids[n:])
    np.testing.assert_array_equal(submitted.Transported, out >= .5)
    probabilities = pd.read_csv(ART / name / "test_probabilities.csv",
                                converters={"probability": float, "reload_probability": float})
    np.testing.assert_array_equal(probabilities.PassengerId, ids[n:])
    np.testing.assert_array_equal(probabilities.probability, out)
    np.testing.assert_array_equal(probabilities.reload_probability, out)
    with np.load(ART / "causilo_cluster_context_d02/aligned.npz") as one, np.load(
            ART / "causilo_four_member_context_d02/aligned.npz") as four:
        for key, expected in (("ids", ids[:n]), ("y", y), ("known", known), ("observed", known),
                              ("later", later), ("top", parent[:n])):
            np.testing.assert_array_equal(four[key], expected)
        np.testing.assert_array_equal(one["ids"], ids[:n])
        np.testing.assert_array_equal(one["evaluated"], known)
        local = adjust(parent[:n], four["cluster4"], four["ordinary4"], one["conditioned"], one["original"],
                       weight, clip)
        np.testing.assert_array_equal(local, four["updated"])
        np.testing.assert_array_equal(np.isfinite(local), known)
    return ids, y, np.r_[local, out], known, later


def load_eight_region():
    from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay as regional

    ids, y, parent, known, later = load_four_member()
    n = len(y)
    name = "proposal_rank_first_eight_region_four_ordinary"
    packet, official = verified_packet(name, "prediction_packet.npz", "59325896", "0.83422")
    ordinary_region = np.full(len(ids), np.nan)
    eight_region = np.full(len(ids), np.nan)
    for tag in ["fold0", "fold1", "fold2", "fold3", "fold4", "full"]:
        for cluster in range(6):
            file = f"{tag}_cluster{cluster}.npz"
            source = ART / "causilo_four_member_context_d02" / file
            with np.load(source) as old, np.load(ART / "causilo_eight_context_members_d03" / file) as new:
                query = old["query"]
                assert new["source_sha256"].item() == sha256(source)
                np.testing.assert_array_equal(query, new["q"])
                np.testing.assert_array_equal(ids[query], new["ids"])
                assert np.isnan(eight_region[query]).all()
                ordinary_region[query], eight_region[query] = old["p"], new["p"]
    with np.load(packet) as z:
        for key, expected in (("ids", ids[n:]), ("parent", parent[n:]),
                              ("old_region", ordinary_region[n:]), ("new_region", eight_region[n:])):
            np.testing.assert_array_equal(z[key], expected)
        scores = regional(parent, ordinary_region, eight_region, z["weight"].item(), z["clip"].item())
    np.testing.assert_array_equal(np.isfinite(scores[:n]), known)
    np.testing.assert_array_equal(official.PassengerId, ids[n:])
    np.testing.assert_array_equal(official.Transported, scores[n:] >= .5)
    return ids, y, scores, known, later


def load_representation():
    from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay as regional

    ids, y, parent, known, later = load_four_member()
    n = len(y)
    name = "proposal_rank_first_tabicl_row_representation"
    packet, official = verified_packet(name, "prediction_packet.npz", "59298023", "0.83376")
    with np.load(packet) as z:
        np.testing.assert_array_equal(z["ids"], ids[n:])
        np.testing.assert_array_equal(z["parent"], parent[n:])
        weight, clip = z["weight"].item(), z["clip"].item()
        test = regional(z["parent"], z["ordinary"], z["local"], weight, clip)
    np.testing.assert_array_equal(official.PassengerId, ids[n:])
    np.testing.assert_array_equal(official.Transported, test >= .5)
    full = np.full(len(ids), np.nan)
    for query, base, local in representation_contexts(ids, n, known):
        full[query] = regional(parent[query], base, local, weight, clip)
    np.testing.assert_array_equal(full[n:], test)
    np.testing.assert_array_equal(np.isfinite(full[:n]), known)
    return ids, y, full, known, later


def load_crossed_region():
    from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay as regional

    ids, y, parent, known, later = load_eight_region()
    n = len(y)
    name = "proposal_rank_first_eight_region_plus_tabicl_representation"
    packet, official = verified_packet(name, "prediction_packet.npz", "59326492", "0.83493")
    scores = np.full(len(ids), np.nan)
    with np.load(packet) as z:
        np.testing.assert_array_equal(z["ids"], ids[n:])
        np.testing.assert_array_equal(z["parent"], parent[n:])
        weight, clip = z["weight"].item(), z["clip"].item()
        for q, ordinary, expert in representation_contexts(ids, n, known):
            scores[q] = regional(parent[q], ordinary, expert, weight, clip)
            if q[0] >= n:
                np.testing.assert_array_equal(ordinary, z["old"])
                np.testing.assert_array_equal(expert, z["new"])
    np.testing.assert_array_equal(official.PassengerId, ids[n:])
    np.testing.assert_array_equal(official.Transported, scores[n:] >= .5)
    np.testing.assert_array_equal(np.isfinite(scores[:n]), known)
    return ids, y, scores, known, later


def load_label_sensitive():
    from experiments.tabicl_label_sensitive_distance_d04.replay import EXPORT, STUDY, reconstruct

    _, submitted = verified_packet(EXPORT, "prediction_packet.npz", "59334900", "0.83539")
    ids, y, scores, known, later, hashes = reconstruct()
    evidence = json.loads((ROOT / "reports" / STUDY / "replay.json").read_text())
    assert hashes == evidence["source_sha256"]
    np.testing.assert_array_equal(submitted.PassengerId, ids[len(y):])
    np.testing.assert_array_equal(submitted.Transported, scores[len(y):] >= .5)
    return ids, y, scores, known, later


def load_booking_conformity():
    from experiments.booking_conformity_ranks_d04.crossfit import mean_odds
    from experiments.booking_conformity_ranks_d04.run import OUT
    from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay as update

    name = "proposal_rank_first_crossfit_conformity_ranks"
    packet, submitted = verified_packet(name, "prediction_packet.npz", "59376537", "0.83586")
    ids, y, prior, known, later = load_label_sensitive()
    scores = np.full(len(ids), np.nan)
    with np.load(packet) as frozen, np.load(ART / "dec02_three_action_repair_policy/design.npz") as plan:
        np.testing.assert_array_equal(plan["ids"], ids)
        fold = plan["folds"][0, :len(y)]
        for k in (0, 1, 2, 3, 4, "full"):
            tag = "full" if k == "full" else f"fold{k}"
            q = np.arange(len(y), len(ids)) if k == "full" else np.flatnonzero(known & (fold == k))
            with np.load(OUT / f"{tag}.npz") as a, np.load(OUT / f"{tag}_reversed.npz") as b:
                for record in (a, b):
                    np.testing.assert_array_equal(record["ids"], ids[q])
                    np.testing.assert_array_equal(record["q"], q)
                for first, second in (("donors","donors"),("calibration","readout"),("readout","calibration")):
                    np.testing.assert_array_equal(a[first], b[second])
                old, new = (mean_odds(a[key], b[key]) for key in ("control", "real"))
            scores[q] = update(prior[q], old, new, frozen["weight"].item(), frozen["clip"].item())
            if k == "full":
                for key, expected in (("ids", ids[q]), ("parent", prior[q]), ("old", old), ("new", new)):
                    np.testing.assert_array_equal(frozen[key], expected)
    np.testing.assert_array_equal(np.isfinite(scores[:len(y)]), known)
    np.testing.assert_array_equal(submitted.PassengerId, ids[len(y):])
    np.testing.assert_array_equal(submitted.Transported, scores[len(y):] >= .5)
    return ids, y, scores, known, later


def representation_contexts(ids, n, known):
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        fold = z["folds"][0, :n]
        groups = z["group"]
    for k in (0, 1, 2, 3, 4, "full"):
        tag = k if k == "full" else f"fold{k}"
        query = np.arange(n, len(ids)) if k == "full" else np.flatnonzero(known & (fold == k))
        with np.load(ART / "tabicl_four_view_d03" / f"{tag}_ordinary.npz") as ordinary:
            np.testing.assert_array_equal(ordinary["query"], query)
            base = ordinary["p"]
        folder = ART / "tabicl_row_representation_d03"
        with np.load(folder / f"{tag}_geometry.npz") as geometry:
            np.testing.assert_array_equal(geometry["query"], query)
            routing, supports = geometry["assign"], geometry["support"]
        local = np.full(len(query), np.nan)
        for c, support in enumerate(supports):
            selected = routing == c
            assert not np.intersect1d(groups[support], groups[query]).size
            with np.load(folder / f"{tag}_cluster{c}.npz") as z:
                np.testing.assert_array_equal(z["query"], query[selected])
                np.testing.assert_array_equal(z["support"], support)
                local[selected] = z["p"]
        assert np.isfinite(local).all()
        yield query, base, local


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    versions = parser.add_mutually_exclusive_group()
    versions.add_argument("--cluster", action="store_const", const=load_cluster, dest="loader",
                          help="Replay the scored six-cluster release 59258194")
    versions.add_argument("--four-member", action="store_const", const=load_four_member, dest="loader",
                          help="Replay the scored four-member replacement 59260190")
    versions.add_argument("--representation", action="store_const", const=load_representation, dest="loader",
                          help="Replay the scored four-view TabICL representation model 59298023")
    versions.add_argument("--eight-region", action="store_const", const=load_eight_region, dest="loader",
                          help="Replay public-best eight-member regional Causilo 59325896")
    versions.add_argument("--crossed-region", action="store_const", const=load_crossed_region, dest="loader",
                          help="Replay combined Causilo and TabICL regions 59326492")
    versions.add_argument("--label-sensitive", action="store_const", const=load_label_sensitive, dest="loader",
                          help="Replay label-conditioned regional retrieval release 59334900")
    versions.add_argument("--booking-conformity", action="store_const", const=load_booking_conformity, dest="loader",
                          help="Replay cross-fitted booking conformity release 59376537")
    parser.set_defaults(loader=load)
    loader = parser.parse_args().loader
    ids, y, probability, known, later = loader()
    right = (probability[:len(y)] >= .5) == y
    summary = dict(known=int(known.sum()), known_correct=int(right[known].sum()),
                   later=int(later.sum()), later_correct=int(right[later].sum()), verified_test=len(ids)-len(y))
    if loader is load_four_member:
        with np.load(ART / "causilo_four_member_context_d02/aligned.npz") as four:
            changed = (probability[:len(y)] >= .5) != (four["top"] >= .5)
        with np.load(ART / "proposal_rank_first_four_member_cluster_exploratory/prediction_packet.npz") as full:
            test_changed = (probability[len(y):] >= .5) != (full["parent"] >= .5)
        summary.update(changed_known=int(changed[known].sum()), changed_later=int(changed[later].sum()),
                       changed_test=int(test_changed.sum()))
    print(summary)
