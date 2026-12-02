"""Reproduce the scored combined and cluster-only Causilo context predictions."""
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cluster", action="store_true", help="Replay the scored six-cluster release 59258194")
    ids, y, probability, known, later = load_cluster() if parser.parse_args().cluster else load()
    right = (probability[:len(y)] >= .5) == y
    print(dict(known=int(known.sum()), known_correct=int(right[known].sum()),
               later=int(later.sum()), later_correct=int(right[later].sum()), verified_test=len(ids)-len(y)))
