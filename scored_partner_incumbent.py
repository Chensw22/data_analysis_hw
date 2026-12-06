"""Replay Kaggle submission 59446939 and its matching held-booking predictions."""

import json
import numpy as np
from experiments.author_ensemble_forecasts_d05.run import references
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, ROOT, verified_packet

NAME = "proposal_rank_first_cross_booking_partner_features"


def load(alternate=False):
    """Return roster IDs, outcomes, held and test probabilities, held mask and later cohort."""
    packet, submitted = verified_packet(NAME, "prediction_packet.npz", "59446939", "0.83633")
    meta = json.loads((ROOT / "reports" / NAME / "selection.json").read_text())
    ids, y, members, known, late = load_members()
    center, n = members.mean(0), len(y)
    with np.load(packet) as z:
        weight, clip = z["weight"].item(), z["clip"].item()
        assert weight == meta["transfer_weight"] == .25
        np.testing.assert_array_equal(z["ids"], ids[n:])
        np.testing.assert_array_equal(z["parent"], center[n:])
        test = replay(z["parent"], z["old"], z["new"], weight, clip)
    np.testing.assert_array_equal(submitted.PassengerId, ids[n:])
    np.testing.assert_array_equal(submitted.Transported, test >= .5)
    prefix = "alt" if alternate else "fold"
    scope = np.ones_like(known) if alternate else known
    local = np.full(n, np.nan)
    for tag, fingerprints in meta["partitions"][prefix]["fold_packet_sha256"].items():
        t, q = get_rows(tag)
        paths = [ART / folder / (tag + ".npz") for folder in ("booking_party_matching_d06", "catboost_cabin_graph_d06")]
        assert [sha256(p) for p in paths] == fingerprints
        with np.load(paths[0]) as partner, np.load(paths[1]) as raw:
            for bank in (partner, raw):
                np.testing.assert_array_equal(bank["q"], q)
                np.testing.assert_array_equal(bank["ids"], ids[q])
                np.testing.assert_array_equal(np.sort(bank["t"]), np.sort(t))
                np.testing.assert_array_equal(bank["labels"], y[bank["t"]])
            base = references(tag, ids, y, center)["four_model"] if alternate else center[q]
            before = raw["p"][raw["arms"].tolist().index("raw")]
            assert np.isnan(local[q]).all()
            local[q] = replay(base, before, partner["real"], weight, clip)
    np.testing.assert_array_equal(np.isfinite(local), scope)
    for name, mask in (("overall", scope), ("later", late)):
        expected = meta["partitions"][prefix][name]["real_vs_raw"]["transfer"]["correct_after"]
        assert np.sum((local[mask] >= .5) == y[mask]) == expected
    return ids, y, np.r_[local, test], scope, late
