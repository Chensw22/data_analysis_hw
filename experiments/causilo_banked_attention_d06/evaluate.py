"""Evaluate native caches on held bookings and export eligible full-roster predictions."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from experiments.author_ensemble_forecasts_d05.run import references
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.lightpfn_d02.run import load_manifest
from experiments.new_foundation_models_d05.run import design
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256

OUT = ROOT / "artifacts/causilo_banked_attention_d06"
REPORT = ROOT / "reports" / OUT.name
PROTOCOL = REPORT / "protocol.json"
FEE = ["RoomService", "Spa", "VRDeck", "FoodCourt", "ShoppingMall"]


def packet(tag, ids, y, paid):
    _, q, s, source = design(tag, ids, y)
    pth = OUT/f"{tag}.npz"
    details = json.loads((REPORT / f"{tag}.json").read_text())
    assert sha256(pth) == details["sha256"]
    with np.load(pth) as z:
        for key, expected in (("q", q), ("s", s), ("ids", ids[q]), ("support", ids[s]), ("labels", y[s]),
                              ("source", sha256(source)), ("real", paid[s]), ("protocol", sha256(PROTOCOL))):
            np.testing.assert_array_equal(z[key], expected)
        for label in (0,1):
            hit = y[s] == label
            assert z["real"][hit].sum() == z["sham"][hit].sum()
        for name, r in details["audit"].items():
            assert r["reordered_error"] < 5e-5 and r["errors_by_layer"][0] < 8e-5
            assert (max(r["errors_by_layer"]) < 8e-5) == (name == "intact")
        p = z["p"].astype(float)
    assert p.shape == (3, len(q)) and ((p >= 0) & (p <= 1)).all()
    return q, p, details["sha256"]


def assess(tags, ids, y, paid, center, late):
    packed = {}
    for t in tags:
        q, p, digest = packet(t, ids, y, paid)
        ref = references(t, ids, y, center)["four_model"] if t.startswith("alt") else center[q]
        moved = replay(ref, p[0], p[1:], .25, 1e-7)
        packed[t] = (q, p, ref, moved, digest)
    q = np.concatenate([v[0] for v in packed.values()])
    assert len(q) == len(np.unique(q))
    p = np.concatenate([v[1] for v in packed.values()], axis=1)
    ref = np.concatenate([v[2] for v in packed.values()])
    moved = np.concatenate([v[3] for v in packed.values()], axis=1)
    r = {"files": {t:v[-1] for t,v in packed.items()}}
    for label, mask in (("all", np.ones(len(q), bool)), ("later", late[q]), ("paid", paid[q]), ("unpaid", ~paid[q])):
        if not mask.any():
            continue
        r[label] = {name: {"native":comparison(y[q][mask],p[0,mask],p[j,mask]),
                           "transfer":comparison(y[q][mask],ref[mask],moved[j-1,mask])}
                    for j,name in ((1,"real"),(2,"sham"))}
    return r, q


def main(stage):
    ids, y, m, known, late = load_members()
    x, labels, _, roster = load_manifest()
    np.testing.assert_array_equal(ids, roster)
    np.testing.assert_array_equal(y, labels)
    paid = (x[FEE].to_numpy(float) > 0).any(1)
    center = m.mean(0)
    if stage == "full":
        for completed in ("historical","alternate"):
            previous = json.loads((REPORT/f"{completed}.json").read_text())
            assert previous["qualifies"] and previous["protocol"] == sha256(PROTOCOL)
        q, p, dig = packet(stage, ids, y, paid)
        np.testing.assert_array_equal(q, np.arange(len(y),len(ids)))
        pred = replay(center[q],p[0],p[1],.25,1e-7)
        freeze(ids[q],center[q],p[0],p[1],pred,dict(protocol=sha256(PROTOCOL),full_native=dig,
               historical=sha256(REPORT/"historical.json"),alternate=sha256(REPORT/"alternate.json")),
               version="rank_first_banked_causilo_attention", weight=.25)
        return
    prefix = "alt" if stage == "alternate" else "fold"
    tags = [f"{prefix}{k}" for k in ((4,0) if stage == "pilot" else range(5))]
    report, q = assess(tags,ids,y,paid,center,late)
    if stage != "pilot":
        np.testing.assert_array_equal(np.sort(q),np.flatnonzero(known) if stage == "historical" else np.arange(len(y)))
    real, sham = (report["all"][a] for a in ("real","sham"))
    rn, sn = real["native"], sham["native"]
    strict_native = (rn["after_log_loss"] < min(sn["after_log_loss"],rn["before_log_loss"]) or rn["net"] > max(0,sn["net"]))
    transfer = real["transfer"]["net"] > max(0,sham["transfer"]["net"])
    qualifiers = (strict_native or transfer) if stage == "pilot" else (
        transfer and (stage == "alternate" or report["later"]["real"]["transfer"]["net"] >= 0)
        and (rn["net"] > 0 or rn["after_log_loss"] < rn["before_log_loss"]))
    report.update(protocol=sha256(PROTOCOL), stage=stage, qualifies=qualifiers)
    (REPORT/f"{stage}.json").write_text(json.dumps(report,indent=2)+"\n")
    print(stage, "native",rn["net"],sn["net"],"transfer",real["transfer"]["net"],sham["transfer"]["net"],"qualifies",qualifiers)


if __name__ == "__main__":
    assert len(sys.argv) == 2 and sys.argv[1] in ("pilot","historical","alternate","full")
    main(sys.argv[1])
