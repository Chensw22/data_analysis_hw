"""Evaluate the two preregistered XTab blends on the known held-out rows."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.booking_graph_variation_d05.export_tied_mean import MEMBERS, load_members
from kaggle_workflow import validate_submission

OUT = ROOT / "artifacts/xtab_d06"
REPORT = ROOT / "reports/xtab_d06"


def metrics(y, p):
    p = np.clip(p.astype(float), 1e-9, 1-1e-9)
    return dict(correct=int(((p >= .5) == y).sum()), accuracy=float(((p >= .5) == y).mean()),
                brier=float(np.mean((p-y)**2)), log_loss=float(-np.mean(y*np.log(p)+(1-y)*np.log1p(-p))))


def paired(y, p, reference):
    good, was_good = (p >= .5) == y, (reference >= .5) == y
    return dict(fixed=int((good & ~was_good).sum()), lost=int((was_good & ~good).sum()),
                net=int(good.sum()-was_good.sum()))


def measure(y, member_p, tabicl, zero, pretrained):
    center = member_p.mean(0)
    p = dict(center=center, tabicl=tabicl, zero=zero, pretrained=pretrained,
             center_zero=.8*center+.2*zero, center_pretrained=.8*center+.2*pretrained,
             tabicl_zero=.8*tabicl+.2*zero, tabicl_pretrained=.8*tabicl+.2*pretrained)
    compare = {}
    for baseline, names in (("center", ("zero", "pretrained", "center_zero", "center_pretrained")),
                            ("tabicl", ("tabicl_pretrained", "tabicl_zero")),
                            ("zero", ("pretrained",)), ("center_zero", ("center_pretrained",))):
        for name in names:
            compare[f"{name}_vs_{baseline}"] = paired(y, p[name], p[baseline])
    four_good = (member_p >= .5) == y
    subsets = {}
    for name, mask in (("four_unanimously_wrong", ~four_good.any(0)), ("four_unanimously_correct", four_good.all(0)),
                       ("four_disagree", four_good.any(0) & ~four_good.all(0))):
        subsets[name] = dict(rows=int(mask.sum()), correct={key:int(((values[mask]>=.5)==y[mask]).sum())
                              for key, values in p.items()}, versus_center={key:paired(y[mask], p[key][mask], center[mask])
                              for key in ("center_zero","center_pretrained")})
    return dict(rows=len(y), metrics={n:metrics(y,v) for n,v in p.items()}, paired=compare, subsets=subsets)


def replay(eligible, ids, y, members):
    packet = OUT/"full.npz"
    if not eligible or not packet.is_file():
        return {}
    result = {}
    with np.load(packet) as z:
        rows = z["query"]
        np.testing.assert_array_equal(rows, np.arange(len(y), len(ids)))
        np.testing.assert_array_equal(z["query_ids"], ids[rows])
        center = members[:,rows].mean(0)
        for name in eligible:
            p = .8*center+.2*z[name]
            dest = OUT / f"full_{name}_mix20.csv"
            pd.DataFrame(dict(PassengerId=ids[rows], Transported=p>=.5)).to_csv(dest,index=False)
            with np.load(packet) as again:
                restored = .8*np.mean(members[:,again["query"]], axis=0)+.2*again[name]
            np.testing.assert_array_equal(p, restored)
            csv = pd.read_csv(dest, dtype={"PassengerId":str})
            np.testing.assert_array_equal(csv.PassengerId, ids[rows])
            np.testing.assert_array_equal(csv.Transported, restored >= .5)
            result[name] = dict(manifest=validate_submission(dest, ROOT/"data/official/test.csv"),
                                changes_vs_tied_mean=int(np.sum((restored>=.5)!=(center>=.5))),
                                csv=str(dest.relative_to(ROOT)), full_packet_sha256=hashlib.sha256(packet.read_bytes()).hexdigest())
    return result


def main():
    ids, y, members, known, late = load_members()
    all_p = np.full((3,len(y)),np.nan)
    fold = np.full(len(y),-1)
    for i in range(5):
        with np.load(OUT/f"fold{i}.npz") as z:
            q = z["query"]
            np.testing.assert_array_equal(z["query_ids"],ids[q])
            assert (fold[q] == -1).all()
            fold[q] = i
            all_p[:,q] = [z[n] for n in ("tabicl","iter_0","iter_2k")]
    np.testing.assert_array_equal(fold>=0,known)
    np.testing.assert_array_equal(fold==4,late)
    np.testing.assert_array_equal(np.isfinite(all_p).all(0),known)
    with np.load(OUT/"pilot.npz") as z:
        q = z["query"]
        np.testing.assert_array_equal(z["query_ids"],ids[q])
        np.testing.assert_array_equal(z["outcomes"],y[q])
        np.testing.assert_array_equal(fold[q],3)
        pilot_fitted = measure(y[q], members[:,q], z["tabicl"], z["iter_0"], z["iter_2k"])
        pilot = np.zeros(len(y), dtype=bool)
        pilot[q] = True
        with np.load(OUT/"fold3.npz") as full3:
            assert np.isin(z["support"],full3["support"]).all()
    masks = {"excluding_pilot":known & ~pilot, "all":known,"pilot_overlap_retrained":pilot,
             "late":late, "fold3_excluding_pilot":(fold==3) & ~pilot}
    masks.update({f"fold{i}":fold==i for i in range(5)})
    scope = {name:measure(y[m],members[:,:len(y)][:,m],*(p[m] for p in all_p)) for name,m in masks.items()}
    eligible = []
    for ckpt, key in (("iter_0","center_zero_vs_center"),("iter_2k","center_pretrained_vs_center")):
        nets = [scope[n]["paired"][key]["net"] for n in ("excluding_pilot","all","late")]
        if nets[0] > 0 and nets[1] > 0 and nets[2] >= 0:
            eligible.append(ckpt)
    summary = dict(members=MEMBERS, protocol_sha256=hashlib.sha256((REPORT/"full_protocol.json").read_bytes()).hexdigest(),
                   scopes=scope, isolated_512_support_pilot=pilot_fitted, eligible=eligible,
                   local_exports=replay(eligible,ids,y,members))
    (REPORT/"evaluation.json").write_text(json.dumps(summary,indent=2)+"\n")
    print({name:[s["paired"][key]["net"] for key in ("center_zero_vs_center","center_pretrained_vs_center",
                                                     "center_pretrained_vs_center_zero")]
           for name,s in scope.items()},eligible)


if __name__ == "__main__":
    main()
