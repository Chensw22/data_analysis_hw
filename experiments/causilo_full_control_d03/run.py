"""Replace only the ordinary four-member control in the scored retrieval adjustment."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from kaggle_workflow import sha256
from scored_context_incumbent import load_four_member, verified_packet

ART = ROOT / "artifacts"
REPORT = ROOT / "reports/causilo_full_control_d03"
PARENT = "proposal_rank_first_four_member_cluster_exploratory"
DEFAULT = "proposal_rank_first_causilo_default"
CLIP = 1e-7
WEIGHT = .5


def replace(parent, sampled, full):
    def odds(a):
        return logit(np.clip(a, CLIP, 1-CLIP))
    return expit(odds(parent) + WEIGHT*(odds(sampled)-odds(full)))


def comparison(y, before, after):
    good = (before >= .5) == y
    updated = (after >= .5) == y
    return dict(rows=len(y), correct_before=int(good.sum()), correct_after=int(updated.sum()),
                fixed=int((~good & updated).sum()), harmed=int((good & ~updated).sum()),
                net=int(updated.sum()-good.sum()), before_log_loss=float(log_loss(y,before)),
                after_log_loss=float(log_loss(y,after)))


def fold_statistics(y,parent,sampled,full,expert):
    return dict(replacement_vs_59260190=comparison(y,parent,replace(parent,sampled,full)),
                full_control_vs_sampled_control=comparison(y,sampled,full),
                expert_vs_sampled_control=comparison(y,sampled,expert),
                expert_vs_full_control=comparison(y,full,expert),expert_vs_champion=comparison(y,parent,expert))


def load_validation(ids,y,known):
    n = len(y)
    directory = ART/"causilo_four_member_context_d02"
    full_dir = ART/"causilo_full_d02"
    with np.load(directory/"aligned.npz") as four, np.load(full_dir/"aligned.npz") as aligned:
        np.testing.assert_array_equal(four["ids"],ids[:n])
        np.testing.assert_array_equal(four["known"],known)
        np.testing.assert_array_equal(aligned["ids"],ids)
        sampled, expert, full = four["ordinary4"], four["cluster4"], aligned["causilo_full"][:n]
    with np.load(ART/"dec02_three_action_repair_policy/design.npz") as design:
        np.testing.assert_array_equal(design["ids"],ids)
        np.testing.assert_array_equal(design["y"],y)
        fold = design["folds"][0]
        reserved = design["reserved"][:n]
        groups = design["group"]
    for k in range(5):
        t = np.flatnonzero(~reserved & (fold[:n] != k))
        q = np.flatnonzero((fold[:n]==k) & known)
        all_queries = np.flatnonzero(fold == k)
        assert not np.intersect1d(groups[t],groups[all_queries]).size
        with np.load(directory/f"fold{k}_ordinary.npz") as small, np.load(full_dir/f"fold{k}.npz") as large:
            np.testing.assert_array_equal(small["train"], t)
            np.testing.assert_array_equal(large["train"], t)
            np.testing.assert_array_equal(small["query"], q)
            np.testing.assert_array_equal(large["ids"], ids[all_queries])
            np.testing.assert_array_equal(sampled[q], small["p"])
            np.testing.assert_array_equal(full[q], large["p"][np.searchsorted(all_queries,q)])
        covered = np.zeros(n,bool)
        for c in range(6):
            with np.load(directory/f"fold{k}_cluster{c}.npz") as local:
                sub, ask = local["train"],local["query"]
                assert len(np.unique(sub))==2048 and np.isin(sub,t).all() and np.isin(ask,q).all()
                assert not covered[ask].any()
                covered[ask]=True
                np.testing.assert_array_equal(local["p"],expert[ask])
        np.testing.assert_array_equal(np.flatnonzero(covered),q)
    return sampled,full,expert,fold[:n]


def load_test(ids,n):
    fullset = ROOT/"reports/causilo_fullfit_d02/manifest.json"
    metadata = json.loads(fullset.read_text())
    assert (metadata["train_rows"],metadata["test_rows"],metadata["members"],metadata["seed"])==(n,len(ids)-n,4,441)
    full_csv = ART/"causilo_fullfit_d02/full_fit_probabilities.csv"
    aligned = ART/"causilo_full_d02/aligned.npz"
    for path in [aligned,full_csv,ROOT/"data/official/train.csv",ROOT/"data/official/test.csv"]:
        assert sha256(path)==metadata["files_sha256"][str(path.relative_to(ROOT))]
    manifest = json.loads((ROOT/"reports"/DEFAULT/"manifest.json").read_text())
    assert sha256(fullset)==manifest["full_fit_manifest_sha256"]
    default_packet,_ = verified_packet(DEFAULT,"prediction_packet.npz","59254533","0.83048")
    source = pd.read_csv(full_csv)
    np.testing.assert_array_equal(source.PassengerId,ids[n:])
    with np.load(default_packet) as default:
        np.testing.assert_array_equal(default["ids"],ids[n:])
        full = default["raw"]
        np.testing.assert_allclose(full,source.probability,rtol=0,atol=2e-15)
    cluster_packet,_ = verified_packet(PARENT,"prediction_packet.npz","59260190","0.83376")
    directory = ART/"causilo_four_member_context_d02"
    with np.load(cluster_packet) as cluster, np.load(directory/"full_ordinary.npz") as ordinary:
        np.testing.assert_array_equal(cluster["ids"],ids[n:])
        np.testing.assert_array_equal(ordinary["train"],np.arange(n))
        np.testing.assert_array_equal(ordinary["query"],np.arange(n,len(ids)))
        sampled, expert = cluster["ordinary4"], cluster["cluster4"]
        np.testing.assert_array_equal(ordinary["p"],sampled)
        for c in range(6):
            idx = np.flatnonzero(cluster["assignment"]==c)
            with np.load(directory/f"full_cluster{c}.npz") as model:
                np.testing.assert_array_equal(model["train"],cluster["selected"][c])
                np.testing.assert_array_equal(model["query"],idx+n)
                np.testing.assert_array_equal(model["p"],expert[idx])
    return sampled, full, expert


def run():
    ids,y,parent,known,later = load_four_member()
    n=len(y)
    sampled,full,expert,fold = load_validation(ids,y,known)
    report = dict(reference=59260190, weight=WEIGHT, clip=CLIP,
                  formula="logit(parent)+0.5*(logit(ordinary4_sampled)-logit(ordinary4_full))",
                  folds={}, slices={})
    for k in range(5):
        take=known & (fold==k)
        report["folds"][str(k)] = fold_statistics(y[take],parent[:n][take],sampled[take],full[take],expert[take])
    for tag,take in [("all",known),("early",known & ~later),("later",later)]:
        report["slices"][tag] = fold_statistics(y[take],parent[:n][take],sampled[take],full[take],expert[take])
    sampled_test,full_test,expert_test = load_test(ids,n)
    original=parent[n:]
    p=replace(original,sampled_test,full_test)
    b,old=p>=.5,original>=.5
    report["test"]=dict(rows=len(p),changed=int((b!=old).sum()),to_true=int((b & ~old).sum()),to_false=int((~b & old).sum()),
                        sampled_full_disagreements=int(((sampled_test>=.5)!=(full_test>=.5)).sum()),
                        expert_sampled_disagreements=int(((expert_test>=.5)!=(sampled_test>=.5)).sum()),
                        expert_full_disagreements=int(((expert_test>=.5)!=(full_test>=.5)).sum()))
    REPORT.mkdir(exist_ok=True)
    (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report["slices"]["all"]["replacement_vs_59260190"],report["test"])


if __name__=="__main__":
    run()
