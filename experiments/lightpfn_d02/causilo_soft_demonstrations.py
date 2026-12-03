"""Compare honest teacher-smoothed context labels to matched shuffled smoothing."""
import gc
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit
import torch

from run import DESIGN, ROOT, load_manifest, model_factory
sys.path.insert(0, str(ROOT))
from scored_context_incumbent import load_four_member
from experiments.causilo_four_member_context_d02.full_contrast import measure

STUDY = "causilo_soft_demonstrations_d03"
SAMPLE = 1024
COUNT = 16


def allocations(labels, teacher, paid, seed):
    positive = np.rint(COUNT * (.75 * labels + .25 * teacher)).astype(int)
    rng = np.random.default_rng(seed)
    sham = positive.copy()
    for target in (0, 1):
        for has_bill in (False, True):
            group = (labels == target) & (paid == has_bill)
            sham[group] = rng.permutation(positive[group])
            assert np.array_equal(np.sort(sham[group]), np.sort(positive[group]))
    return dict(hard=COUNT*labels, informed=positive, shuffled=sham)


def score(model, x, source, query, positive):
    # The two possible labels receive a combined frequency of 16 per passenger.
    rows = np.repeat(source, 2)
    labels = np.tile([0, 1], len(source))
    counts = np.column_stack((COUNT-positive, positive)).ravel()
    keep = counts > 0
    model.fit(x.iloc[rows[keep]], labels[keep], sample_count=counts[keep])
    return np.concatenate([model.predict_proba(x.iloc[q])[:, 1]
                           for q in np.array_split(query, (len(query)+127)//128)]).astype(float)


def main():
    torch.set_num_threads(2)
    make = model_factory("causilo")
    from causilo.v1_5.data.context_sampling import sample_context_rows
    ids, y, best, known, later = load_four_member()
    x, labels, group, roster = load_manifest()
    np.testing.assert_array_equal(roster, ids)
    np.testing.assert_array_equal(labels, y)
    n = len(y)
    paid = x[["RoomService","FoodCourt","ShoppingMall","Spa","VRDeck"]].gt(0).any(axis=1).to_numpy()
    art, report = ROOT/"artifacts"/STUDY, ROOT/"reports"/STUDY
    for d in (art, report):
        d.mkdir(exist_ok=True)
    result = dict(reference=59260190, subject_count=SAMPLE, row_frequency=COUNT,
                  protocol="Mix 75% observed label and 25% out-of-booking teacher probability. "
                           "All arms give each passenger exactly 16 votes; negative/positive counts sum to 16. "
                           "Shuffle soft labels within outcome and paid groups as a control. Primary transfer is "
                           "one-half the log-odds difference between informed and shuffled probabilities. "
                           "Expand if both direct transfer and controlled transfer are nonnegative in the later fold "
                           "and controlled gains are positive over the two pilot folds.",
                  folds={}, status="running")
    with np.load(DESIGN/"design.npz") as d:
        np.testing.assert_array_equal(ids, d["ids"])
        fold, reserved = d["folds"][0,:n], d["reserved"][:n]
    for k in (4, 0, 1, 2, 3):
        with np.load(DESIGN/f"reserved-raw-80971_{k}_references.npz") as z:
            t = z["train"]
            np.testing.assert_array_equal(ids,z["ids"])
            np.testing.assert_array_equal(t,np.flatnonzero(~reserved & (fold!=k)))
            np.testing.assert_array_equal(y[t],z["y_train"])
            teacher = z["train_scores"].mean(axis=1)
            bank = z["bank"][t]
            for b in np.unique(bank):
                assert not np.isin(group[t[bank==b]],group[t[bank!=b]]).any()
        q = np.flatnonzero(known & (fold==k))
        assert not np.isin(group[t],group[q]).any()
        if k==4:
            np.testing.assert_array_equal(q, np.flatnonzero(later))
        ix = sample_context_rows(len(t),SAMPLE,seed=441,member_index=0,labels=labels[t])
        source = t[ix]
        scores = {}
        allocated = allocations(labels[source],teacher[ix],paid[source],6127+k)
        for tag, positive in allocated.items():
            file = art/f"fold{k}_{tag}.npz"
            if not file.exists():
                model = make()
                p = score(model,x,source,q,positive)
                np.savez_compressed(file, ids=ids[q], source=source, positive=positive, p=p)
                del model
                gc.collect()
            with np.load(file) as z:
                np.testing.assert_array_equal(z["ids"],ids[q])
                np.testing.assert_array_equal(z["source"],source)
                np.testing.assert_array_equal(z["positive"],positive)
                scores[tag] = z["p"]
        odds = lambda p: logit(np.clip(p,1e-7,1-1e-7))
        info = scores["informed"]
        metrics = {}
        for tag in ("hard","shuffled"):
            metrics["raw_vs_"+tag] = measure(y[q],scores[tag],info)
            update = expit(odds(best[q]) + .5*(odds(info)-odds(scores[tag])))
            metrics["transfer_vs_"+tag] = measure(y[q],best[q],update)
        result["folds"][k] = metrics
        print(k,metrics["transfer_vs_shuffled"], flush=True)
        if k==0:
            late = result["folds"][4]
            if (min(late["transfer_vs_hard"]["net"],late["transfer_vs_shuffled"]["net"])<0 or
                sum(m["transfer_vs_shuffled"]["net"] for m in result["folds"].values())<=0):
                result["status"] = "stopped_after_pilot"
        if k==3:
            result["status"] = "complete"
        (report/"results.json").write_text(json.dumps(result,indent=2)+"\n")
        if result["status"]=="stopped_after_pilot":
            break


if __name__ == "__main__":
    main()
