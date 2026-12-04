"""Double only the learned-region TabICL views of public release 59326492."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_crossed_region, load_eight_region

NAME = "tabicl_learned_eight_d04"
OLD = ART / "tabicl_row_representation_d03"
OUT = ART / NAME
REPORT = ROOT / "reports" / NAME
VERSION = "rank_first_eight_learned_tabicl_regions"


def worker(tag, c):
    import torch
    from experiments.tabicl_row_representation_d03.run import estimator, four
    torch.set_num_threads(1)
    assert sha256(four.WEIGHT) == "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"
    x, y, groups, ids = four.load_manifest()
    for col in x.select_dtypes(include=["string", "object"]).columns:
        x[col] = x[col].astype(object).where(x[col].notna(), np.nan)
    ref = OLD / f"{tag}_cluster{c}.npz"
    with np.load(OLD/f"{tag}_geometry.npz") as geometry, np.load(ref) as old:
        t = geometry["support"][c]
        q = geometry["query"][geometry["assign"] == c]
        np.testing.assert_array_equal(t, old["support"])
        np.testing.assert_array_equal(q, old["query"])
        assert len(np.unique(t)) == 2048 and not np.intersect1d(groups[t],groups[q]).size
    p = np.empty(len(q))
    if len(q):
        model = estimator(8,False)
        model.fit(x.iloc[t],y[t])
        p[:] = model.predict_proba(x.iloc[q])[:,1]
    assert np.isfinite(p).all() and np.all((p>=0)&(p<=1))
    path = OUT/ref.name
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, source_sha256=sha256(ref), ids=ids[q], q=q, p=p)
    temp.replace(path)


def fold(tag, ids, y, previous, champion):
    q, old, new = [], [], []
    for c in range(6):
        path = OUT/f"{tag}_cluster{c}.npz"
        if not path.exists():
            subprocess.run([str(ROOT/".venv-tabpfn/bin/python"),"-Bu",__file__,tag,str(c)],check=True)
        with np.load(path) as fitted, np.load(OLD/path.name) as original:
            assert fitted["source_sha256"].item() == sha256(OLD/path.name)
            np.testing.assert_array_equal(fitted["ids"],ids[original["query"]])
            np.testing.assert_array_equal(fitted["q"],original["query"])
            q.append(fitted["q"]); old.append(original["p"]); new.append(fitted["p"])
    q, old, new = map(np.concatenate, (q,old,new))
    order = np.argsort(q)
    q, old, new = q[order], old[order], new[order]
    assert len(np.unique(q)) == len(q)
    with np.load(ART/"tabicl_four_view_d03"/f"{tag}_ordinary.npz") as ordinary:
        np.testing.assert_array_equal(q,ordinary["query"])
        denominator=ordinary["p"]
    np.testing.assert_array_equal(replay(previous[q],denominator,old,.5,1e-7),champion[q])
    return q, denominator, new, replay(previous[q],denominator,new,.5,1e-7)


def main():
    ids,y,champ,known,late = load_crossed_region()
    _,_,previous,_,_ = load_eight_region()
    oof = np.full(len(y),np.nan)
    report = dict(reference=59326492, folds={}, method="Keep the scored four-member ordinary control, "
                  "each frozen 2048-row regional support and each query route. Use eight native TabICL views "
                  "in the learned-coordinate local expert. All scorer settings match the original.")
    for k in (4,0,1,2,3):
        q,_,_,pred=fold(f"fold{k}",ids,y,previous,champ)
        oof[q] = pred
        obs = np.isfinite(oof)
        report["folds"][k] = comparison(y[q],champ[q],pred)
        report["all"] = comparison(y[obs],champ[:len(y)][obs],oof[obs])
        report["later"] = comparison(y[late],champ[:len(y)][late],oof[late])
        retire = k==0 and all(v["net"]<0 for v in report["folds"].values())
        if k==3:
            np.testing.assert_array_equal(known,obs)
            retire = report["all"]["net"]<=0
        report["status"] = "retired" if retire else ("eligible" if k==3 else "running")
        (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
        print(k,report["all"]["net"],report["status"],flush=True)
        if retire:
            return
    q,ordinary,learned,pred = fold("full",ids,y,previous,champ)
    np.testing.assert_array_equal(q,np.arange(len(y),len(ids)))
    report["changed_vs_59326492"] = int(((pred>=.5)!=(champ[q]>=.5)).sum())
    freeze(ids[q],previous[q],ordinary,learned,pred,report,version=VERSION)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        if len(sys.argv) == 3:
            worker(sys.argv[1],int(sys.argv[2]))
        else:
            main()
