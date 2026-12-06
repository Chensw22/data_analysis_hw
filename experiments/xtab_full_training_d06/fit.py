"""Expand each original XTab support to every training row in the booking-split design."""
import hashlib
import json
import math
import resource
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT/"experiments/xtab_d06"
sys.path.insert(0, str(OLD))
from run import encode, fit_predict, load_manifest
import numpy as np
import torch

ART = ROOT/"artifacts/xtab_full_training_d06"
REPORT = ROOT/"reports/xtab_full_training_d06"
CACHE = ROOT/"artifacts/xtab_d06"
DESIGN = ROOT/"artifacts/dec02_three_action_repair_policy"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(tags):
    x,y,g,ids = load_manifest()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    ART.mkdir(exist_ok=True)
    with np.load(DESIGN/"design.npz") as d:
        np.testing.assert_array_equal(d["ids"],ids)
        np.testing.assert_array_equal(d["y"],y)
        np.testing.assert_array_equal(d["group"],g)
        folds, reserved = d["folds"][0,:len(y)], d["reserved"][:len(y)]
    weights = {n:torch.load(CACHE/f"{n}.ckpt",map_location="cpu",weights_only=True)["state_dict"]
               for n in ("iter_0","iter_2k")}
    for tag in tags:
        if tag not in [f"fold{i}" for i in range(5)]+["full"]:
            raise ValueError(tag)
        cached = CACHE/f"{tag}.npz"
        with np.load(cached) as c:
            small,q = c["support"],c["query"]
            np.testing.assert_array_equal(ids[q],c["query_ids"])
            np.testing.assert_array_equal(ids[small],c["support_ids"])
            np.testing.assert_array_equal(y[small],c["support_labels"])
        inputs = [cached,DESIGN/"design.npz",OLD/"run.py",Path(__file__),REPORT/"protocol.json",
                  ROOT/"reports/xtab_d06/source.json"]
        if tag=="full":
            s=np.arange(len(y))
            np.testing.assert_array_equal(q,np.arange(len(y),len(ids)))
        else:
            i=int(tag[-1])
            archive=DESIGN/f"reserved-raw-80971_{i}_references.npz"
            inputs.append(archive)
            with np.load(archive) as z:
                s=z["train"]
                np.testing.assert_array_equal(ids,z["ids"])
                np.testing.assert_array_equal(y[s],z["y_train"])
                np.testing.assert_array_equal(s,np.flatnonzero((folds!=i)&~reserved))
                assert np.isin(q,z["query"]).all()
            assert not np.intersect1d(g[s],g[q]).size
        assert len(small)==2048 and np.isin(small,s).all()
        signature = {str(p.relative_to(ROOT)):sha(p) for p in inputs}
        sigtext=json.dumps(signature,sort_keys=True)
        dest,report=ART/f"{tag}.npz",REPORT/f"{tag}.json"
        if dest.exists() and report.exists() and json.loads(report.read_text())["signature"]==signature:
            with np.load(dest) as z:
                np.testing.assert_array_equal(z["signature"],sigtext)
                np.testing.assert_array_equal(z["support"],s)
                np.testing.assert_array_equal(z["query_ids"],ids[q])
            continue
        data,sizes=encode(x,s)
        forecasts,order_checks,timings={},{},{}
        for n,state in weights.items():
            tick=perf_counter()
            forecasts[n],order_checks[n]=fit_predict(state,data,sizes,s,y[s],q)
            timings[n]=perf_counter()-tick
            print(tag,n,round(timings[n],1),flush=True)
        temp=dest.with_suffix(".partial.npz")
        np.savez_compressed(temp,support=s,query=q,support_labels=y[s],support_ids=ids[s],query_ids=ids[q],
                            signature=sigtext,**forecasts)
        temp.replace(dest)
        result=dict(signature=signature, support=len(s),query=len(q),bookings=len(set(g[s])),
                    shared_bookings=len(set(g[s])&set(g[q])),old_steps=3*math.ceil(len(small)/32),
                    new_steps=3*math.ceil(len(s)/32),order_checks=order_checks,seconds=timings,
                    peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform=="darwin" else 1024))
        report.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main(sys.argv[1:] or ["fold4","fold0","fold1","fold2","fold3"])
