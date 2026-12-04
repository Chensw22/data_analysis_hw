"""Evaluate exact, separately fitted Causilo contexts for individual passengers."""
import fcntl
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
ART = ROOT/"artifacts"
OUT = ART/"causilo_passenger_context_d04"
REPORT = ROOT/"reports"/OUT.name


def worker(tag):
    import torch
    from experiments.lightpfn_d02.run import load_manifest
    from kaggle_workflow import sha256
    sys.path.insert(0,str(ART/"causilo_d02/packages"))
    from causilo import CausiloClassifier
    x, y, group, ids = load_manifest()
    with np.load(OUT/f"{tag}_plan.npz") as z:
        close, uniform, ask = z["close"], z["uniform"], z["ask"]
        np.testing.assert_array_equal(ids[ask],z["ids"])
        np.testing.assert_array_equal(y[close],z["y_close"])
        np.testing.assert_array_equal(y[uniform],z["y_uniform"])
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    ckpt=ART/"causilo_d02/model.safetensors"
    model=CausiloClassifier(checkpoint_path=ckpt,device="cpu",n_estimators=4,random_state=441,
                            max_context=128,use_kv_cache=False)
    all_p=[]
    test_error=None
    for supports in (uniform,close):
        p=np.full(len(ask),np.nan)
        for start in range(0,len(ask),8):
            block=np.arange(start,min(start+8,len(ask)))
            training,queries={},{}
            for i in block:
                s=supports[i]
                assert len(np.unique(group[s]))==128 and group[ask[i]] not in group[s] and s.max()<len(y)
                classes=np.unique(y[s])
                if len(classes)==1:
                    p[i]=classes[0]
                else:
                    np.testing.assert_array_equal(classes,[0,1])
                    training[str(i)]=(x.iloc[s],y[s])
                    queries[str(i)]=x.iloc[[ask[i]]]
            if training:
                model.fit_batched(training)
                predicted=model.predict_proba_batched(queries)
                assert set(predicted)==set(queries)
                for key,probs in predicted.items():
                    assert probs.shape==(1,2) and np.isclose(probs.sum(),1.,atol=1e-5)
                    p[int(key)]=probs[0,1]
                if test_error is None:
                    key=next(iter(training))
                    separate=CausiloClassifier(checkpoint_path=ckpt,device="cpu",n_estimators=4,
                                               random_state=441,max_context=128,use_kv_cache=False)
                    separate.fit(*training[key])
                    np.testing.assert_array_equal(separate.classes_,[0,1])
                    own=separate.predict_proba(queries[key])
                    test_error=float(np.max(np.abs(own-predicted[key])))
                    np.testing.assert_allclose(own,predicted[key],rtol=1e-5,atol=5e-6)
                    del separate
        assert np.isfinite(p).all()
        all_p.append(p)
    path=OUT/f"{tag}.npz"
    tmp=path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, ids=ids[ask], p=all_p, plan_sha256=sha256(OUT/f"{tag}_plan.npz"),
                        checkpoint=sha256(ckpt), batch_difference=test_error)
    tmp.replace(path)


def forecast(tag, ids, y, parent):
    from experiments.tabpfn_v1_local_d04.run import design
    from kaggle_workflow import sha256
    _,train,q,pos,ask,close,uniform,source=design(tag,ids,y,parent)
    plan=OUT/f"{tag}_plan.npz"
    fields=dict(ids=ids[ask],ask=ask,close=close,uniform=uniform,train=ids[train],source=source,
                y_close=y[close],y_uniform=y[uniform])
    if not plan.exists():
        tmp=plan.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,**fields)
        tmp.replace(plan)
    with np.load(plan) as saved:
        for key,v in fields.items():
            np.testing.assert_array_equal(saved[key],v)
    path=OUT/f"{tag}.npz"
    if not path.exists():
        with (ART/"causilo_regional_fit.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            subprocess.run([str(ROOT/".venv-mitra/bin/python"),"-Bu",__file__,tag],check=True)
    with np.load(path) as z:
        np.testing.assert_array_equal(z["ids"],ids[ask])
        assert z["plan_sha256"].item()==sha256(plan)
        assert z["checkpoint"].item()==sha256(ART/"causilo_d02/model.safetensors")
        assert z["p"].shape==(2,len(ask)) and np.isfinite(z["p"]).all()
        null,real=np.full((2,len(q)),.5)
        null[pos],real[pos]=z["p"]
    return q,pos,null,real


if __name__=="__main__":
    for folder in (OUT,REPORT):
        folder.mkdir(exist_ok=True)
    if len(sys.argv)==2:
        worker(sys.argv[1])
    else:
        from experiments.tabpfn_v1_local_d04.run import evaluate
        with threadpool_limits(1):
            evaluate(forecast,REPORT,
                     "Fit four original Causilo 1.5 views separately for each passenger with scored probability from 0.40 to 0.60. Both 128-booking contexts come from the same learned region and contain identical counts of positive and negative training outcomes. One context uses the 128 nearest distinct bookings for that passenger, and the other uses a fixed uniform ordering. Add one quarter of the native log odds difference. Verify batched fits against a separately fitted single example.",
                     "rank_first_causilo_individual_context")
