"""Fit the authors' GRANDE hard-tree module with leaf-specific or tree-wide pooling weights."""
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import urlopen

import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.lightpfn_d02.run import load_manifest
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.xrfm_d02.evaluate import encode
from kaggle_workflow import sha256
from scored_context_incumbent import ART,load_label_sensitive

OUT=ART/"grande_leaf_weight_d04"
REPORT=ROOT/"reports"/OUT.name
REV="db79c86060f06c15f46c3bfb9207dc30c3cb91ae"
FILES={"GRANDE/model.py":"2dc74a9d733ee83173e9cb008d38a6737906a0d6e803bd6b9c172ad4f5fde508",
       "GRANDE/_utils.py":"e5f1e93b232fab50b4f2ecc8ff29cd7f3e585776a3d5bbb045f462d39b798478",
       "LICENSE":"c433b2b805878f09d67ab901d67ee26168779f39ec192dabc414b5ccfc7ab99a"}


def source():
    directory=OUT/"grande_source"
    directory.mkdir(exist_ok=True)
    for filename,digest in FILES.items():
        path=directory/Path(filename).name
        if not path.exists():
            url=f"https://raw.githubusercontent.com/s-marton/GRANDE/{REV}/{filename}"
            with urlopen(url,timeout=45) as stream:
                data=stream.read()
            assert hashlib.sha256(data).hexdigest()==digest
            path.write_bytes(data)
        assert sha256(path)==digest
    sys.path.insert(0,str(OUT))
    from grande_source.model import GRANDE_Module
    return GRANDE_Module


def train_model(model_type,table,y,train,conditional):
    model=model_type(number_of_variables=table.shape[1],number_of_classes=2,objective="binary",device="cpu",
                     depth=4,n_estimators=48,dropout=.2,selected_variables=.8,
                     data_subset_fraction=1.,batch_size=192,random_seed=441)
    with torch.no_grad():
        means=model.estimator_weights.mean(dim=1,keepdim=True).clone()
        model.estimator_weights.copy_(means.expand_as(model.estimator_weights))
    optimizer=torch.optim.Adam([dict(params=[model.estimator_weights],lr=.005),
                                dict(params=[model.split_values,model.split_index_array,model.leaf_classes_array],lr=.01)])
    m=torch.from_numpy(table)
    targets=torch.as_tensor(y,dtype=torch.long)
    model.eval()
    with torch.no_grad():
        initial=model(m[train[:23]]).clone()
    rng=np.random.default_rng(441)
    for epoch in range(24):
        model.train()
        torch.manual_seed(1649+epoch)
        for rows in np.array_split(rng.permutation(train),int(np.ceil(len(train)/192))):
            optimizer.zero_grad(set_to_none=True)
            logits=model(m[rows])
            loss=torch.nn.functional.cross_entropy(logits,targets[rows])
            loss.backward()
            if not conditional:
                # Each leaf gets exactly the same update within a tree. The trees'
                # relative weights and all thresholds, variables and votes can learn.
                g=model.estimator_weights.grad
                g.copy_(g.mean(dim=1,keepdim=True).expand_as(g))
            optimizer.step()
    model.eval()
    with torch.no_grad():
        spread=float(model.estimator_weights.std(dim=1).mean())
        if conditional:
            assert spread>1e-5
        else:
            assert spread<1e-7
    return model,initial.numpy(),spread


def fit(model_type,table,y,train,q,conditional):
    model,initial,spread=train_model(model_type,table,y,train,conditional)
    m=torch.from_numpy(table)
    values=[]
    with torch.no_grad():
        for start in range(0,len(q),256):
            x=m[q[start:start+256]]
            logits=model(x)
            paths,weights=model.routing(x)
            votes=(paths*model.leaf_classes_array.unsqueeze(0)).sum(dim=2)
            manual=(votes*weights).sum(dim=1)
            torch.testing.assert_close(manual,logits[:,1],atol=2e-6,rtol=2e-5)
            torch.testing.assert_close(-manual,logits[:,0],atol=2e-6,rtol=2e-5)
            values.append(logits.softmax(dim=1)[:,1].numpy())
    return np.concatenate(values),initial,spread


def main():
    torch.set_num_threads(1)
    model_type=source()
    ids,y,champ,known,later=load_label_sensitive()
    frame,truth,groups,roster=load_manifest()
    np.testing.assert_array_equal(y,truth)
    np.testing.assert_array_equal(ids,roster)
    n=len(y)
    oof=np.full((3,n),np.nan)
    report=dict(reference=59334900, folds={},
                source=f"https://github.com/s-marton/GRANDE/tree/{REV}",paper="https://openreview.net/forum?id=XEFWBxi075",
                source_files_sha256=FILES,license="MIT",torch_version=torch.__version__,
                method="Train the authors' PyTorch GRANDE network on each eligible training pool. Compare learned leaf-specific estimator weights with retrained tree-wide weights by projecting each tree's weight gradient onto its constant vector. Both start with identical logits and use the same features, 48 hard depth-four trees, dropout, training order and 24 epochs. Verify both outputs against the authors' independent routing API. Transfer a quarter of the conditional-versus-tree-wide log-odds contrast to the scored parent.",
                gate="Stop at two folds if both native and transferred accuracy fail to improve. Require positive five-fold native and transferred gains with a nonnegative late fold or three positive folds.")
    for k in (4,0,1,2,3,"full"):
        tag="full" if k=="full" else f"fold{k}"
        geom=ART/"tabicl_row_representation_d03"/f"{tag}_geometry.npz"
        with np.load(geom) as z:
            train,q=z["train"],z["query"]
        assert not np.isin(groups[train],groups[q]).any()
        matrix,_=encode(frame,train)
        assert np.isfinite(matrix).all()
        p=[]
        initials=[]
        for mode in ("tree","leaf"):
            path=OUT/f"{tag}_{mode}.npz"
            if not path.exists():
                values,init,spread=fit(model_type,matrix,y,train,q,mode=="leaf")
                temp=path.with_suffix(".tmp.npz")
                np.savez_compressed(temp,q=q,ids=ids[q],train=ids[train],labels=y[train],p=values,
                                    source=REV,initial=init,mean_leaf_weight_sd=spread,mode=mode)
                temp.replace(path)
            with np.load(path) as z:
                for key,value in (("q",q),("ids",ids[q]),("train",ids[train]),("labels",y[train]),("source",REV),("mode",mode)):
                    np.testing.assert_array_equal(z[key],value)
                p.append(z["p"])
                initials.append(z["initial"])
        np.testing.assert_array_equal(*initials)
        assert np.isfinite(p).all()
        score=replay(champ[q],p[0],p[1],.25,1e-7)
        if k=="full":
            report["changed_vs_59334900"]=int(((score>=.5)!=(champ[q]>=.5)).sum())
            freeze(ids[q],champ[q],p[0],p[1],score,report,version="rank_first_grande_instance_weights",weight=.25)
            return
        oof[:,q]=[p[0],p[1],score]
        obs=np.isfinite(oof[2])
        report["folds"][k]=comparison(y[q],champ[q],score)
        report["native"]=comparison(y[obs],oof[0,obs],oof[1,obs])
        report["all"]=comparison(y[obs],champ[:n][obs],oof[2,obs])
        report["later"]=comparison(y[later],champ[:n][later],oof[2,later])
        gains=[report[j]["net"] for j in ("native","all")]
        stop=k==0 and max(gains)<=0
        if k==3:
            np.testing.assert_array_equal(obs,known)
            positive=sum(f["net"]>0 for f in report["folds"].values())
            stop=min(gains)<=0 or (report["later"]["net"]<0 and positive<3)
        report["status"]="retired" if stop else ("eligible" if k==3 else "running")
        (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
        print(tag,gains,report["status"],flush=True)
        if stop:
            return


if __name__=="__main__":
    for directory in (OUT,REPORT):
        directory.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
