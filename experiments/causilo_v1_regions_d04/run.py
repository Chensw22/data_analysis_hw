"""Re-fit the first Causilo release on identical regional bookings of the scored 1.5 model."""
import fcntl
import json
from pathlib import Path
import resource
import subprocess
import sys
from urllib.request import urlopen

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_crossed_region

NAME = "causilo_v1_regions_d04"
OUT, REPORT = ART/NAME, ROOT/"reports"/NAME
RELEASE = OUT/"weights"
WEIGHT = RELEASE/"model.safetensors"
REV = "94f2bd91db0737d4da59f347910662905ecb5a09"
DIGEST = "2fe50487b33ef6b4ed65d1dab1e48888b86f9ed604317a4b596fea4dd462b7f6"
REPO = "nums-ai/causilo"
VERSION = "rank_first_paired_causilo_releases"


def fetch():
    base = f"https://huggingface.co/{REPO}/resolve/{REV}"
    meta = f"https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true"
    with urlopen(meta, timeout=60) as src:
        metadata = json.load(src)
    assert metadata["sha"] == REV and metadata["gated"] is False
    entry, = [x for x in metadata["siblings"] if x["rfilename"]=="classifier/model.safetensors"]
    assert entry["lfs"]["sha256"] == DIGEST and entry["size"] == 144385448
    RELEASE.mkdir(exist_ok=True)
    for name in ("config.json","model.safetensors"):
        path = RELEASE/name
        if not path.exists():
            tmp = path.with_suffix(".part")
            with urlopen(f"{base}/classifier/{name}",timeout=180) as src, tmp.open("wb") as dst:
                while chunk := src.read(1024*1024):
                    dst.write(chunk)
            if name=="model.safetensors":
                assert sha256(tmp)==DIGEST and tmp.stat().st_size==entry["size"]
            else:
                assert json.loads(tmp.read_text())["architecture"]=="causilo-v1.0"
            tmp.replace(path)
    assert sha256(WEIGHT) == DIGEST
    info = dict(revision=REV, sha256=DIGEST, bytes=entry["size"], weight_url=f"{base}/classifier/model.safetensors",
                model_card=f"https://huggingface.co/{REPO}/blob/{REV}/README.md", config_sha256=sha256(RELEASE/"config.json"),
                pretraining="The authors report entirely synthetic pretraining, approximately 36 million tables.",
                report="https://arxiv.org/html/2609.22866v1", license="Causilo License v1.0")
    (REPORT/"release.json").write_text(json.dumps(info,indent=2)+"\n")


def sources(tag,c):
    basename = f"{tag}_cluster{c}.npz"
    plan = ART/"causilo_four_member_context_d02"/basename
    with np.load(plan) as z, np.load(ART/"causilo_eight_context_members_d03"/basename) as original:
        assert original["source_sha256"].item()==sha256(plan)
        s,q = z["train"],z["query"]
        np.testing.assert_array_equal(q,original["q"])
        return s,q,original["ids"],original["p"].astype(float),sha256(plan)


def worker(tag):
    import torch
    from experiments.lightpfn_d02.run import load_manifest
    sys.path.insert(0,str(ART/"causilo_d02/packages"))
    from causilo import CausiloClassifier
    torch.set_num_threads(2)
    x,y,g,ids = load_manifest()
    assert sha256(WEIGHT)==DIGEST
    with np.load(ART/"dec02_three_action_repair_policy/design.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids)
        allowed = np.arange(len(y)) if tag=="full" else np.flatnonzero(
            ~z["reserved"][:len(y)] & (z["folds"][0,:len(y)]!=int(tag[4:])))
    for c in range(6):
        path = OUT/f"{tag}_{c}.npz"
        if path.exists():
            continue
        s,q,qids,_,source_sha = sources(tag,c)
        np.testing.assert_array_equal(ids[q],qids)
        assert len(np.unique(s))==2048 and np.isin(s,allowed).all()
        assert not np.intersect1d(g[allowed],g[q]).size
        p = np.empty(len(q))
        if len(q):
            model = CausiloClassifier(n_estimators=8,model_version="1.0",checkpoint_path=WEIGHT,
                                      random_state=441,device="cpu",use_kv_cache=True)
            model.fit(x.iloc[s],y[s])
            np.testing.assert_array_equal(model.classes_,[0,1])
            assert model.n_features_in_==x.shape[1]
            for start in range(0,len(q),64):
                rows=q[start:start+64]
                p[start:start+len(rows)]=model.predict_proba(x.iloc[rows])[:,1]
            del model
        assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,ids=ids[q],q=q,support=ids[s],labels=y[s],p=p,source_sha256=source_sha,
                            weight_sha256=DIGEST,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
        tmp.replace(path)
        print(tag,c,len(q),flush=True)


def main():
    ids,y,champ,known,late = load_crossed_region()
    n=len(y)
    with np.load(ART/"dec02_three_action_repair_policy/design.npz") as z:
        folds=z["folds"][0,:n]
    oof=np.full((n,4),np.nan)
    report=dict(reference=59326492, method="Use the earlier Causilo 1.0 classifier with the same eight members, seed and each 2048-row regional support of 1.5. Average both regional probabilities, leaving the independent ordinary and TabICL components at their scored values. Transfer half the new-minus-old regional log odds. The pure 1.0 output is diagnostic.", gate="Stop after folds 4 and 0 if neither combined native accuracy nor combined transferred accuracy improves. Require positive transferred gain with either nonnegative late gain or at least three improving folds at five before export.",folds={})
    for k in (4,0,1,2,3,"full"):
        tag="full" if k=="full" else f"fold{k}"
        if any(not (OUT/f"{tag}_{c}.npz").exists() for c in range(6)):
            if not WEIGHT.exists():
                fetch()
            with (ART/"causilo_regional_fit.lock").open("a") as slot:
                fcntl.flock(slot,fcntl.LOCK_EX)
                subprocess.run([str(ROOT/".venv-mitra/bin/python"),"-Bu",__file__,tag],check=True)
        q=np.arange(n,len(ids)) if k=="full" else np.flatnonzero(known&(folds==k))
        new,old=(np.full(len(q),np.nan) for _ in range(2))
        for c in range(6):
            s,rows,qids,native,source_sha=sources(tag,c)
            ix=np.searchsorted(q,rows)
            np.testing.assert_array_equal(q[ix],rows)
            assert np.isnan(new[ix]).all()
            with np.load(OUT/f"{tag}_{c}.npz") as z:
                for key,expected in (("ids",ids[rows]),("ids",qids),("q",rows),("support",ids[s]),("labels",y[s])):
                    np.testing.assert_array_equal(z[key],expected)
                assert z["source_sha256"].item()==source_sha and z["weight_sha256"].item()==DIGEST
                old[ix],new[ix]=native,z["p"]
        assert np.isfinite(old).all() and np.isfinite(new).all()
        both=(old+new)/2
        updated=replay(champ[q],old,both,.5,1e-7)
        if k=="full":
            report["changed_vs_59326492"]=int(((updated>=.5)!=(champ[q]>=.5)).sum())
            freeze(ids[q],champ[q],old,both,updated,report,version=VERSION)
            return
        oof[q]=np.column_stack([old,new,both,updated])
        obs=np.isfinite(oof[:,3])
        report["folds"][k]=dict(delta=comparison(y[q],champ[q],updated),native=comparison(y[q],old,both))
        report["native"]=comparison(y[obs],oof[obs,0],oof[obs,2])
        report["v1_only"]=comparison(y[obs],oof[obs,0],oof[obs,1])
        report["all"]=comparison(y[obs],champ[:n][obs],oof[obs,3])
        report["later"]=comparison(y[late],champ[:n][late],oof[late,3])
        stop=k==0 and max(report[key]["net"] for key in ("native","all"))<=0
        if k==3:
            np.testing.assert_array_equal(known,obs)
            stop=report["all"]["net"]<=0 or (report["later"]["net"]<0 and
                                             sum(f["delta"]["net"]>0 for f in report["folds"].values())<3)
        report["status"]="retired" if stop else ("eligible" if k==3 else "running")
        (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
        print(tag,report["native"]["net"],report["all"]["net"],report["status"],flush=True)
        if stop:
            return


if __name__=="__main__":
    for folder in (REPORT, OUT):
        folder.mkdir(exist_ok=True)
    with threadpool_limits(2):
        if len(sys.argv)==2:
            worker(sys.argv[1])
        else:
            main()
