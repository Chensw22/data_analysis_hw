"""Archive the prospective test file, then compare honest held Retro outputs to the scored forecasts."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scipy.special import xlogy, xlog1py
from experiments.booking_graph_variation_d05.export_tied_mean import load_members,MEMBERS
from experiments.frozen_export_inventory_d06.audit import decisions,inventory
from experiments.receipt_index_directions_d05.run import get_rows
from kaggle_workflow import sha256,validate_submission

OUT=ROOT/"artifacts/retro_d06"
REPORT=ROOT/"reports"/OUT.name
PROTO=REPORT/"protocol.json"
WEIGHT="7e29ba95006837583919952b98db563c2f7eaa07b7c8ac7e37e176d7f0f85c1a"


def read(tag,ids,y):
    t,q=get_rows(tag)
    rows=[];banks=[];proof=[]
    g=ids.astype("U4")
    groups,n=np.unique(g[t],return_counts=True)
    expected=[set() for _ in range(4)]
    counts=[0]*4
    for i in np.random.default_rng(82540).permutation(len(groups)):
        j=int(np.argmin(counts));counts[j]+=int(n[i]);expected[j].add(groups[i])
    for j in range(4):
        path=OUT/f"{tag}_{j}.npz"
        with np.load(path) as z:
            s=z["s"]
            for k,v in (("t",t),("q",q),("ids",ids[q]),("support",ids[s]),("labels",y[s]),
                        ("protocol",sha256(PROTO)),("weight",WEIGHT)):
                np.testing.assert_array_equal(z[k],v)
            np.testing.assert_array_equal(t[np.isin(g[t],list(expected[j]))],s)
            assert not np.intersect1d(g[s],g[q]).size
            rows.extend(s.tolist());banks.append(z["p"])
            metadata=json.loads(z["checks"].item())
            assert metadata["views"]==4 and max(metadata["uniform_public_replay_error"],metadata["reverse_public_error"])<8e-5
            proof.append(dict(sha256=sha256(path),support=len(s),**metadata))
    np.testing.assert_array_equal(np.sort(rows),np.sort(t))
    result=np.stack(banks)
    assert np.isfinite(result).all() and result.shape==(4,2,len(q))
    return q,result,proof


def full(ids,y,members):
    q,banks,proof=read("full",ids,y)
    official=pd.read_csv(ROOT/"data/official/test.csv")
    np.testing.assert_array_equal(ids[q],official.PassengerId)
    base=np.mean(members[:,q],axis=0)
    raw=banks.mean(0)
    p=.8*base+.2*raw[0]
    np.testing.assert_allclose(p,(4*base+sum(banks[:,0])/4)/5,atol=3e-16,rtol=0)
    csv=OUT/"full_replay.csv"
    if not csv.is_file():
        pd.DataFrame({"PassengerId":ids[q],"Transported":p>=.5}).to_csv(csv,index=False)
    np.testing.assert_array_equal(decisions(csv,ids[q]),p>=.5)
    m=validate_submission(csv,ROOT/"data/official/test.csv")
    packet=OUT/"full_ensemble.npz"
    if not packet.exists():
        np.savez_compressed(packet,ids=ids[q],members=members[:,q],banks=banks,p=p,protocol=sha256(PROTO))
    with np.load(packet) as z:
        np.testing.assert_array_equal(z["p"],z["members"].mean(0)*.8+z["banks"].mean(0)[0]*.2)
        np.testing.assert_array_equal(z["p"]>=.5,decisions(csv,ids[q]))
    _,existing=inventory(ids[q],datetime.now(timezone.utc))
    digest=hashlib.sha256((p>=.5).astype(np.uint8).tobytes()).hexdigest()
    local=[f.parent.name for f in (ROOT/"artifacts").glob("proposal_*/submission.csv") if np.array_equal(decisions(f,ids[q]),p>=.5)]
    record=dict(file=m,packet_sha256=sha256(packet),hard_vector_sha256=digest,changed_vs_mean=int(((base>=.5)!=(p>=.5)).sum()),
                changes_vs_each={k:int(((v>=.5)!=(p>=.5)).sum()) for k,v in zip(MEMBERS,members[:,q])},
                receipt_matches=existing.get(digest,[]),local_matches=sorted(local),banks=proof,
                first_frozen_utc=datetime.now(timezone.utc).isoformat())
    out=REPORT/"full.json"
    if out.exists():
        previous=json.loads(out.read_text())
        for k in ("file","packet_sha256","hard_vector_sha256"):
            assert record[k]==previous[k]
        return previous
    out.write_text(json.dumps(record,indent=2)+"\n")
    return record


def score(y,a,b):
    before=(a>=.5)==y;after=(b>=.5)==y
    def loss(p):
        if not len(p):return None
        p=np.clip(p,1e-7,1.-1e-7)
        return float(-(xlogy(y,p)+xlog1py(1-y,-p)).mean())
    return dict(rows=len(y),before=int(before.sum()),after=int(after.sum()),repairs=int((~before&after).sum()),
                harms=int((before&~after).sum()),net=int(after.sum()-before.sum()),before_nll=loss(a),after_nll=loss(b))


def metrics(rows,y,m,banks):
    by_bank=banks[:,:,rows]
    base=m[:,rows].mean(0)
    native,uniform=by_bank.mean(0)
    truth=y[rows]
    blend=.8*base+.2*native
    agree=np.all((by_bank[:,0]>=.5)==(native[None]>=.5),axis=0)
    opposite=(native>=.5)!=(base>=.5)
    selected=agree&opposite
    changed=(native>=.5)!=(uniform>=.5)
    return dict(native=score(truth,base,native),blend=score(truth,base,blend),
                ablated=score(truth,base,uniform),ablated_blend=score(truth,base,.8*base+.2*uniform),
                all_bank_dissent=dict(native=score(truth[selected],base[selected],native[selected]),
                                      actual_export=score(truth[selected],base[selected],blend[selected])),
                broad_dissent_by_direction={str(positive):score(truth[selected&((native>=.5)==positive)],
                                                              base[selected&((native>=.5)==positive)],
                                                              native[selected&((native>=.5)==positive)]) for positive in (True,False)},
                learned_vs_uniform_changed=score(truth[changed],uniform[changed],native[changed]),
                distinct_parent={name:{"native":score(truth,each,native),"blend":score(truth,each,blend)}
                                 for name,each in zip(MEMBERS,m[:,rows])})


def evaluate():
    ids,y,members,known,late=load_members()
    frozen=full(ids,y,members)
    n=len(y);banks=np.full((4,2,n),np.nan);folds={};sources={}
    for k in range(5):
        tag=f"fold{k}"
        q,data,proof=read(tag,ids,y)
        assert not np.isfinite(banks[:,:,q]).any()
        banks[:,:,q]=data;folds[tag]=metrics(q,y,members,banks);sources[tag]=proof
    np.testing.assert_array_equal(np.isfinite(banks).all((0,1)),known)
    entire=metrics(np.flatnonzero(known),y,members,banks)
    later=metrics(np.flatnonzero(late),y,members,banks)
    blend=entire["blend"];gd=entire["all_bank_dissent"]["native"]
    unique=not frozen["receipt_matches"] and not frozen["local_matches"] and frozen["changed_vs_mean"]>0
    worthy=(blend["net"]>0 and later["blend"]["net"]>=0) or (
        blend["net"]>=0 and blend["after_nll"]<blend["before_nll"] and gd["net"]>0)
    out=dict(protocol=sha256(PROTO),full=frozen["file"],parents=MEMBERS,overall=entire,late=later,folds=folds,sources=sources,
             unique=unique,online_candidate=bool(unique and worthy))
    (REPORT/"results.json").write_text(json.dumps(out,indent=2)+"\n")
    print("Retro",entire["native"],"blend",blend,"late",later["blend"],"raw unanimous dissent",gd,
          "full changes",frozen["changed_vs_mean"],"candidate",out["online_candidate"],flush=True)


if __name__=="__main__":
    if sys.argv[1:]==["full"]:
        ids,y,m,*_=load_members()
        result=full(ids,y,m)
        print(result["file"],result["changed_vs_mean"],flush=True)
    else:
        evaluate()
