"""Test the conditional-independence odds identity using four calibrated ICED blocks."""
import argparse
import json

import numpy as np
from scipy.special import expit,logit
import torch
from crossfit import (MANIFEST_NUMERIC,MANIFEST_STATES,OUT,REPORT,ROOT,digest,fold,layout,load,
                      manifest_features)

DEST=OUT/"blocks"
STUDY=REPORT/"blocks"
FEES=("RoomService","FoodCourt","ShoppingMall","Spa","VRDeck","TotalPaid")
H=("Age","CryoSleep","HomePlanet")
R=("Destination","VIP","Deck","CabinNumber","Side","BookingSize")
FIELDS={"h":H,"hr":H+R,"hb":H+FEES,"b":FEES}


def block_features(name,c,cat,s):
    fields=FIELDS[name]
    cols=[i for i,f in enumerate(MANIFEST_NUMERIC) if f in fields]
    vals=c[:,cols]
    mask=[j for j,i in enumerate(cols) if MANIFEST_NUMERIC[i]!="BookingSize"]
    mu=np.nanmean(vals[s],axis=0)
    sd=np.nanstd(vals[s],axis=0).clip(1e-6)
    parts=[np.nan_to_num((vals-mu)/sd),~np.isfinite(vals[:,mask])]
    offset=0
    for field,states in MANIFEST_STATES.items():
        states=[*states,"?"]
        matrix=cat[:,offset:offset+len(states)]
        offset+=len(states)
        if field not in fields:
            continue
        if field!="Deck":
            parts.append(matrix)
            continue
        assert states==list("ABCDEFGT?")
        bands=np.array([0,0,0,1,1,1,2,3,4])
        places=np.array([0,1,2,0,1,2,0,0,3])
        assert len(set(zip(bands,places,strict=True)))==len(states)
        codes=matrix.argmax(axis=1)
        parts.extend([np.eye(5)[bands[codes]],np.eye(4)[places[codes]]])
    assert offset==cat.shape[1]
    return np.column_stack(parts).astype("float32")


def complete_bookings(rows,groups,target,seed):
    available,counts=np.unique(groups[rows],return_counts=True)
    labels,all_counts=np.unique(groups,return_counts=True)
    complete=available[counts==all_counts[np.searchsorted(labels,available)]]
    order=np.random.default_rng(seed).permutation(complete)
    n=np.array([counts[np.searchsorted(available,g)] for g in order])
    selected=order[:np.searchsorted(np.cumsum(n),target)+1]
    q=rows[np.isin(groups[rows],selected)]
    assert len(q)>=target and np.sum(np.isin(groups,selected))==len(q)
    return q


def combine(h,hr,hb):
    return expit(logit(hr)+logit(hb)-logit(h))


def block_readback(tag,ids,y,out_dir):
    from crossfit import calibrated
    p={}
    source={}
    layout_ref=None
    metadata={}
    for name in FIELDS:
        path=out_dir/name/f"{tag}_calibrated.npz"
        with np.load(path) as z:
            q=z["q"]
            checks={key:z[key] for key in ("q","s","t","cal","shuffled","labels")}
            if layout_ref is None:
                layout_ref=checks
            for key in checks:
                np.testing.assert_array_equal(checks[key],layout_ref[key])
            np.testing.assert_array_equal(z["ids"],ids[q])
            np.testing.assert_array_equal(z["labels"],y[z["s"]])
            assert z["protocol"].item()==digest(STUDY/"crossfit_protocol.json")
            fit=json.loads(z["calibration"].item())
            ds=z["energy"][:,len(z["cal"]):]
            restored=np.stack([calibrated(e,v) for e,v in zip(ds,fit,strict=True)])
            np.testing.assert_array_equal(z["p"],restored)
            assert np.all((restored>0)&(restored<1))
            p[name]=restored
            source[name]=digest(path)
            metadata[name]=dict(calibrations=fit,seconds=float(z["seconds"]),peak_rss=int(z["kernel_peak_rss"]))
    p["joint"]=combine(p["h"],p["hr"],p["hb"])
    np.testing.assert_allclose(combine(p["h"],p["hr"],p["h"]),p["hr"],atol=1e-14,rtol=0)
    odds=lambda prob:prob/(1-prob)
    v=odds(p["hr"])*odds(p["hb"])/odds(p["h"])
    max_error=float(abs(p["joint"]-v/(1+v)).max())
    assert max_error<1e-13
    return layout_ref,p,dict(source=source,blocks=metadata,odds_identity_max_error=max_error)


def fit(tag,model,data,probe=False):
    ids,y,g,c,cat=data
    t,q,s,cal=layout(tag,ids,y,g,512 if probe else 2048)
    if probe:
        q=complete_bookings(q,g,96,62110)
        cal=complete_bookings(cal,g,192,62111)
    work=DEST/"probe" if probe else DEST
    for name in FIELDS:
        folder=work/name
        folder.mkdir(parents=True,exist_ok=True)
        print(tag,name,"probe" if probe else "historical/full",flush=True)
        fold(model,tag,*data,transform=lambda a,b,ix:block_features(name,a,b,ix),
             report_dir=STUDY,out_dir=folder,rows=(t,q,s,cal))
    original,p,checks=block_readback(tag,ids,y,work)
    assert np.array_equal(original["q"],q)
    if probe:
        result=dict(rows=len(q),train=len(t),calibration=len(cal),support=len(s),support_true=int(y[s].sum()),
                    held_order_count=len(np.unique(g[q])),cal_order_count=len(np.unique(g[cal])),checks=checks,
                    query_ids=ids[q].tolist(),counts={k:(((v>=.5)==y[q]).sum(1)).tolist() for k,v in p.items()})
        (STUDY/"probe.json").write_text(json.dumps(result,indent=2)+"\n")
        print("verified unweighted probe",len(q),checks["odds_identity_max_error"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("probe","historical","full"))
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    data=manifest_features()
    if args.stage!="probe":
        assert (STUDY/"probe.json").is_file()
    if args.stage=="full":
        assert json.loads((STUDY/"results.json").read_text())["release_eligible"]
    with torch.inference_mode():
        model=load()
        if args.stage=="probe":
            fit("fold4",model,data,True)
        else:
            for tag in (("full",) if args.stage=="full" else ("fold4","fold0","fold1","fold2","fold3")):
                fit(tag,model,data)
