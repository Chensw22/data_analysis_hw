"""Repeat the preregistered 20% Retro blend on the new 59446939 reference."""
from pathlib import Path
import hashlib,json,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.booking_party_matching_d06 import run as partner
from experiments.retro_d06.evaluate import OUT,REPORT,PROTO,read,score
from experiments.frozen_export_inventory_d06.audit import decisions
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_partner_incumbent import load as load_current
VERSION="proposal_rank_first_cross_booking_partner_features"
SOURCE=ROOT/"artifacts"/VERSION
MANIFEST=ROOT/"reports"/VERSION/"manifest.json"


def reference(tag,ids,y,base):
    rawinfo=json.loads((partner.REPORT/"results.json").read_text())["fold"]["folds"][tag]
    t,q=partner.get_rows(tag)
    a,b=partner.OUT/f"{tag}.npz",partner.RAW/f"{tag}.npz"
    assert [sha256(a),sha256(b)]==[rawinfo["packet"],rawinfo["raw_packet"]]
    with np.load(a) as aug,np.load(b) as raw:
        for z in (aug,raw):
            np.testing.assert_array_equal(z["ids"],ids[q])
            np.testing.assert_array_equal(z["labels"],y[z["t"]])
            np.testing.assert_array_equal(np.sort(t),np.sort(z["t"]))
        orig=raw["p"][list(raw["arms"]).index("raw")]
        ref=replay(base[q],orig,aug["real"],.25,1e-7)
        saved=rawinfo["metrics"]["real_vs_raw"]["transfer"]
        check=score(y[q],base[q],ref)
        assert (check["repairs"],check["harms"])==(saved["fixed"],saved["harmed"])
    return q,ref


def full(ids,y,members):
    q,bank,_=read("full",ids,y)
    manifest=json.loads(MANIFEST.read_text())
    packet=SOURCE/"prediction_packet.npz"
    assert sha256(packet)==manifest["model_sha256"] and sha256(SOURCE/"submission.csv")==manifest["sha256"]
    receipts=[json.loads(p.read_text()) for p in (ROOT/"reports"/VERSION/"online_attempts").glob("*.json")]
    receipt=next(r for r in receipts if r["submission_ref"]=="59446939")
    assert receipt["evaluation"]["Public Score"]=="0.83633" and receipt["file_sha256"]==manifest["sha256"]
    with np.load(packet) as z:
        np.testing.assert_array_equal(z["ids"],ids[q]);np.testing.assert_array_equal(z["parent"],members[:,q].mean(0))
        new=replay(z["parent"],z["old"],z["new"],z["weight"].item(),z["clip"].item())
    np.testing.assert_array_equal(new>=.5,decisions(SOURCE/"submission.csv",ids[q]))
    raw=bank[:,0].mean(0)
    p=.8*new+.2*raw
    path=OUT/"full_ref59446939.npz"
    if not path.exists():
        np.savez_compressed(path,ids=ids[q],base=new,retro=raw,p=p,protocol=sha256(PROTO),reference_packet_sha256=sha256(packet))
    with np.load(path) as z:
        np.testing.assert_array_equal(z["base"],new); np.testing.assert_array_equal(z["p"],p)
    prev=decisions(OUT/"full_replay.csv",ids[q])
    return dict(rows=len(q),reference_public_score=receipt["evaluation"]["Public Score"],source_packet_sha256=sha256(packet),
                corrected_formula="0.8 * reference_59446939 + 0.2 * native_Retro",
                changed_vs_59446939=int(((p>=.5)!=(new>=.5)).sum()),different_from_original_frozen_blend=int(((p>=.5)!=prev).sum()),
                candidate_hard_vector_sha256=hashlib.sha256((p>=.5).astype(np.uint8).tobytes()).hexdigest(),packet_sha256=sha256(path))


def main(full_only=False):
    ids,y,m,known,late=load_members()
    meta=full(ids,y,m)
    if full_only:
        (REPORT/"full_ref59446939.json").write_text(json.dumps(meta,indent=2)+"\n")
        print(meta,flush=True);return
    b=np.full(len(y),np.nan);p=np.full((4,2,len(y)),np.nan)
    def audit(q):
        truth,base,raw=y[q],b[q],p[:,:,q]
        native,uniform=raw.mean(0)
        same=np.all((raw[:,0]>=.5)!=(base>=.5)[None],axis=0)
        return dict(native=score(truth,base,native),blend=score(truth,base,.8*base+.2*native),
                    ablated_blend=score(truth,base,.8*base+.2*uniform),
                    broad_dissent=score(truth[same],base[same],native[same]))
    folds={}
    for i in range(5):
        tag=f"fold{i}"
        q,value=reference(tag,ids,y,m.mean(0));qr,raw,_=read(tag,ids,y)
        np.testing.assert_array_equal(qr,q)
        b[q]=value;p[:,:,q]=raw
        folds[tag]=audit(q)
    np.testing.assert_array_equal(np.isfinite(b),known)
    cid,cy,canonical,ck,cl=load_current()
    for first,second in ((ids,cid),(y,cy),(known,ck),(late,cl),(b,canonical[:len(y)])):
        np.testing.assert_array_equal(first,second)
    with np.load(OUT/"full_ref59446939.npz") as z:
        np.testing.assert_array_equal(canonical[len(y):],z["base"])
    out=dict(reference=59446939,original_retro_protocol_sha256=sha256(PROTO),full=meta,folds=folds,
             overall=audit(np.flatnonzero(known)),late=audit(np.flatnonzero(late)))
    (REPORT/"ref59446939.json").write_text(json.dumps(out,indent=2)+"\n")
    print("supplementary",out["overall"]["blend"],out["late"]["blend"],flush=True)


if __name__=="__main__":main(sys.argv[1:]==["full"])
