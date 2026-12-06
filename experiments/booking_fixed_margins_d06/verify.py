"""Replay each frozen 2x2 table with an independent quadratic solution and verify ledger totals."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import expit, logit
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.author_ensemble_forecasts_d05.run import references
from kaggle_workflow import sha256

OUT=ROOT/"artifacts/booking_fixed_margins_d06"
REPORT=ROOT/"reports"/OUT.name


def main():
    ids,y,members,known,late=load_members(); center=members.mean(0)
    study=json.loads((REPORT/"results.json").read_text())
    verified={}
    for split in ("historical","repartitioned"):
        max_err,marg_y,marg_d=0.,0.,0.
        native=np.zeros(3,int); moved=np.zeros(3,int); native_late=np.zeros(3,int); moved_late=np.zeros(3,int)
        for tag,digest in study[split]["files"].items():
            file=OUT/(tag+".npz"); assert digest==sha256(file)
            with np.load(file) as z:
                q=z["q"];np.testing.assert_array_equal(ids[q],z["ids"])
                py,pd=expit(z["logits_y"]),expit(z["logits_d"])
                # If x=P(1,1) and theta is the cross product ratio, solve
                # (theta-1)*x^2 - (1+(theta-1)*(py+pd))*x + theta*py*pd = 0.
                theta=np.exp(z["log_or"]); b=1+(theta-1)*(py+pd)
                root=np.sqrt(b*b-4*(theta-1)*theta*py*pd)
                p11=2*theta*py*pd/(b+root)
                p01=py-p11; p10=pd-p11; p00=1-p11-p01-p10
                assert min(np.min(a) for a in (p11,p01,p10,p00))>0
                marg_y=max(marg_y,np.abs(p01+p11-py).max());marg_d=max(marg_d,np.abs(p10+p11-pd).max())
                p=np.where(z["domain"],p11/pd,p01/(1-pd))
                max_err=max(max_err,np.max(abs(p-z["p"]))); labels=y[q]
                anchor=references(tag,ids,y,center)["four_model"] if tag.startswith("alt") else center[q]
                logits=np.log(np.clip(p,1e-7,1-1e-7)/np.clip(1-p,1e-7,1-1e-7))
                v=np.vstack((anchor,expit(logit(np.clip(anchor,1e-7,1-1e-7))+.25*(logits[1:]-logits[0]))))
                native+=((p>=.5)==labels).sum(1);moved+=((v>=.5)==labels).sum(1)
                native_late+=((p[:,late[q]]>=.5)==labels[late[q]]).sum(1)
                moved_late+=((v[:,late[q]]>=.5)==labels[late[q]]).sum(1)
        for name,a,b in (("overall",native,moved),("later",native_late,moved_late)):
            s=study[split]["scores"][name]
            for j,arm in enumerate(("real","sham"),1):
                assert (a[0],a[j],b[0],b[j])==tuple(s[arm][m][k] for m in ("native","transfer") for k in ("correct_before","correct_after"))
        assert max_err<1e-10
        verified[split]=dict(max_readout_difference=float(max_err),max_y_margin_error=float(marg_y),
                             max_domain_margin_error=float(marg_d),native_correct=native.tolist(),reference_correct=moved.tolist())
    (REPORT/"quadratic_replay.json").write_text(json.dumps(dict(results_sha256=sha256(REPORT/"results.json"),checks=verified),indent=2)+"\n")


if __name__=="__main__": main()
