"""Apply a rule from an officially scored release to the larger historical-disagreement population."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,ROOT,count
from export_mixed_service_identity_evidence_n30 import paired_order_uncertainty
from receipt_conditioned_destination_n30 import OUT as ROUTE,proposals
from tabicl_pair_evidence_n30 import OUT as ARCHIVE

OUT=ART/'nov30_extend_scored_destination_rule'
REPORT=ROOT/'reports/nov23_matched_learning_curve/extend_scored_destination_rule_n30.json'
TAGS=('random','ordered','replicate')


def run():
    with np.load(ART/'nov30_release_and_protocol_disagreement/aligned.npz') as z:
        ids=z['ids'];y=z['y'];b=z['reference'];district=z['other_common'];known=z['known'];later=z['later']
    with np.load(ARCHIVE/'reference.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);np.testing.assert_array_equal(z['y'],y);conf=z['conf']
    with np.load(ART/'proposal_n30_destination_and_zero_errors/inputs.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids[len(y):]);frozen=z['route'];previous=z['eligible']
    f=pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(f.PassengerId.to_numpy(str),ids)
    idx=pd.Index(ids);n=len(y);g=f.PassengerId.str[:4].to_numpy();sign=np.where(b,-1.,1.)
    available=district&f.Destination.notna().to_numpy()
    votes={};all_scores=[]
    for j,tag in enumerate(TAGS):
        raw=np.full((len(ids),4),np.nan)
        for k in range(8):
            with np.load(ROUTE/f'{tag}_{k}.npz') as z:
                t=z['t'];q=idx.get_indexer(z['ids'])
                assert np.isnan(raw[q]).all() and (q>=0).all() and not np.isin(g[t],g[q]).any()
                np.testing.assert_array_equal(z['labels'],y[t]);raw[q]=z['scores']
        assert np.isfinite(raw).all()
        np.testing.assert_array_equal(raw[n:,2],frozen[j])
        # Original controls keep the observed route but scramble the training
        # route within comparable passengers to test whether it adds evidence.
        votes[tag]=proposals(raw,b,conf,available)
        all_scores.append(raw)
    bank=list(votes.values())
    votes['majority']={k:np.stack([v[k] for v in bank]).sum(0)>=2 for k in bank[0]}
    votes['unanimous']={k:np.stack([v[k] for v in bank]).all(0) for k in bank[0]}
    assert not (votes['majority']['conditioned'][n:]&previous).any()
    def measure(v):
        return dict(all=count(v[:n],known,y!=b[:n]),later=count(v[:n],later,y!=b[:n]),
                    earlier=count(v[:n],known&~later,y!=b[:n]),test=int(v[n:].sum()))
    out={tag:{k:measure(v) for k,v in plans.items()} for tag,plans in votes.items()}
    out['majority_intervals']={k:paired_order_uncertainty(g[:n],known,v[:n],y!=b[:n]) for k,v in votes['majority'].items()}
    out['method']='Reapply the already scored receipt-conditioned destination likelihood to a distinct deployable population. '
    out['method']+='Hold the confidence threshold and each source, sham control and booking fit fixed. All incumbents agree '
    out['method']+='in this population. Verify original test likelihoods byte-for-byte and exclude all existing majority edits.'
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,reference=b,confidence=conf,eligible=available,scores=np.stack(all_scores))
    REPORT.write_text(json.dumps(out,indent=2)+'\n')
    print({k:[v['conditioned'],v['stronger_than_sham']] for k,v in out.items() if k in (*TAGS,'majority','unanimous')},flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run()
