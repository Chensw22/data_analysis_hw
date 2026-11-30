"""Apply mixed-receipt recovery rules to the fourth scored 82.534% submission."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,ROOT,count
from audit_remaining_mixed_receipt_votes_n30 import populations
from cabin_basket_champion_n29 import source
from export_destination_and_zero_errors_n30 import NAME as PARENT
from four_tied_releases_n30 import data
from integrate_service_assignments_n30 import OUT as ASSIGN
from replicate_hidden_service_choices_n30 import OUT as HIDDEN
from verify_zero_receipt_density_n29 import sha256,validate_submission,write

NAME='proposal_n30_mixed_service_identity_evidence'
PANEL=ART/'nov30_mixed_receipt_dissent_panel'


def selection(z):
    # Accept either method after it independently repeats in two out of three fits.
    allocation=((z['receipts']>.5).sum(0)>=2).any(1)&z['population']
    h=z['hidden_votes']
    hidden=h[0]&h[1]&(h[2]|h[3])
    return (hidden|allocation)&(z['parent']<.5)


def replay(z):
    p=z['parent']
    return np.where(selection(z),1-p,p)


def paired_order_uncertainty(groups, eligible, changed, wrong):
    # Resampling whole orders preserves dependence among passengers on one booking.
    group, codes=np.unique(groups[eligible],return_inverse=True)
    delta=np.where(wrong[eligible],1,-1)*changed[eligible]
    gain=np.bincount(codes,weights=delta)
    size=np.bincount(codes)
    rng=np.random.default_rng(301121)
    samples=[]
    for _ in range(50):
        draws=rng.integers(len(group),size=(100,len(group)))
        samples.extend(100*gain[draws].sum(1)/size[draws].sum(1))
    return dict(people=int(size.sum()),orders=len(group),changed_orders=int(np.unique(codes[changed[eligible]]).size),
                paired_gain_percentage_points=float(100*gain.sum()/size.sum()),
                descriptive_95_percent_interval=np.quantile(samples,[.025,.975]).tolist())


def run():
    f,y,_,ids,folds,conf,base,masks,solo,same=data();n=len(y)
    index=pd.Index(ids)
    local,seen=populations(f,y,ids,folds,conf,base,solo,same)
    with np.load(PANEL/'aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        np.testing.assert_array_equal(z['y'],y)
        np.testing.assert_array_equal(z['scope199'][:n],local)
        np.testing.assert_array_equal(z['scope178'][:n],local&~seen.any(1))
        region=z['scope199'];tight=z['scope178'];mixed=z['mixed']
    with np.load(HIDDEN/'aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);np.testing.assert_array_equal(z['y'],y)
        hidden_votes=z['votes'];h=hidden_votes
        hidden=h[0]&h[1]&(h[2]|h[3])
        np.testing.assert_array_equal(hidden,z['primary'])
    source_scores=[]
    for tag in [*folds,'extra']:
        scores=np.zeros((len(ids),2));filled=np.zeros(len(ids),bool)
        for k in range(8):
            with np.load(ASSIGN/f'{tag}_{k}.npz') as z:
                q=index.get_indexer(z['ids'])
                assert (q>=0).all() and not filled[q].any()
                np.testing.assert_array_equal(z['labels'],y[z['t']])
                scores[q]=z['scores'][:,[2,5]];filled[q]=True
        np.testing.assert_array_equal(filled,mixed)
        source_scores.append(scores)
    receipts=np.stack(source_scores)
    majority=(receipts>.5).sum(0)>=2
    weighted=majority[:,0]&region;anon=majority[:,1]&region
    mix=weighted|anon
    result=mix|hidden
    b=base['random']
    assert not (result&(b|~same['random']|~same['ordered'])).any()
    def stats(flag):
        row={k:count(flag[:n],mask,y!=b[:n]) for k,mask in dict(all=masks['random']['all'],
                 fresh=masks['random']['new_orders'],original199=local,remaining178=tight[:n]).items()}
        row['test']=int(flag[n:].sum());return row
    detail={k:stats(v) for k,v in dict(hidden=hidden,weighted=weighted,anonymous=anon,panel_union=mix,
             both_in_panel=weighted&anon,panel_and_hidden=mix&hidden,combined=result).items()}
    single={tag:stats(((s>.5).any(1)&region)|hidden) for tag,s in zip([*folds,'extra'],receipts,strict=True)}
    net=lambda row:row['all']['fixed']-row['all']['harmed']
    selected=net(detail['panel_union'])>0 and net(detail['combined'])>0 and all(net(v)>0 for v in single.values()) and detail['panel_union']['test']>0
    uncertainty=paired_order_uncertainty(f.PassengerId.str[:4].to_numpy()[:n],masks['random']['all'],result[:n],y!=b[:n])
    report=dict(selected=selected,results=detail,individual_allocations_plus_hidden=single,order_bootstrap=uncertainty,
        method='Use the fourth scored public-best parent. Recover the 199-error mixed-receipt population on training and '
        'unlabeled test rows by exact prediction disagreement gates. Within it accept either the anonymous model or the '
        'conditional average over assignments if the same model predicts transport in two of three whole-order fits. '
        'Also allow the separately replicated original-pair-plus-extra service-identity reversion on any eligible mixed bill. '
        'The fifth-family veto for the 178-error subset is only used to quantify results. These local labels were reused.')
    print(report,flush=True)
    report_path=ROOT/'reports/nov23_matched_learning_curve/export_mixed_service_identity_evidence_n30.json'
    write(report_path,report)
    if not selected:return
    p,decision,digest=source(PARENT,f.iloc[n:])
    assert not (decision[result[n:]]).any()
    packet=dict(ids=ids[n:],parent=p,population=region[n:],receipts=receipts[:,n:],hidden_votes=hidden_votes[:,n:])
    dst=ART/NAME;dst.mkdir(exist_ok=True);model=dst/'inputs.npz'
    np.savez_compressed(model,**packet)
    pred=replay(packet)
    with np.load(model) as z:again=replay(z)
    np.testing.assert_array_equal(again,pred)
    np.testing.assert_array_equal((pred>=.5)!=decision,result[n:])
    csv=dst/'submission.csv'
    pd.DataFrame(dict(PassengerId=ids[n:],Transported=pred>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids[n:],probability=pred,reload_probability=again)).to_csv(dst/'test_probabilities.csv',index=False)
    checked=validate_submission(csv,ROOT/'data/raw/test.csv')
    duplicate=[v for v in (ROOT/'reports').glob('*/online_attempts/*.json') if json.loads(v.read_text()).get('file_sha256')==checked['sha256']]
    if duplicate:
        report.update(selected=False,already_scored=[str(v.relative_to(ROOT)) for v in duplicate])
        write(report_path,report);return
    version=NAME.removeprefix('proposal_')
    for folder in [dst,ROOT/'reports'/NAME]:
        write(folder/'selection.json',dict(version=version,**report))
        write(folder/'manifest.json',dict(**checked,version=version,training_rows=n,parents={PARENT:digest},
                 changed=detail['combined']['test'],model_sha256=sha256(model),reload_difference=0))


if __name__=='__main__':
    with threadpool_limits(1):run()
