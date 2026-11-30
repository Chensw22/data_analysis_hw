"""Export repeated cabin and non-spatial interaction corrections on historical consensus failures."""
import json

import numpy as np
import pandas as pd

from age_hazard_evidence_n29 import ART,ROOT,count
from cabin_basket_champion_n29 import source
from export_destination_and_zero_errors_n30 import NAME as PARENT
from export_mixed_service_identity_evidence_n30 import paired_order_uncertainty
from replicate_pairwise_reversals_n30 import OUT as PAIR
from replicate_spatial_partition_evidence_n30 import OUT as CABIN
from tabicl_pair_evidence_n30 import OUT as ARCHIVE
from verify_zero_receipt_density_n29 import sha256,validate_submission,write

NAME='proposal_n30_persistent_cabin_and_pair_evidence'


def parts(z):
    v=z['cabin']
    # Each type of segmentation must recur in at least three fits, with one from
    # the two new allocations. A lone extreme fit cannot produce an edit.
    regional=((v.sum(0)>=3)&v[3:].any(0)).any(0)
    p=z['pair']
    interaction=(p[:3].sum(0)>=2)&p[3:].any(0)
    return regional&z['scope'],interaction&z['scope']


def replay(z):
    a,b=parts(z);p=z['parent']
    return np.where(a|b,np.where(p==.5,np.nextafter(.5,0),1-p),p)


def run():
    with np.load(ARCHIVE/'reference.npz') as z:
        ids=z['ids'];y=z['y'];b=z['incumbent'];elig=z['eligible'];known=z['all'];later=z['later']
    n=len(y);wrong=b[:n]!=y;g=np.array([i[:4] for i in ids[:n]])
    with np.load(CABIN/'aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);np.testing.assert_array_equal(z['y'],y)
        scope=z['scope'];hard=z['hard'];cabin=z['votes'][:,:2]
    with np.load(PAIR/'aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);np.testing.assert_array_equal(z['y'],y)
        np.testing.assert_array_equal(z['eligible'],elig);pair=z['votes']
    assert not (scope&~elig).any()
    packet=dict(cabin=cabin,pair=pair,scope=scope)
    geo,interaction=parts(packet);chosen=geo|interaction
    def stats(v):
        return dict(all=count(v[:n],known,wrong),later=count(v[:n],later,wrong),unrecovered=count(v[:n],hard[:n],wrong),
                    previous_positive=count(v[:n],known & b[:n],wrong),previous_negative=count(v[:n],known & ~b[:n],wrong),
                    test=int(v[n:].sum()),test_to_positive=int((v[n:]&~b[n:]).sum()))
    details={k:stats(v) for k,v in dict(geography=geo,interaction=interaction,overlap=geo&interaction,combined=chosen).items()}
    singles=[stats(scope&cabin[k].any(0)) for k in (3,4)]
    paired=paired_order_uncertainty(g,known,chosen[:n],wrong)
    net=lambda row:row['all']['fixed']-row['all']['harmed']
    pick=net(details['geography'])>0 and net(details['combined'])>=net(details['geography']) and all(net(v)>0 for v in singles) and details['combined']['test']>0
    report=dict(selected=pick,results=details,fresh_spatial_partitions=singles,order_bootstrap=paired,
                method='Within the historical 512-miss region, use shared-risk or receipt-specific cabin segmentation if '
                       'that same model supports the edit in three of five allocations including a new allocation. Also '
                       'accept previously replicated field-pair corrections on that same population. Local labels are reused.')
    path=ROOT/'reports/nov23_matched_learning_curve/export_persistent_cabin_and_pair_evidence_n30.json'
    write(path,report);print(report,flush=True)
    if not pick:return
    test=pd.read_csv(ROOT/'data/raw/test.csv')
    p,decisions,digest=source(PARENT,test)
    np.testing.assert_array_equal(test.PassengerId.to_numpy(str),ids[n:])
    np.testing.assert_array_equal(decisions[chosen[n:]],b[n:][chosen[n:]])
    packet=dict(cabin=cabin[:,:,n:],pair=pair[:,n:],scope=scope[n:],parent=p,ids=ids[n:])
    out=ART/NAME;out.mkdir(exist_ok=True);model=out/'inputs.npz'
    np.savez_compressed(model,**packet)
    predicted=replay(packet)
    with np.load(model) as z:again=replay(z)
    np.testing.assert_array_equal(again,predicted)
    np.testing.assert_array_equal((again>=.5)!=decisions,chosen[n:])
    csv=out/'submission.csv'
    pd.DataFrame(dict(PassengerId=ids[n:],Transported=predicted>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids[n:],probability=predicted,reload_probability=again)).to_csv(out/'test_probabilities.csv',index=False)
    checked=validate_submission(csv,ROOT/'data/raw/test.csv')
    assert not any(json.loads(v.read_text()).get('file_sha256')==checked['sha256'] for v in (ROOT/'reports').glob('*/online_attempts/*.json'))
    version=NAME.removeprefix('proposal_')
    for d in [out,ROOT/'reports'/NAME]:
        write(d/'selection.json',dict(version=version,**report))
        write(d/'manifest.json',dict(**checked,version=version,training_rows=n,changed=details['combined']['test'],
                                     parents={PARENT:digest},model_sha256=sha256(model),reload_difference=0))


if __name__=='__main__':run()
