"""Compare increments from the same partner fields in TabICLv2 and in scored CatBoost."""
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scipy.special import expit,logit,xlogy,xlog1py
from scipy.stats import spearmanr
from experiments.author_ensemble_forecasts_d05.run import references
from experiments.booking_graph_variation_d05.export_tied_mean import load_members,MEMBERS
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.frozen_export_inventory_d06.audit import decisions,inventory
from scored_partner_incumbent import load as strongest
from kaggle_workflow import sha256,validate_submission
OUT=ROOT/'artifacts/tabicl_partner_fields_d06';REPORT=ROOT/'reports'/OUT.name;PROTO=REPORT/'protocol.json'
DIGEST='bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0'
ARMS=('raw','real','sham')
def rd(p):return json.loads(p.read_text())
def odds(p):return logit(p.clip(1e-7,1-1e-7))
def move(base,delta):return expit(odds(base)+.25*delta)

def packet(tag,ids,y):
    t,q=get_rows(tag)
    config=rd(REPORT/'inputs.json')
    role=OUT/f'{tag}_roles.npz'
    assert sha256(role)==config['roles'][tag]['sha256']
    with np.load(role) as z: ss=z['s']
    pp=[];proof=[]
    for i,s in enumerate(ss):
        f=OUT/f'{tag}_bank{i}.npz'
        with np.load(f) as z:
            for k,v in [('t',t),('q',q),('s',s),('ids',ids[q]),('support',ids[s]),('labels',y[s]),('arms',ARMS),
                        ('protocol',sha256(PROTO)),('weight',DIGEST),('role_sha256',sha256(role)),
                        ('features_sha256',config['feature_packet_sha256'])]:np.testing.assert_array_equal(z[k],v)
            assert not np.intersect1d(ids[t].astype('U4'),ids[q].astype('U4')).size
            info=json.loads(z['info'].item())
            assert all(info[a]['first_15_preprocessed_maxdiff']<2e-6 and info[a]['query_order_error']<3e-5 for a in ARMS)
            pp.append(z['p'])
            proof.append({'file':str(f.relative_to(ROOT)),'sha256':sha256(f),**info})
    assert not np.intersect1d(ids[ss[0]].astype('U4'),ids[ss[1]].astype('U4')).size
    np.testing.assert_array_equal(np.bincount(y[ss[0]]),np.bincount(y[ss[1]]))
    return q,np.stack(pp),proof

def measure(y,before,after):
    old=(before>=.5)==y;new=(after>=.5)==y
    def loss(p):
        if not len(p):return None
        p=p.clip(1e-7,1-1e-7)
        return -float(np.mean(xlogy(y,p)+xlog1py(1-y,-p)))
    return dict(rows=len(y),before=int(old.sum()),after=int(new.sum()),repaired=int((new&~old).sum()),
                harmed=int((~new&old).sum()),net=int(new.sum()-old.sum()),old_loss=loss(before),new_loss=loss(after))

def values(native):
    average=odds(native).mean(0)
    return average,{'real_minus_raw':average[1]-average[0],'sham_minus_raw':average[2]-average[0],
                    'real_minus_sham':average[1]-average[2]}

def full(ids,y,m,champ):
    q,v,proof=packet('full',ids,y)
    mean,delta=values(v)
    parent=champ[q]
    p=move(parent,delta['real_minus_raw'])
    raw,real,sham=np.power(v/(1-v),.5).prod(0)
    ratio=np.power(real/raw,.25)*parent/(1-parent)
    np.testing.assert_allclose(p,ratio/(1+ratio),rtol=0,atol=3e-15)
    csv=OUT/'full_replay.csv'
    if not csv.exists():pd.DataFrame({'PassengerId':ids[q],'Transported':p>=.5}).to_csv(csv,index=False)
    verify=validate_submission(csv,ROOT/'data/official/test.csv')
    np.testing.assert_array_equal(decisions(csv,ids[q]),p>=.5)
    f=OUT/'full_ensemble.npz'
    if not f.exists():
        np.savez_compressed(f,ids=ids[q],v=v,strong=parent,four=m[:,q].mean(0),p=p,protocol=sha256(PROTO))
    with np.load(f) as z:np.testing.assert_array_equal(z['p'],p)
    snapshot=REPORT/'full.json'
    if snapshot.exists():
        h=rd(snapshot);assert h['manifest']==verify and h['packet_sha256']==sha256(f)
        return h
    digest=hashlib.sha256((p>=.5).astype(np.uint8).tobytes()).hexdigest()
    _,receipt=inventory(ids[q],datetime.now(timezone.utc))
    local=[f.parent.name for f in (ROOT/'artifacts').glob('proposal_*/submission.csv') if np.array_equal(decisions(f,ids[q]),p>=.5)]
    tree_delta=4*(odds(parent)-odds(m[:,q].mean(0)))
    r=dict(manifest=verify,frozen_utc=datetime.now(timezone.utc).isoformat(),banks=proof,packet_sha256=sha256(f),
           receipt_matches=receipt.get(digest,[]),local_matches=sorted(local),changes_vs_current=int(((p>=.5)!=(parent>=.5)).sum()),
           changes_by_arm_on_current={k:int(((move(parent,d)>=.5)!=(parent>=.5)).sum()) for k,d in delta.items()},
           test_tree_vs_tabicl_delta_pearson=float(np.corrcoef(tree_delta,delta['real_minus_raw'])[0,1]))
    snapshot.write_text(json.dumps(r,indent=2)+'\n')
    return r

def evaluate(prefix,ids,y,m,current,known,late):
    v=np.full((2,3,len(y)),np.nan);four=np.full(len(y),np.nan);details={}
    with np.load(OUT/'features.npz') as f:
        genuine=f['real_booking'][:len(y)];sham=f['sham_booking'][:len(y)]
    def metrics(q):
        probs=v[:,:,q];avg,delta=values(probs);yy=y[q];ref=current[q]
        td=4*(odds(ref)-odds(four[q]))
        distinct=(genuine[q]!=sham[q]);d=delta['real_minus_raw']
        banks=odds(probs)[:,1]-odds(probs)[:,0]
        return dict(native={k:measure(yy,expit(avg[0]),expit(avg[i])) for i,k in enumerate(ARMS)},
                    native_real_vs_sham=measure(yy,expit(avg[2]),expit(avg[1])),
                    four={k:measure(yy,four[q],move(four[q],dv)) for k,dv in delta.items()},
                    champion={k:measure(yy,ref,move(ref,dv)) for k,dv in delta.items()},
                    individual_banks=[measure(yy,ref,move(ref,b)) for b in banks],
                    named_partner_different=measure(yy[distinct],ref[distinct],move(ref[distinct],d[distinct])),
                    tree_vs_tabicl=dict(pearson=float(np.corrcoef(td,d)[0,1]),spearman=float(spearmanr(td,d).statistic),
                                        same_sign_fraction=float((np.sign(td)==np.sign(d)).mean()),
                                        independent_banks_correlation=float(np.corrcoef(banks)[0,1]),
                                        independent_banks_sign_agreement=float((banks[0]*banks[1]>0).mean())))
    for i in range(5):
        name=f'{prefix}{i}';q,p,proof=packet(name,ids,y)
        assert not np.isfinite(four[q]).any()
        r=references(name,ids,y,m.mean(0));four[q]=r['scored' if prefix=='fold' else 'four_model']
        v[:,:,q]=p;details[name]=dict(metrics=metrics(q),banks=proof)
    support=known if prefix=='fold' else np.ones_like(known)
    np.testing.assert_array_equal(np.isfinite(four),support)
    return dict(overall=metrics(np.flatnonzero(support)),late=metrics(np.flatnonzero(late)),folds=details)

def main(full_only):
    ids,y,m,known,late=load_members();ids0,y0,curr,_,_=strongest()
    np.testing.assert_array_equal(ids0,ids);np.testing.assert_array_equal(y0,y)
    frozen=full(ids,y,m,curr)
    if full_only:
        print(frozen['manifest'],frozen['changes_vs_current'],flush=True);return
    other_ids,other_y,new,_,_=strongest(alternate=True)
    np.testing.assert_array_equal(other_ids,ids);np.testing.assert_array_equal(other_y,y)
    hist=evaluate('fold',ids,y,m,curr,known,late);alt=evaluate('alt',ids,y,m,new,known,late)
    gain=[v['overall']['champion']['real_minus_raw']['net'] for v in (hist,alt)]
    null=[v['overall']['champion']['sham_minus_raw']['net'] for v in (hist,alt)]
    unique=not frozen['receipt_matches'] and not frozen['local_matches'] and frozen['changes_vs_current']>0
    eligible=min(gain)>=0 and max(gain)>0 and hist['late']['champion']['real_minus_raw']['net']>=0 and any(a>b for a,b in zip(gain,null))
    payload=dict(protocol=sha256(PROTO),parents=MEMBERS,current='59446939',unique=unique,eligible=bool(eligible and unique),
                 full=frozen['manifest'],historical=hist,alternate=alt)
    (REPORT/'results.json').write_text(json.dumps(payload,indent=2)+'\n')
    print('hist,alternate before/after & controls',gain,null,'historical late',hist['late']['champion']['real_minus_raw'],
          'valid for queue',payload['eligible'],flush=True)
if __name__=='__main__':main(sys.argv[1:]==['full'])
