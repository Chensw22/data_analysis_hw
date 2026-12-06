"""Combine only same-direction, source-specific real-versus-sham evidence on disjoint orders."""
from pathlib import Path
import hashlib
import json
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit,logit
from threadpoolctl import threadpool_limits
from experiments.booking_graph_variation_d05.export_tied_mean import load_members,MEMBERS
from experiments.cubist_case_residual_d06 import run as cub
from experiments.booking_fixed_margins_d06 import run as fm
from experiments.causilo_class_attention_d06 import evaluate as att
from experiments.causilo_full_control_d03.run import comparison
from experiments.lightpfn_d02.run import load_manifest
from experiments.receipt_index_directions_d05.run import get_rows,teacher
from kaggle_workflow import sha256

REPORT=ROOT/'reports/native_contrast_concordance_d06'
OUT=ROOT/'artifacts'/REPORT.name
PROTO=REPORT/'protocol.json'
FILES=ROOT/'artifacts'
PAIRS=((0,1),(0,2),(1,2))
def rd(p): return json.loads(Path(p).read_text())
def odds(p): return logit(np.clip(p,1e-7,1-1e-7))


def read(tag,ids,y,base,permute_cell):
    t,q=get_rows(tag)
    assert not np.intersect1d(ids[t].astype("U4"),ids[q].astype("U4")).size
    checked={}
    cp=cub.OUT/f"{tag}.npz"
    ch=sha256(cp); checked['cubist']=ch
    cr=rd(cub.REPORT/'results.json')
    assert ch==(cr['export']['full_model_sha256'] if tag=='full' else cr['folds'][tag]['sha256'])
    prior,hs=teacher(tag,ids,t,q)
    with np.load(cp) as c:
        for k,v in [('t',t),('q',q),('ids',ids[q]),('labels',y[t]),('protocol',sha256(cub.PROTOCOL)),
                    ('prior',prior[len(t):]),('teacher_hashes',hs)]:
            np.testing.assert_array_equal(c[k],v)
        assert not np.intersect1d(ids[t[c['half']]].astype("U4"),ids[t[~c['half']]].astype("U4")).size
        _,a=cub.readout(base[q],c['prior'],c['p'])
    fp=fm.OUT/f"{tag}.npz"; checked['fixed_margins']=sha256(fp)
    fr=rd(fm.REPORT/'results.json')
    if tag!='full':
        assert checked['fixed_margins']==fr['historical' if tag.startswith('fold') else 'repartitioned']['files'][tag]
    with np.load(fp) as z:
        for k,v in [('t',t),('q',q),('ids',ids[q]),('labels',y[t]),('protocol',sha256(fm.REPORT/'protocol.json'))]:
            np.testing.assert_array_equal(z[k],v)
        rebuilt=fm.probs(z['logits_y'],z['logits_d'],z['log_or'],z['domain'])
        np.testing.assert_array_equal(z['p'],rebuilt)
        if tag!='full': assert z['source'].item()==sha256(fm.bridge.OUT/f"{tag}.npz")
    ap=att.OUT/f"{tag}.npz"; ar=att.OUT/f"{tag}_readout.npz"
    checked['attention']=sha256(ap); checked['attention_readout']=sha256(ar)
    if tag.startswith("fold"):
        ar_report=rd(att.REPORT/'readout_fold4_fold0_fold1_fold2_fold3.json')['folds'][tag]
        assert checked['attention_readout']==ar_report['readout_sha256']
    assert checked['attention']==rd(att.REPORT/f"{tag}_native.json")['sha256']
    with np.load(ap) as z,np.load(ar) as u:
        for k in ('cal','s','q','ids'):np.testing.assert_array_equal(z[k],u[k])
        np.testing.assert_array_equal(z['q'],q)
        s=z['s'];cal=z['cal'];ask=np.r_[cal,q]
        for k,v in [('ids',ids[ask]),('support',ids[s]),('labels',y[s]),('protocol',sha256(att.PROTOCOL))]:
            np.testing.assert_array_equal(z[k],v)
        np.testing.assert_array_equal(cal,att.calibration_rows(t,s,ids))
        expected_sham=y[s].astype(bool).copy();rng=np.random.default_rng(61552)
        cell=permute_cell[s]
        for h in np.unique(cell):
            m=cell==h;expected_sham[m]=rng.permutation(y[s][m])
        np.testing.assert_array_equal(z['sham'],expected_sham)
        assert u['native_source'].item()==checked['attention'] and u['protocol'].item()==sha256(att.PROTOCOL)
        by_row=np.full(len(ids),np.nan);by_row[np.r_[t,q]]=prior
        np.testing.assert_array_equal(u['teacher'],by_row[ask])
        np.testing.assert_array_equal(u['calibration_labels'],y[cal])
        fitted,_=att.calibrate(z['logits'].astype(float),by_row[ask],y[cal])
        np.testing.assert_allclose(u['native_logit'],fitted,rtol=0,atol=1e-7)
        b=fitted[1,len(cal):]-fitted[2,len(cal):]
    d=np.column_stack([a[0]-a[1],b,odds(rebuilt[1])-odds(rebuilt[2])])
    assert d.shape==(len(q),3) and np.isfinite(d).all()
    return t,q,d,checked


def position(rows,group,home,base,seed):
    # Move the whole triplet and every passenger in the same booking together.
    groups,inv=np.unique(group[rows],return_inverse=True)
    order=np.argsort(inv,kind="stable")
    starts=np.r_[0,np.cumsum(np.bincount(inv))]
    by_book=[order[starts[i]:starts[i+1]] for i in range(len(groups))]
    means=np.array([base[rows[b]].mean() for b in by_book]);tier=np.searchsorted(np.quantile(means,[.2,.4,.6,.8]),means)
    cells={}
    for i,b in enumerate(by_book):cells.setdefault((len(b),home[rows[b[0]]],tier[i]),[]).append(i)
    rng=np.random.default_rng(seed);source=np.arange(len(rows))
    for b in cells.values():
        seq=rng.permutation(b)
        for i,j in zip(seq,np.roll(seq,1),strict=True):
            source[by_book[i]]=by_book[j]
    np.testing.assert_array_equal(np.sort(source),np.arange(len(rows)))
    return source


def common(d,scale):
    s=(d/scale).clip(-3,3)
    terms=[]
    for a,b in PAIRS:
        matched=np.sign(s[:,a])*np.minimum(abs(s[:,a]),abs(s[:,b]))
        terms.append(np.where(s[:,a]*s[:,b]>0,matched,0.))
    return np.mean(terms,axis=0)


def fit(train_x,teacher,target):
    z=odds(teacher)
    def derivative(b):
        return train_x@(expit(z+b*train_x)-target)+32*b
    if derivative(0)>=0:return 0.
    hi=1.
    while derivative(hi)<0:hi*=2
    return float(brentq(derivative,0,hi,xtol=1e-13))


def predict(t,q,d,base,group,home,y,seed):
    assert not np.intersect1d(group[t],group[q]).size
    scale=np.maximum(.05,np.sqrt(np.mean(d[t]**2,axis=0)))
    a,b=common(d[t],scale),common(d[q],scale)
    ia=position(t,group,home,base,seed); ib=position(q,group,home,base,seed+1)
    real=fit(a,base[t],y[t]);sham=fit(a[ia],base[t],y[t])
    p=np.stack([expit(odds(base[q])+real*b),expit(odds(base[q])+sham*b[ib])])
    return p,{"scale":scale.tolist(),"real_nonnegative_slope":real,"sham_nonnegative_slope":sham,
              "train":len(t),"query":len(q),"moved_train":int((ia!=np.arange(len(t))).sum()),
              "moved_query":int((ib!=np.arange(len(q))).sum()),"nonzero_concordance":int((abs(b)>0).sum())}


def score(q,y,base,p,groups):
    out={}
    for name,k in [('real',0),('sham',1)]:
        v=comparison(y[q],base[q],p[k,q]); ok0=(base[q]>=.5)==y[q];ok1=(p[k,q]>=.5)==y[q]
        changes=q[ok0!=ok1]
        v.update(corrected_bookings=int(len(np.unique(groups[q[ok1&~ok0]]))),
                 harmed_bookings=int(len(np.unique(groups[q[ok0&~ok1]]))),
                 largest_decision_change=float(np.max(abs(p[k,q]-base[q]))))
        out[name]=v
    return out


def main():
    ids,y,m,known,late=load_members();x,truth,g,roster=load_manifest()
    np.testing.assert_array_equal(roster,ids);np.testing.assert_array_equal(truth,y)
    base=m.mean(0)
    home=x.HomePlanet.fillna('?').to_numpy(str)
    cell=2*(x[cub.FEES].to_numpy()>0).any(1).astype(int)+(x.BookingSize.to_numpy()==1).astype(int)
    d=np.full((len(ids),3),np.nan); p=np.full((2,len(ids)),np.nan);hold={}
    result={"protocol":sha256(PROTO),"parent":MEMBERS,"sources":{},"fits":{},"folds":{}}
    late_rows=get_rows('fold4')[1]
    for k in range(5):
        tag=f'fold{k}';t,q,raw,proof=read(tag,ids,y,base,cell)
        assert not np.intersect1d(g[t],g[late_rows]).size
        if k<4:assert not np.intersect1d(g[q],g[late_rows]).size
        assert not np.isfinite(d[q]).any()
        d[q]=raw;hold[k]=q;result['sources'][tag]=proof
    for k in range(5):
        q=hold[k];result['fits'][f'fold{k}']=[]
        if k==4:
            early=np.sort(np.concatenate([hold[i] for i in range(4)]))
            splits=[(early,q)]
        else:
            rng=np.random.default_rng(67163+k)
            banks=np.array_split(rng.permutation(np.unique(g[q])),3)
            splits=[(q[~np.isin(g[q],b)],q[np.isin(g[q],b)]) for b in banks]
        for j,(t,ask) in enumerate(splits):
            got,info=predict(t,ask,d,base,g,home,y,70016+10*k+2*j)
            assert not np.isfinite(p[:,ask]).any();p[:,ask]=got
            result['fits'][f'fold{k}'].append(info)
        result['folds'][f'fold{k}']=score(q,y,base,p,g)
    rows=np.sort(np.concatenate(list(hold.values())))
    np.testing.assert_array_equal(rows,np.flatnonzero(known))
    result['overall']=score(rows,y,base,p,g)
    early=rows[~late[rows]];result['early']=score(early,y,base,p,g)
    unanimous=(np.all(d[rows]>0,axis=1)|np.all(d[rows]<0,axis=1))
    result['all_three_same_sign']=score(rows[unanimous],y,base,p,g)
    real=result['overall']['real']; sham=result['overall']['sham']
    result['eligible_for_full']=bool(real['net']>=2 and real['net']>sham['net'] and real['corrected_bookings']>=2 and
                                     sum(v['real']['fixed']>0 for v in result['folds'].values())>=2 and
                                     result['folds']['fold4']['real']['net']>=0 and real['after_log_loss']<=real['before_log_loss'])
    np.savez_compressed(OUT/'held.npz',rows=rows,ids=ids[rows],contrasts=d[rows],baseline=base[rows],p=p[:,rows],
                        late=late[rows],protocol=sha256(PROTO))
    result['held_sha256']=sha256(OUT/'held.npz')
    (REPORT/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print('overall',real,sham,'late',result['folds']['fold4'],'eligible',result['eligible_for_full'],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):main()
