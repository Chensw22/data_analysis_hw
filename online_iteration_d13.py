"""December 13 model-level comparison. Shared release and receipt checks with D11."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.special import expit
from kaggle_workflow import sha256
from online_iteration_d11 import freeze, odds, replay, snapshot, submit
from scored_category_incumbent import load as champion

ROOT=Path(__file__).resolve().parent
A=ROOT/'artifacts'
R=ROOT/'reports/online_iteration_d13'
BATCH='d13'

def baseline():
    ids,y,p,_,_=champion()
    return ids[len(y):],p[len(y):]

def export(name,ids,parent,old,new,weight,method,paths,validation,*,members=None,reference='59755884'):
    packet=dict(ids=ids,parent=parent,new=new,old=old,weight=weight,recipe='increment')
    if members is not None:
        packet.update(members=members,recipe='four_members')
    for a in (parent,old,new):
        assert a.shape==(4277,) and np.isfinite(a).all() and np.all((a>=0)&(a<=1))
    pred=replay(packet)
    # Independently verify the released class decisions with probability odds ratios.
    def ratio(a):
        x=np.clip(a,1e-7,1-1e-7)
        return x/(1-x)
    shift=(ratio(new)/ratio(old))**weight
    expected=ratio(parent)
    if members is not None:
        m=ratio(members)*shift
        expected=expected*ratio((m/(1+m)).mean(0))/ratio(members.mean(0))
    else:
        expected=expected*shift
    np.testing.assert_array_equal(pred>=.5,expected>=1.)
    import pandas as pd
    from hashlib import sha256 as digest
    csv=pd.DataFrame(dict(PassengerId=ids,Transported=pred>=.5)).to_csv(index=False)
    key=digest(csv.encode()).hexdigest()
    for rec in (ROOT/'reports').glob('*/online_attempts/*.json'):
        if json.loads(rec.read_text()).get('file_sha256')==key:
            raise SystemExit(f'Skipped {name}: duplicate {rec.parent.parent.name}')
    meta=dict(reference=reference,method=method,exploratory=True,validation=validation,
              sources={str(path.relative_to(ROOT)):sha256(path) for path in paths},
              independent_class_check=True)
    return freeze(name,packet,meta,batch=BATCH)

def build(name):
    ids,p=baseline()
    if name=='deck_g':
        path=ROOT/'experiments/manifest_d13/prediction.npz'
        with np.load(path) as z:
            np.testing.assert_array_equal(z['ids'],ids)
            np.testing.assert_array_equal(z['parent'],p)
            new=np.where(z['eligible'],expit(z['specialist'][:,0]),p)
        return export(name,ids,p,p,new,.5,
            'G deck without observed positive spend. Scan each side on training bookings for a high-transport interval, fit a penalized logistic specialist with route, age and sleep interactions, average its log odds with the current prediction.',
            [path,path.with_name('run.py')],{'historical_proxy':[18,15],'alternate_proxy':[78,56],
            'current_fold4':[2,1],'counts':'fixed, harmed. Reused for model selection.'})
    if name.startswith('prior_'):
        from experiments.challenge_d13.gate import models,inputs,metrics
        s=inputs()
        for k,prob,desc in models(s):
            if k==name:
                return export(name,ids,p,p,prob[-len(p):],1.,desc,[ROOT/'experiments/challenge_d13/gate.py',
                  A/'dec02_audit_exact_profile_donors/aligned.npz'],metrics(s,prob))
    if name in ('fare','fare_uncut','zero','earth','neighborhood','fare_zero'):
        paths=[]
        from scored_partner_incumbent import load as proxy
        b=ROOT/'experiments/bills_d13/prediction.npz'
        e=ROOT/'experiments/support_d13/earth.npz'
        z=e.with_name('zero.npz')
        selected={'fare':[b],'fare_uncut':[b],'zero':[z],'earth':[e],'neighborhood':[e,z],'fare_zero':[b,z]}[name]
        sums={}
        for part in selected:
            paths.extend([part,part.with_name('run.py')])
            with np.load(part) as a:
                np.testing.assert_array_equal(a['ids'],ids)
                np.testing.assert_array_equal(a['parent'],p)
                key='raw' if name=='fare_uncut' else 'delta'
                if part==b:
                    delta=a[key]
                else:
                    delta=(a['x']@a['beta'])*a['gate']
                    np.testing.assert_allclose(expit(delta),a['new'],atol=1e-12)
                sums['test']=sums.get('test',0.)+delta
                for alternate in [False,True]:
                    pref='alt' if alternate else 'fold'
                    order,labels,base,k,_=proxy(alternate)
                    if part==b:
                        held=a[pref+'_'+key]
                    else:
                        np.testing.assert_array_equal(a['held_ids'],order[:len(labels)])
                        held=odds(a['alternate' if alternate else 'held'])-odds(base[:len(labels)])
                    sums[pref]=sums.get(pref,0.)+held
        check={}
        for pref,(order,y,base,k,_) in [('fold',proxy()),('alt',proxy(True)),('matched',champion())]:
            margin=odds(base[:len(y)])[k]
            delta=sums['fold' if pref=='matched' else pref][k]
            assert np.isfinite(delta).all()
            ok=(margin>=0)==y[k]
            now=(margin+delta>=0)==y[k]
            check[pref]=dict(rows=int(k.sum()),fixed=int((~ok&now).sum()),harmed=int((ok&~now).sum()))
        print(check)
        methods={b:'Local fare residuals, same home and similar total adjusted for number of positive items, downweighting different routes and decks.'+(' All price bands.' if name=='fare_uncut' else ' Exclude densely populated price bands.'),
                 z:'Demographic and spatial neighbor residual logistic calibration for zero observed spend.',
                 e:'TabICL, joint raw and risk-neighbor residual calibration for Earth.'}
        return export(name,ids,p,np.full_like(p,.5),expit(sums['test']),1.,
                      ' '.join(methods[k] for k in selected),paths,check)
    if name in ('global_pair','global_reverse'):
        path=A/'challenge_d13/global.npz'
        source=A/'native_symmetry_d12/category_order/full_reversed_export.npz'
        with np.load(path) as z,np.load(source) as q:
            for r in (z,q):
                np.testing.assert_array_equal(r['ids'],ids)
            np.testing.assert_array_equal(replay(q),p)
            members=expit(odds(q['members'])+float(q['weight'])*(odds(q['new'])-odds(q['old'])))
            return export(name,ids,p,z['old'],z['p'],.5 if name=='global_pair' else 1.,
                'Apply the scored negative sign and shifted ordinal encoding to the global 8693-row Causilo model. Preserve the updated regional arm, four terminal mean and partner odds.',
                [path,source,ROOT/'experiments/challenge_d13/global_view.py'],
                {'full_fit_only':True,'native_changes':int(np.sum((z['p']>=.5)!=(z['old']>=.5)))},members=members)
    from scored_neighborhood_incumbent import load as upgraded
    from experiments.challenge_d13.readout import setup,apply,stats
    from threadpoolctl import threadpool_limits
    p=upgraded()[2][-len(ids):]
    if name.startswith('kernel_'):
        spec=name.removeprefix('kernel_')
        with threadpool_limits(1):
            s=setup()
            shifts=apply(spec,s)
            check=stats(s,shifts)
        check['columns']=['fixed','harmed','log_likelihood_gain']
        check['selection']='After comparisons on reused labels. Only matched is the current reference.'
        print(check)
        method='Fit within-outer-fold booking-held logistic corrections from independent donor banks. '+spec+'. The leaf family aggregates out-of-sample residuals in early and late CatBoost leaves. Geo and joint use distance kernels with inverse party-size weights.'
        return export(name,ids,p,np.full_like(p,.5),expit(shifts['fold'][-len(ids):]),1.,method,
                      [ROOT/f'experiments/challenge_d13/{d}.py' for d in ('kernel','readout')]+sorted((A/'challenge_d13').glob('kernel_*.npz')),check,reference='59789584')
    if name in ('paired_zero','cap_earth','cap_both'):
        path=ROOT/'experiments/support_d13/second_teacher.npz'
        with np.load(path) as a:
            np.testing.assert_array_equal(a['ids'],ids)
            np.testing.assert_allclose(a['parent'],p,atol=1e-12,rtol=0)
            delta=a[name+'_test']
        check=json.loads(path.with_suffix('.json').read_text())[name]
        method='Random Fourier logistic second teacher alongside CatBoost. '+('Joint feature calibration for zero spend.' if name=='paired_zero' else 'Require agreement on correction direction, taking the smaller magnitude for '+name+'.')
        return export(name,ids,p,np.full_like(p,.5),expit(delta),1.,method,[path,path.with_suffix('.py'),path.with_suffix('.json')],check,reference='59789584')
    if name.startswith('context_') or name in ('adaptive_prior','prior_scaled','debiased','coherent_shift','global_trimmed'):
        from experiments.challenge_d13.consensus import compose,compare
        s=compose()
        np.testing.assert_array_equal(s[0][-len(ids):],ids)
        np.testing.assert_array_equal(s[2][-len(ids):],p)
        delta=s[-1][name][-len(ids):]
        report=compare(s,name)
        print(name,report)
        report['columns']=['fixed','harmed','correct']
        files=[ROOT/'experiments/challenge_d13/consensus.py',A/'final_ten_d10/source.npz']
        if name.startswith('context_'):
            files.extend([ROOT/'experiments/challenge_d13/context.py',A/'challenge_d13/context_full.npz',A/'challenge_d13/context_fold4.npz'])
        return export(name,ids,p,np.full_like(p,.5),expit(delta),1.,
              'See consensus.compose, '+name+'. Compare the full Causilo, regional contexts, and risk-informed alternative where applicable. Only the matched fold is comparable to the scored incumbent.',
              files,report,reference='59789584')
    raise ValueError(name)

if __name__=='__main__':
    action=sys.argv[1]
    if action=='build':
        for name in sys.argv[2:]:
            build(name)
    elif action=='submit':
        assert len(sys.argv)==3
        submit('proposal_d13_'+sys.argv[2],batch=BATCH)
    elif action=='status':
        snapshot(batch=BATCH)
    else:
        raise SystemExit('build / submit / status')
