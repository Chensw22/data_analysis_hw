"""Follow the scored sign-pair improvement with fixed view ablation and full sign/class symmetry."""
from pathlib import Path
import json
import sys
from dataclasses import replace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'artifacts/causilo_d02/packages'))
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
from kaggle_workflow import sha256

OUT=ROOT/'artifacts/antithetic_feature_signs_d11/extended'
REPORT=ROOT/'reports/antithetic_feature_signs_d11'


def worker(c,negative):
    from time import perf_counter
    import resource
    import torch
    from causilo import CausiloClassifier
    from causilo.v1_5.data.ensemble import make_ensemble_plan
    from experiments.lightpfn_d02.run import load_manifest
    from experiments.antithetic_feature_signs_d11.run import sources,WEIGHT
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True)
    destination=OUT/f'full_{c}_classflip_sign{negative}.npz'
    if destination.exists():
        print('cached',destination.name,flush=True);return
    x,y,groups,ids=load_manifest();s,q,qids,baseline,source=sources('full',c)
    np.testing.assert_array_equal(ids[q],qids)
    assert not np.intersect1d(groups[s],groups[q]).size
    start=perf_counter();plans=[]
    def factory(**kwargs):
        original=make_ensemble_plan(**kwargs);plans.append(original)
        return replace(original,feature_signs=original.feature_signs*(-1 if negative else 1),
                       class_permutations=original.class_permutations[:,::-1].copy())
    with threadpool_limits(2),patch('causilo.v1_5.execution.direct._ENSEMBLE_BATCH_SIZE',2):
        model=CausiloClassifier(checkpoint_path=WEIGHT,device='cpu',n_estimators=8,
                                random_state=441,max_context=2048,use_kv_cache=True)
        with patch('causilo.v1_5.data.ensemble.make_ensemble_plan',factory):model.fit(x.iloc[s],y[s])
        state=model._engine.state.dataset
        assert len(plans)==1
        np.testing.assert_array_equal(state.ensemble.feature_signs,plans[0].feature_signs[:,state.columns.groups]*(-1 if negative else 1))
        np.testing.assert_array_equal(state.ensemble.class_permutations,plans[0].class_permutations[:,::-1])
        assert state.ensemble.feature_views==(0,0,0,0,1,1,2,2)
        with np.load(ROOT/f'artifacts/native_context_d11/full_{c}.npz') as old:
            np.testing.assert_array_equal(old['columns'],state.columns.order)
            np.testing.assert_array_equal(old['support'],s)
        p=np.concatenate([model.predict_proba(x.iloc[q[k:k+64]])[:,1] for k in range(0,len(q),64)])
        checked=np.linspace(0,len(q)-1,9,dtype=int)[::-1]
        back=model.predict_proba(x.iloc[q[checked]])[:,1]
        np.testing.assert_allclose(back,p[checked],atol=5e-6,rtol=0)
        np.savez_compressed(destination,q=q,ids=ids[q],support=s,labels=y[s],old=baseline,p=p,
                            signs=state.ensemble.feature_signs,classes=state.ensemble.class_permutations,
                            columns=state.columns.order,source=source,weight_sha256=sha256(WEIGHT),
                            seconds=perf_counter()-start,max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
                            repeat_difference=float(np.max(abs(back-p[checked]))))
    print(c,negative,len(q),round(perf_counter()-start,1),flush=True)


def export(full_symmetry):
    from online_iteration_d11 import freeze,replay,odds
    with np.load(ROOT/'artifacts/antithetic_feature_signs_d11/full.npz') as z:
        data={k:z[k] for k in ['ids','parent','old','members','recipe','weight']}
        q=z['q'];reverse=z['reverse'];paired=z['p']
    sources={}
    if full_symmetry:
        arms=[]
        for negative in (0,1):
            pred=np.full(len(q),np.nan)
            for c in range(6):
                path=OUT/f'full_{c}_classflip_sign{negative}.npz'
                with np.load(path) as z:
                    pos=np.searchsorted(q,z['q']);np.testing.assert_array_equal(q[pos],z['q'])
                    np.testing.assert_array_equal(data['ids'][pos],z['ids'])
                    assert np.isnan(pred[pos]).all();pred[pos]=z['p']
                sources[str(path.relative_to(ROOT))]=sha256(path)
            assert np.isfinite(pred).all();arms.append(pred)
        new=expit(np.mean([odds(data['old']),odds(reverse),*[odds(p) for p in arms]],axis=0))
        name='complete_sign_class_symmetry'
        method='Four equal native logit arms: original, all-feature-sign reverse, class-code swap, and both transforms. Every original mixed view has all four sign/class combinations. Same supports, columns and backbone. Exact four-terminal substitution with outer weight 0.5.'
    else:
        new=reverse
        name='reversed_native_views'
        method='Use the fitted sign-reversed eight views alone in place of the original native eight views, keeping the exact four-terminal production formula and its 0.5 component coefficient. Ablation of the averaging in the scored sign-pair model.'
    data['new']=new
    score=replay(data)
    report=dict(method=method,decision='reports/antithetic_feature_signs_d11/followup_decision.json',
                scored_reference='59682644',scored_reference_score=.83680,
                changed_vs_new_best=int(np.sum((score>=.5)!=(paired>=.5))),sources_sha256=sources,
                validation='Online-first fixed structural exploration after sign-pair score increased to 0.83680; no new OOF or per-passenger label inference.',exploratory=True)
    if not full_symmetry:
        with np.load(ROOT/'artifacts/antithetic_feature_signs_d11/fold4.npz') as z:
            held={k:z[k] for k in ['ids','parent','old','members','recipe','weight']};held['new']=z['reverse'];hq=z['q']
        import pandas as pd
        from experiments.causilo_full_control_d03.run import comparison
        y=pd.read_csv(ROOT/'data/official/train.csv').Transported.to_numpy(int)
        report['fold4_vs_original_best']=comparison(y[hq],held['parent'],replay(held))
    proposal=freeze(name,data,report)
    (REPORT/f'{name}.json').write_text(json.dumps(report|dict(proposal=proposal),indent=2)+'\n')


def rebase_to_scored_sign_pair():
    """Retain submission 8's new best while applying the already fixed focal-tree change."""
    from online_iteration_d11 import freeze,replay
    from experiments.causilo_full_control_d03.run import comparison
    from scored_context_incumbent import verified_packet
    focal_out=ROOT/'artifacts/native_trees_d11/focal'
    focal_report=ROOT/'reports/native_trees_d11'
    source,_=verified_packet('proposal_d11_antithetic_feature_signs','prediction_packet.npz',
                             '59682644','0.83680')
    with np.load(source) as z:
        new_best=replay(z);ids=z['ids']
    original=ROOT/'artifacts/proposal_d11_focal_partner/prediction_packet.npz'
    with np.load(original) as z:
        packet={k:z[k] for k in z.files}
        np.testing.assert_array_equal(packet['ids'],ids)
    packet['parent']=new_best
    with np.load(ROOT/'artifacts/antithetic_feature_signs_d11/fold4.npz') as sign, np.load(focal_out/'fold4.npz') as focal:
        np.testing.assert_array_equal(sign['q'],focal['q'])
        held={k:focal[k] for k in ['ids','old','new','weight','recipe']};held['parent']=sign['p']
        import pandas as pd
        y=pd.read_csv(ROOT/'data/official/train.csv').Transported.to_numpy(int)[focal['q']]
        diagnostic=comparison(y,held['parent'],replay(held))
    evidence=dict(method='Keep the official 0.83680 sign-pair model, add the already fixed half logit difference of the native gamma2 focal tree versus the same-feature Logloss tree.',
                  decision='Complete sign/class symmetry reproduced the exact submission-8 CSV, so it does not use the last slot. Test the independent completed focal objective on the new scored base; no weight, gamma or threshold selection.',
                  original_focal_study='reports/native_trees_d11/focal_results.json',
                  original_focal_packet_sha256=sha256(original),new_reference='59682644',
                  new_reference_packet_sha256=sha256(source),held_fold4=diagnostic,exploratory=True)
    proposal=freeze('sign_pair_plus_focal',packet,evidence)
    (focal_report/'focal_rebased.json').write_text(json.dumps(evidence|dict(proposal=proposal),indent=2)+'\n')


if __name__=='__main__':
    if sys.argv[1]=='rebase_focal':rebase_to_scored_sign_pair()
    elif sys.argv[1]=='worker':worker(int(sys.argv[2]),int(sys.argv[3]))
    else:export(sys.argv[1]=='symmetry')
