"""Retest home-origin and companion spending corrections together on identical held bookings."""
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count
from coupled_service_champion_n29 import NAME as PARENT, data, source
from coupled_service_families_n29 import design
from registry_charge_state_dependence_n29 import contexts, predict
from passenger_companion_charge_dependence_n29 import policies, OUT as PEER
from verify_zero_receipt_density_n29 import write,sha256,validate_submission

NAME='proposal_n29_origin_companion_spending'


def actions(origin,peer,multi,b,conf):
    sign=np.where(b,-1.,1.)
    a=(origin[:,0]*sign>0)&(origin[:,1]*sign>conf)
    c=policies(peer,multi,b,conf)['own_personal_peer_retail_increment']
    return a,c


def classify(packet):
    b=packet['parent']>=.5
    a,c=actions(packet['origin'],packet['peer'],packet['multi'],b,packet['conf'])
    return np.where(a|c,np.where(packet['parent']==.5,np.nextafter(.5,0),1-packet['parent']),packet['parent'])


def run():
    frame,y,g,ids,folds,conf,base,masks,solo=data()
    n=len(y)
    _,cell=design(frame)
    x,origin=contexts(frame,'HomePlanet')
    results={}
    with np.load(PEER/'aligned.npz') as peer,np.load(ART/'nov29_registry_charge_state_dependence/aligned.npz') as registry:
        for pack in [peer,registry]:
            np.testing.assert_array_equal(pack['ids'],ids)
            np.testing.assert_array_equal(pack['y'],y)
        for key,part in [('fold',folds['random']),('ordered_fold',folds['ordered'])]:
            np.testing.assert_array_equal(part,peer[key])
        np.testing.assert_array_equal(peer['multi'],~solo)
        third=peer['replication_fold']
        replicated=np.empty((n,2))
        for k in range(8):
            t,q=np.flatnonzero(third!=k),np.flatnonzero(third==k)
            assert not np.isin(g[t],g[q]).any()
            replicated[q]=predict(x,origin,cell,y,t,q)
        for tag,label in [('random','random'),('ordered','ordered'),('replication','random')]:
            b=base[label][:n]
            z=replicated if tag=='replication' else registry[tag][:n,0,:]
            a,c=actions(z,peer[tag][:n],~solo[:n],b,conf[:n])
            row={}
            for name,fl in [('origin',a),('companions',c),('overlap',a&c),('union',a|c)]:
                row[name]={s:count(fl,mask,b!=y) for s,mask in masks[label].items()}
            results[tag]=row
        test_origin=registry['random'][n:,0,:]
        test_peer=peer['random'][n:]
        np.testing.assert_array_equal(test_origin,registry['ordered'][n:,0,:])
        np.testing.assert_array_equal(test_peer,peer['ordered'][n:])
    print([(k,[v[s]['all'] for s in ['origin','companions','union']]) for k,v in results.items()],flush=True)
    write(ROOT/'reports/nov23_matched_learning_curve/origin_companion_replication.json',results)
    if any(v[s]['all']['fixed']<=v[s]['all']['harmed'] for v in results.values() for s in ['origin','union']):
        return
    p,b,digest=source(PARENT,frame.iloc[n:])
    np.testing.assert_array_equal(b,base['random'][n:])
    packet=dict(ids=ids[n:],parent=p,origin=test_origin,peer=test_peer,multi=~solo[n:],conf=conf[n:])
    out=ART/NAME
    out.mkdir(exist_ok=True)
    model=out/'inputs.npz'
    np.savez_compressed(model,**packet)
    prob=classify(packet)
    with np.load(model) as restored:
        again=classify(restored)
    np.testing.assert_array_equal(prob,again)
    a,c=actions(test_origin,test_peer,~solo[n:],b,conf[n:])
    np.testing.assert_array_equal(prob>=.5,b^(a|c))
    csv=out/'submission.csv'
    pd.DataFrame(dict(PassengerId=ids[n:],Transported=prob>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids[n:],probability=prob,reload_probability=again)).to_csv(out/'test_probabilities.csv',index=False)
    check=validate_submission(csv,ROOT/'data/raw/test.csv')
    assert not any(json.loads(f.read_text()).get('file_sha256')==check['sha256'] for f in (ROOT/'reports').glob('*/online_attempts/*.json'))
    version=NAME.removeprefix('proposal_')
    for folder in [out,ROOT/'reports'/NAME]:
        write(folder/'manifest.json',dict(**check,version=version,parents={PARENT:digest},training_rows=n,model_sha256=sha256(model),
              changed=int((a|c).sum()),reload_difference=0))
        write(folder/'selection.json',dict(version=version,local=results,test_origin=int(a.sum()),test_peer=int(c.sum()),test_overlap=int((a&c).sum()),
              limitation='Both mechanisms selected in two overlapping validation protocols. Third split changes training membership but reuses the labels.'))
    print(check,int(a.sum()),int(c.sum()),int((a&c).sum()),flush=True)


if __name__=='__main__':
    with threadpool_limits(2):
        run()
