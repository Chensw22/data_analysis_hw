"""Verify the scored partner fields and precompute role indices in a torch-free process."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from experiments.booking_party_matching_d06 import export_secondary as scored
from experiments.booking_party_matching_d06.pairs import manifest
from experiments.new_foundation_models_d05.run import design
from kaggle_workflow import sha256
REPORT=ROOT/'reports/tabicl_partner_fields_d06';OUT=ROOT/'artifacts'/REPORT.name;PROTO=REPORT/'protocol.json'

def main():
    links=ROOT/'artifacts/booking_party_matching_d06/pairs.npz'
    h=sha256(links);official=json.loads(scored.PROTOCOL.read_text())
    assert h==official['frozen_links_sha256']
    parts,_,_,g,ids=manifest(ROOT)
    x,check,y,gg,ii=scored.features()
    np.testing.assert_array_equal(g,gg);np.testing.assert_array_equal(ids,ii)
    result={}
    with np.load(links) as z:
        b=z['booking'];pos=np.searchsorted(b,g);np.testing.assert_array_equal(b[pos],g)
        for arm in ('real','sham'):
            selected=z[arm]
            for i,j in zip(b,selected,strict=True):
                if j < 0:continue
                assert i!=j and selected[np.searchsorted(b,j)]==i and (i-1)//64==(j-1)//64
                assert (parts[i].home,parts[i].side)==(parts[j].home,parts[j].side)
            result[arm]=np.array([parts[j].summary if j>=0 else np.full(10,np.nan) for j in selected[pos]])
            result[arm+'_booking']=selected[pos]
    np.testing.assert_array_equal(result['real'],check.to_numpy())
    np.testing.assert_array_equal(result['real_booking']<0,result['sham_booking']<0)
    assert list(check)==scored.NAMES
    features=OUT/'features.npz'
    np.savez_compressed(features,ids=ids,names=scored.NAMES,groups=g,**result,link_sha256=h,protocol=sha256(PROTO))
    collected={}
    for tag in ['full',*[f'{prefix}{k}' for prefix in ('fold','alt') for k in range(5)]]:
        t,q,s,source=design(tag,ids,y)
        pool=t[~np.isin(g[t],g[s])]
        rng=np.random.default_rng(91973)
        more=np.sort(np.concatenate([rng.choice(pool[y[pool]==label],(y[s]==label).sum(),replace=False) for label in (0,1)]))
        supports=np.stack((s,more))
        assert supports.shape==(2,2048) and not np.intersect1d(g[s],g[more]).size and not np.intersect1d(g[t],g[q]).size
        np.testing.assert_array_equal(np.bincount(y[s]),np.bincount(y[more]))
        dest=OUT/f'{tag}_roles.npz'
        np.savez_compressed(dest,t=t,q=q,s=supports,support=ids[supports],labels=y[supports],query=ids[q],
                            source=sha256(source),features=sha256(features),protocol=sha256(PROTO))
        collected[tag]={'sha256':sha256(dest),'first_support_source':str(source.relative_to(ROOT)),'first_support_sha256':sha256(source)}
    out=dict(roles=collected,feature_packet_sha256=sha256(features),links_sha256=h,
             normalized_fields=scored.NAMES,matched=int((result['real_booking']>=0).sum()),
             different_sham_partner=int((result['real_booking']!=result['sham_booking']).sum()),
             test_matched=int((result['real_booking'][len(y):]>=0).sum()),source_feature_code_sha256=sha256(Path(scored.__file__)))
    (REPORT/'inputs.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out['matched'],out['different_sham_partner'],flush=True)
if __name__=='__main__':main()
