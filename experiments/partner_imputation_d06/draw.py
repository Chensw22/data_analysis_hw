"""Sample complete partner rosters with exact residual-permanent conditionals."""
from functools import lru_cache
from itertools import combinations, permutations
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import logsumexp
from experiments.booking_party_matching_d06.pairs import candidate_cells,manifest
from experiments.booking_soft_partner_d06.marginals import coefficients
from experiments.booking_bill_permanent_d05.law import log_partition
from kaggle_workflow import sha256
NAME='partner_imputation_d06'
OUT=ROOT/'artifacts'/NAME;REPORT=ROOT/'reports'/NAME;PROTOCOL=REPORT/'protocol.json'
ORIGINAL=ROOT/'artifacts/booking_party_matching_d06/pairs.npz'
SOFT=ROOT/'artifacts/booking_soft_partner_d06/marginals.npz'
SEEDS=(30119,32159,34313,36721)
MODES=('posterior','uniform')
def rd(p):return json.loads(p.read_text())

@lru_cache(None)
def levels(n):
    masks=np.arange(2**n,dtype=int)
    sizes=np.array([int(v).bit_count() for v in masks])
    out=[]
    for k in range(n):
        masks_k=masks[sizes==k]
        open_cols=np.array([[j for j in range(n) if not (v>>j)&1] for v in masks_k])
        nxt=masks_k[:,None] | (1<<open_cols)
        out.append((masks_k,open_cols,nxt))
    return out

def suffix(scores):
    n=len(scores)
    table=np.empty(2**n)
    table[-1]=0.
    for k in reversed(range(n)):
        active,cols,future=levels(n)[k]
        table[active]=logsumexp(scores[k,cols]+table[future],axis=1)
    return table

def generate(scores,table,draw):
    n=len(scores);mask=0;available=list(range(n));perm=[];chain=0.
    for i,u in enumerate(draw):
        possible=np.asarray(available)
        nxt=mask|(1<<possible)
        log_prob=scores[i,possible]+table[nxt]-table[mask]
        prob=np.exp(log_prob);np.testing.assert_allclose(prob.sum(),1.,atol=3e-13)
        idx=np.searchsorted(np.cumsum(prob/prob.sum()),u,side='right')
        j=available.pop(idx);perm.append(j);chain+=log_prob[idx];mask|=1<<j
    assert len(set(perm))==n and mask==(1<<n)-1
    np.testing.assert_allclose(chain,scores[np.arange(n),perm].sum()-table[0],atol=1e-12,rtol=0)
    return np.asarray(perm)

def sample():
    full,l,r,group,ids=manifest(ROOT)
    cells=candidate_cells(full); original=rd(ROOT/'reports/proposal_rank_first_cross_booking_partner_features/protocol.json')
    assert sha256(ORIGINAL)==original['frozen_links_sha256'] and sha256(SOFT)==rd(ROOT/'reports/booking_soft_partner_d06/marginals.json')['packet_sha256']
    with np.load(SOFT) as z:
        np.testing.assert_array_equal(z['old_link_sha256'],sha256(ORIGINAL))
        saved=z['p'][z['modes'].tolist().index('real')];edges=z['edges']
    with np.load(ORIGINAL) as z: bookings=z['booking'];hard=z['real']
    np.testing.assert_array_equal(bookings,np.array(sorted(full)))
    logits=coefficients(full,l,r,cells)[:,0];nmax=max(bookings)+1
    by_booking=np.full((2,4,nmax),-1,int)
    streams=[np.random.default_rng(s) for s in SEEDS]
    start=0;worst=0.;path_error=0.;enumerations=0;perms_tested=0
    for aa,bb in cells:
        n=len(aa);size=n*n;seq=slice(start,start+size)
        np.testing.assert_array_equal(edges[seq],np.column_stack([np.repeat(aa,n),np.tile(bb,n)]))
        score=logits[seq].reshape(n,n)-.10*np.log1p(abs(aa[:,None]-bb))
        table=suffix(score);value,edge=log_partition(score[None],True)
        np.testing.assert_allclose(table[0],value[0],rtol=0,atol=2e-12)
        err=float(np.max(np.abs(edge[0].ravel()-saved[seq])));worst=max(worst,err);assert err<1e-11
        if n<=6:
            pr=np.array(list(permutations(range(n))))
            logw=score[np.arange(n),pr].sum(1);norm=logsumexp(logw)
            paths=np.zeros(len(pr));masks=np.zeros(len(pr),int)
            for i,col in enumerate(pr.T):
                future=masks | (1<<col)
                paths+=score[i,col]+table[future]-table[masks];masks=future
            diff=np.max(abs(np.exp(paths)-np.exp(logw-norm)))
            path_error=max(path_error,float(diff));assert diff<1e-12
            enumerations+=1;perms_tested+=len(pr)
        for j,rng in enumerate(streams):
            u=rng.random(n)
            post=generate(score,table,u)
            available=list(range(n));uni=np.array([available.pop(int(v*len(available))) for v in u])
            for mode,perm in enumerate((post,uni)):
                dest=by_booking[mode,j]
                dest[aa]=bb[perm];dest[bb[perm]]=aa
        start+=size
    assert start==len(saved)==len(logits)
    selected=by_booking[:,:,bookings]
    for links in selected.reshape(-1,len(bookings)):
        active=links>=0;np.testing.assert_array_equal(active,hard>=0)
        np.testing.assert_array_equal(links[np.searchsorted(bookings,links[active])],bookings[active])
        assert np.all(bookings[active]!=links[active]) and len(np.unique(links[active]))==active.sum()
    filename=OUT/'rosters.npz'
    np.savez_compressed(filename,booking=bookings,groups=group,ids=ids,assignment=selected,hard=hard,
                        seeds=SEEDS,modes=MODES,protocol=sha256(PROTOCOL),prior_links=sha256(ORIGINAL),prior_marginals=sha256(SOFT))
    active=hard>=0
    report=dict(packet_sha256=sha256(filename),marginals_sha256=sha256(SOFT),original_links_sha256=sha256(ORIGINAL),
                draw_seeds=SEEDS,windows=len(cells),max_side=max(len(a) for a,b in cells),complete_path_enumerated_windows=enumerations,
                enumerated_permutations=perms_tested,max_probability_error=path_error,max_marginal_error=worst,
                posterior_map_overlap=[float(np.mean(v[active]==hard[active])) for v in selected[0]],
                posterior_independent_draw_overlap=[float(np.mean(selected[0,a,active]==selected[0,b,active])) for a,b in combinations(range(4),2)])
    (REPORT/'rosters.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)
if __name__=='__main__':sample()
