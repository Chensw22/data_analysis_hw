"""Two Bernoulli margins and their association determine a unique joint law."""
import numpy as np
from scipy.special import expit, logit


def joint(y, d, interaction):
    y, d, interaction = np.broadcast_arrays(y, d, interaction)
    assert np.isfinite(interaction).all() and ((y>0)&(y<1)&(d>0)&(d<1)).all()
    base=logit(y)
    low=base-np.maximum(0,interaction); high=base-np.minimum(0,interaction)
    for _ in range(55):
        a=(low+high)/2
        smaller=(1-d)*expit(a)+d*expit(a+interaction)<y
        low, high=np.where(smaller,a,low),np.where(smaller,high,a)
    a=(low+high)/2
    rows=np.stack([(1-d)*expit(-a),(1-d)*expit(a),d*expit(-a-interaction),d*expit(a+interaction)],axis=-1)
    table=rows.reshape(*y.shape,2,2)
    np.testing.assert_allclose(table[...,1,:].sum(-1),d,rtol=0,atol=1e-14)
    np.testing.assert_allclose(table[...,:,1].sum(-1),y,rtol=0,atol=1e-14)
    logs=np.log(table)
    np.testing.assert_allclose(logs[...,1,1]+logs[...,0,0]-logs[...,1,0]-logs[...,0,1],interaction,rtol=0,atol=1e-11)
    return table


def checks():
    rng=np.random.default_rng(36912)
    random=rng.dirichlet([.8,.9,1.3,.6],size=200).reshape(-1,2,2)
    y=random[:,:,1].sum(1); d=random[:,1,:].sum(1)
    lor=np.log(random[:,1,1]/random[:,1,0])-np.log(random[:,0,1]/random[:,0,0])
    original=joint(y,d,lor)
    np.testing.assert_allclose(original,random,atol=1e-14,rtol=0)
    np.testing.assert_allclose(joint(1-y,d,-lor),random[:,:,::-1],atol=1e-14,rtol=0)
    np.testing.assert_allclose(joint(y,1-d,-lor),random[:,::-1,:],atol=1e-14,rtol=0)
    np.testing.assert_allclose(joint(d,y,lor),random.transpose(0,2,1),atol=1e-14,rtol=0)
    independence=joint(y,d,np.zeros_like(y))
    np.testing.assert_allclose(independence[:,1,1],y*d,atol=1e-14,rtol=0)
    return float(np.max(abs(original-random)))
