"""One shared Gaussian risk factor with a prescribed logistic margin for every passenger."""
from itertools import product

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize
from scipy.special import expit,log_ndtr,logsumexp,ndtr,ndtri,ndtri_exp,roots_hermitenorm

RHO=.25
SD=np.sqrt(1-RHO)
LOG_TWO_PI=np.log(2*np.pi)
RIDGE=10.


def nodes(n):
    x,w=roots_hermitenorm(n)
    return np.sqrt(RHO)*x,np.log(w/np.sqrt(2*np.pi))


NODES=nodes(32)


def matrix(d):
    return np.column_stack([d.passenger,d.booking[d.group,1:]])


def threshold(eta):
    # Use the smaller tail directly, for normal quantiles also at very long log odds.
    low=-np.logaddexp(0.,np.abs(eta))
    return np.where(eta>=0,-ndtri_exp(low),ndtri_exp(low))


def conditional(eta,sign,grid=NODES,gradient=True):
    t=threshold(eta)
    z=sign[:,None]*(t[:,None]-grid[0])/SD
    lcdf=log_ndtr(z)
    if not gradient:return lcdf
    log_dp=-np.logaddexp(0.,eta)-np.logaddexp(0.,-eta)
    slope=np.exp(log_dp+.5*(t*t+LOG_TWO_PI))
    deriv=(sign*slope/SD)[:,None]*np.exp(-.5*(z*z+LOG_TWO_PI)-lcdf)
    return lcdf,deriv


class Sample:
    def __init__(self,d,y):
        self.d=d
        self.x=matrix(d)
        self.y=np.asarray(y,float)
        self.sign=2*self.y-1
        ordered=np.argsort(d.group,kind='stable')
        self.rows=ordered[d.size[d.group[ordered]]>1]
        self.groups,self.first,self.count=np.unique(d.group[self.rows],return_index=True,return_counts=True)
        self.owners=np.repeat(np.arange(len(self.count)),self.count)

    def value(self,beta,joint):
        eta=self.d.offset+self.x@beta
        individual=np.logaddexp(0,-self.sign*eta)
        grad=expit(eta)-self.y
        if joint and len(self.rows):
            idx=self.rows
            logcond,derivative=conditional(eta[idx],self.sign[idx])
            path=np.add.reduceat(logcond,self.first,axis=0)+NODES[1]
            logp=logsumexp(path,axis=1)
            posterior=np.exp(path-logp[:,None])
            grad[idx]=-np.sum(derivative*posterior[self.owners],axis=1)
            objective=float(individual[self.d.size[self.d.group]==1].sum()-logp.sum())
        else:
            objective=float(individual.sum())
        return objective+.5*RIDGE*(beta@beta), self.x.T@grad+RIDGE*beta

    def group_losses(self,beta,grid=NODES):
        eta=self.d.offset+self.x@beta
        hold=self.rows
        indep=np.add.reduceat(np.logaddexp(0,-self.sign[hold]*eta[hold]),self.first)
        paths=np.add.reduceat(conditional(eta[hold],self.sign[hold],grid,gradient=False),self.first,axis=0)
        return np.column_stack([indep,-logsumexp(paths+grid[1],axis=1)])

    def fit(self,joint):
        result=minimize(lambda v:self.value(v,joint),np.zeros(self.x.shape[1]),jac=True,method='L-BFGS-B',
                        options={'ftol':1e-12,'gtol':1e-6,'maxiter':300})
        assert result.success,result.message
        return result.x


def check():
    from experiments.booking_shared_shock_d06.likelihood import design
    rng=np.random.default_rng(66188)
    residuals=dict(normalization=0.,marginal=0.,quadrature_32_vs_64=0.,adaptive=0.,gradient=0.)
    for n in (2,3,5,8):
        p=np.linspace(.04,.96,n)
        eta=np.log(p)-np.log1p(-p)
        outcomes=np.asarray(list(product((0,1),repeat=n)))
        vals=[]
        for grid in (NODES,nodes(64)):
            masses=np.array([np.exp(logsumexp(grid[1]+conditional(eta,2*y-1,grid,gradient=False).sum(0))) for y in outcomes])
            vals.append(masses)
            residuals['normalization']=max(residuals['normalization'],float(abs(masses.sum()-1)))
            residuals['marginal']=max(residuals['marginal'],float(np.max(np.abs(masses@outcomes-p))))
        residuals['quadrature_32_vs_64']=max(residuals['quadrature_32_vs_64'],float(np.max(np.abs(vals[0]-vals[1]))))
        for ix in [0,len(outcomes)//3,len(outcomes)-1]:
            signs=2*outcomes[ix]-1
            def integrand(u):return np.exp(-.5*u*u)/np.sqrt(2*np.pi)*np.prod(ndtr(signs*(ndtri(p)-np.sqrt(RHO)*u)/SD))
            mass,_=quad(integrand,-np.inf,np.inf,epsabs=1e-13)
            residuals['adaptive']=max(residuals['adaptive'],float(abs(vals[0][ix]-mass)))
    assert max(residuals.values())<1e-8,residuals
    d=design(np.array([1,1,2,3,3,3]),np.array([.03,.45,.98,.29,.72,.25]),rng.random((6,6)))
    beta=rng.normal(0,.1,matrix(d).shape[1]);sample=Sample(d,[0,1,1,0,1,1])
    for joint in (False,True):
        actual=sample.value(beta,joint)[1]
        h=1e-5
        fd=np.array([(sample.value(beta+h*step,joint)[0]-sample.value(beta-h*step,joint)[0])/(2*h)
              for step in np.eye(len(beta))])
        residuals['gradient']=max(residuals['gradient'],float(np.max(np.abs(fd-actual))))
    assert residuals['gradient']<1e-7
    return residuals
