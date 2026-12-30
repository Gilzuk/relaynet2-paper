"""Generate potential outcomes before evaluating any policy."""
from joint import joint
from fec import decoder,encode
import numpy as np, pandas as pd,os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
SIZES=dict(train=24000,validation=10000,mixed=12000,noise=12000,interference=12000,persistent=12000)
SIZES.update(reliable=8000)
def cn(r,shape): return (r.normal(size=shape)+1j*r.normal(size=shape))/np.sqrt(2)
def qpsk(r,shape): return ((2*r.integers(2,size=shape)-1)+1j*(2*r.integers(2,size=shape)-1))/np.sqrt(2)
def state(r,n,k,kind,case):
    lo,hi=(-6,16) if kind=='rc' else (-5,20)
    sir=(-3,15); rho=r.choice([0.,.65,.95],(n,1)); same=False
    if case=='reliable':lo,hi=12,24; sir=(15,25)
    if case=='noise':lo,hi=-8,0; sir=(5,15)
    if case=='interference':lo,hi=5,18; sir=(-8,0)
    if case=='persistent':rho=np.full((n,1),.99);same=True
    snr=r.uniform(lo,hi,(n,1)); sir=r.uniform(*sir,(n,1))
    def pair():
        a=cn(r,(n,k))
        return a,a*rho+np.sqrt(1-rho*rho)*cn(r,(n,k))
    return snr,sir,rho,pair(),pair(),same
def features(z,s):
    m=np.mean(np.abs(z),axis=1)+1e-10
    a=np.abs(z)/m[:,None]
    return np.column_stack([10*np.log10(s.mean(1)+1e-8),np.log1p(s).mean(1),np.log1p(s).std(1),
        np.log1p(s.min(1)),np.log1p(s.max(1)),np.log(m),a.std(1),(a<.3).mean(1),(a>2).mean(1),
        np.tanh(np.abs(z)).mean(1),np.minimum(a,3).mean(1)])
def batch(arg):
    kind,case,index,n,offset=arg
    seed=9000000+offset+1000000*int(kind=='rc')+10000*list(SIZES).index(case)+index
    r=np.random.default_rng(seed)
    k,p,d=(6,12,144) if kind=='rc' else (1,8,160)
    c,b=encode(kind,n,r)
    f=decoder(kind)
    assert f(1.-2*b[:5],c[:5])[0].all()
    # Interleave across flat groups with a fixed, freely reversible permutation.
    perm=np.random.default_rng(801).permutation(b.shape[1])
    q=(1.-2*b[:,perm]).reshape(n,k,d,2)
    tx=(q[:,:,:,0]+1j*q[:,:,:,1])/np.sqrt(2)
    snr,sir,rho,h,g,same=state(r,n,k,kind,case)
    sigma=10**(-snr[:,:,None]/20)
    jamp=10**(-sir[:,:,None]/20)
    j=qpsk(r,(n,k,p+d))
    def observe(t):
        dest=h[t][:,:,None]
        other=j if (not t or same) else qpsk(r,j.shape)
        w=jamp*g[t][:,:,None]*other+sigma*cn(r,j.shape)
        # Unit pilots and LS estimate. Empirical residual includes interference.
        pilots=dest+w[:,:,:p]
        he=pilots.mean(2,keepdims=True)
        var=np.maximum(np.sum(abs(pilots-he)**2,axis=2,keepdims=True)/(p-1),1e-6)
        y=dest*tx+w[:,:,p:]
        score=np.conj(he)*y/var
        z=np.stack([score.real,score.imag],axis=3).reshape(n,-1)[:,np.argsort(perm)]
        s=(abs(he)**2/var).reshape(n,k)
        return z,s,pilots,y,var
    first,s,pilots,obs,var=observe(0)
    x=features(first,s)
    single,pass1,it1,metric1=f(first,c)
    # Independent, imperfect calibration of noise power. No true SIR or channel inputs.
    err=np.random.default_rng(seed+85000000).uniform(-3,3,(n,1))
    est=10**((err-snr)/10)
    nv=np.broadcast_to(est,(n,k))
    z=joint(pilots[~pass1],obs[~pass1],nv[~pass1])
    ll=np.stack([z.real,z.imag],axis=-1).reshape(len(z),2*k*d)[:,np.argsort(perm)]
    goodj=pass1&False; passj=goodj.copy(); itj=np.zeros(n,int)
    if len(z):goodj[~pass1],passj[~pass1],itj[~pass1],_=f(ll,c[~pass1])
    extra=dict(goodj=goodj,passj=passj,itj=itj,noise_db=err-snr,
               residual_db=10*np.log10(var[:,:,0].mean(1,keepdims=True)/est))
    second,t,*_=observe(1)
    mix=first+second
    both,pass2,it2,metric2=f(mix,c)
    y=features(mix,s+t)
    agree=(np.sign(first)==np.sign(second)).mean(1)
    y=np.column_stack([y,x[:,0],np.log1p(t).mean(1),agree])
    data=pd.DataFrame(np.c_[x,y],columns=['x'+str(i) for i in range(x.shape[1])]+['y'+str(i) for i in range(y.shape[1])])
    for name,val in dict(**extra,metric1=metric1,metric2=metric2,snr=snr,sir=sir,rho=rho,good1=single,pass1=pass1,it1=it1,good2=both,pass2=pass2,it2=it2).items():
        data[name]=val.ravel()
    data['seed']=seed
    return data

profiles=('mixed','noise','interference','persistent','reliable')
if __name__=='__main__':
    import sys
    split=sys.argv[1]
    count,ofs={'dev':(8000,25000000),'test':(20000,40000000)}[split]
    Path('pairs').mkdir(exist_ok=True)
    with ProcessPoolExecutor(int(os.getenv('JOBS','7'))) as pool:
        for k in ['nb','rc']:
            for case in profiles:
                q=pd.concat(pool.map(batch,[(k,case,i,500,ofs) for i in range(count//500)]),ignore_index=True)
                assert len(q)==count and np.isfinite(q.values.astype(float)).all()
                q.to_csv(f'pairs/{split}_{k}_{case}.csv.gz',index=False,float_format='%.9g')
                print(k,case,len(q),flush=True)
