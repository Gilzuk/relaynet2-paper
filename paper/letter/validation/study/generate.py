from gen_sync import *
import imp,crc,time,sys,os,multiprocessing as mp
from pathlib import Path
torch.set_num_threads(1)
CH={'rc':['TDL-A30','TDL-C300','robot0','TDL-B100','robot1'],'nb':['EPA','ETU','robot0','EVA','robot1']}
def toeplitz(X,G,tau,nu,early=None):
    n,_,K=X.shape
    if not n:return np.empty((n,14,K),np.complex64)
    k=np.arange(K)-(K-1)/2
    o=np.zeros((n,14,K),np.complex64)
    XG=X*G[:,None]
    early=np.zeros(n) if early is None else early
    for m in range(14):
        a0=ST[m+1]-early
        for l in (m,m+1,m+2):
            s=ST[l]+tau;lo,hi=np.maximum(a0,s-CP[l]),np.minimum(a0+T,s+T)
            w=hi-lo; u=w>1e-12
            if not u.any():continue
            f=(np.arange(-(K-1),K)[None]*15e3+nu[u,None]);c,W=((lo+hi)/2)[u,None],w[u,None]
            ker=(W/T*np.sinc(f*W)*np.exp(2j*np.pi*f*c))
            z=XG[u,l]*np.exp(-2j*np.pi*k[None]*15e3*s[u,None])
            # kernel index i-j; use reversed kernel to construct the convolution
            z=np.fft.ifft(np.fft.fft(z,2*K,axis=1)*np.fft.fft(ker[:,::-1],2*K,axis=1),axis=1)[:,K-1:2*K-1]
            o[u,m]+=z*np.exp(2j*np.pi*k[None]*15e3*ST[m+1])
    return o
def task(t):
 w,ch,kind,n,seed=t
 base=f'data/{w}_{kind}_{ch}.npz'
 if Path(base).exists():return base+' cached'
 start=time.time()
 D=[]
 for j in range(0,n,250):
    m=min(250,n-j); sd=seed+j//250
    s,snr,sir=make[w](ch,m,sd,**(dict(SYNC,nu=(-200,200)) if kind in ('fit','cal') else SYNC))
    if kind=='sync':a,b,q,hit=believed(w,ch,s,sd,snr,sir)
    else:
        r=np.random.default_rng(sd+900)
        a,b=s['tau']+r.uniform(-.5,.5,m),s['nu']+r.uniform(-50,50,m)
    D.append(go(w,s,libs[w],a,b))
 np.savez_compressed(base,o=np.concatenate(D))
 return (w,ch,kind,n,round(time.time()-start,1))
if __name__=='__main__':
 libs={w:crc.lib(w) for w in CH}
 for k in (12,72):
    r=np.random.default_rng(39)
    args=(r.normal(size=(10,16,k))+1j*r.normal(size=(10,16,k)),r.normal(size=(10,k)),r.uniform(-6e-6,6e-6,10),r.uniform(-450,450,10))
    np.testing.assert_allclose(toeplitz(*args),imp.mix(*args),atol=1.e-6,rtol=1.e-6)
 imp.mix=toeplitz
 tasks=[]
 for i,(kind,idx,n) in enumerate([('fit',[0,1,2],6000),('cal',[0,1,2],3000),('test',[0,1,3,4],5000),('sync',[0,1,3,4],2000)]):
    if len(sys.argv)>1 and kind not in sys.argv[1:]:continue
    for j in idx:
        for u,w in enumerate(CH):tasks.append((w,CH[w][j],kind,n,1720000000+100000*i+5000*j+u*2000))
 with mp.get_context('fork').Pool(int(os.getenv('JOBS',4))) as pool:
    for result in pool.imap_unordered(task,tasks):print(result,flush=True)

