from fit import *
import ctypes as ct
from pathlib import Path
C=ct.CDLL('./replay.so')
P=ct.c_void_p
I=ct.c_int
C.tune.argtypes=[P,I,I,I,ct.c_double,P,I,I,P]
C.tune.restype=None
C.evaluate.argtypes=[P,I,I,I,P,I,P];C.evaluate.restype=None
X=[0.1,0.25,0.5,1.,2.,5.,10.]
Q=np.array([.0002,.0005,.001,.002,.003,.004,.005,.007,.01,.015,.02,.025,.03,.04,.05,.06,.075,.09,.11,.13,.15,.18,.2,.225,.25,.275,.3,.33,.36,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95,.99])
chans={'nb':['EPA','ETU','EVA','robot1'],'rc':['TDL-A30','TDL-C300','TDL-B100','robot1']}
def pack(w,seed,split,channels):
    mdl=dict(np.load(f'out/{w}_{seed}.npz'))
    a,_,false=crc.views(w,inputs_split(w,split,channels))
    d=data(w,a)
    return d,mod[w].scores(mdl,d),false.any(1)
def matrix(w,bundle,mode,grid):
    d,s,f=bundle;n=len(f);r=np.zeros((n,20),dtype='u1')
    r[:,19]=f
    if w=='rc':
        r[:,:2]=d['ok'];r[:,5:7]=d['it']
        pick=(mode,2,3+mode)
    else:
        cl=d['closed'];r[:,:5]=np.where(cl>0,cl==3,d['ok']);r[:,5:10]=cl>0
        pick=(4 if mode else 0,1,5 if mode else 2,3)
    for k,i in enumerate(pick):
        v=np.searchsorted(grid[i],s[i],side='right').reshape(n,-1)
        if k==3:v=v[:,:3]
        pos=[10,11,12,16][k];r[:,pos:pos+v.shape[1]]=v
    return r
def ev(w,r,mode,tt):
    tt=np.ascontiguousarray(tt,dtype=np.int32);out=np.empty((len(tt),len(r),4))
    C.evaluate(r.ctypes.data,len(r),w=='rc',mode,tt.ctypes.data,len(tt),out.ctypes.data)
    return out
def check(w,b,mode,r,grid):
    d,s,bad=b
    rng=np.random.default_rng(42)
    test=np.vstack([np.zeros((1,4)),rng.integers(0,len(Q)+1,(14,4))]).astype('i')
    pred=ev(w,r,mode,test)
    for i,t in enumerate(test):
        ids=[mode,2,3+mode] if w=='rc' else [4 if mode else 0,1,5 if mode else 2,3]
        orig=[LO]*len(s)
        for k,pos in enumerate(ids): orig[pos]=LO if not t[k] else grid[pos][t[k]-1]
        a,z=out(w,d,s,orig,0,16)
        np.testing.assert_array_equal(pred[i,:,0],a&~bad)
        np.testing.assert_allclose(pred[i,:,1]+pred[i,:,2],z,rtol=1e-10)
    # Original all-site selector is an upper bound on the number of charged scores.
    for i,t in enumerate(test):
        orig=[LO]*len(s)
        for k,pos in enumerate(ids):orig[pos]=LO if not t[k] else grid[pos][t[k]-1]
        a,z=out(w,d,s,orig,1,16)
        assert np.all(pred[i,:,1:].sum(1)<=z+1e-4)
def fit_thresholds(job):
    w,seed=job;file=f'out/price_{w}_{seed}.npz'
    if Path(file).exists():return file
    b=pack(w,seed,'cal',TRAIN[w]);s=b[1]
    grid=np.stack([np.quantile(v,Q).astype('i8') for v in s])
    prices=np.geomspace(.008,40,19)*PRICE[w]
    tt=np.empty((2,len(X),len(prices),4),dtype='i')
    for m in range(2):
        r=matrix(w,b,m,grid)
        check(w,b,m,r,grid)
        for i,x in enumerate(X):
            C.tune(r.ctypes.data,len(r),w=='rc',m,x,prices.ctypes.data,len(prices),len(Q),tt[m,i].ctypes.data)
    np.savez(file,thresholds=tt,grid=grid,prices=prices)
    return file
if __name__=='__main__':
    with mp.get_context('fork').Pool(int(os.getenv('JOBS',3))) as pool:
        for path in pool.imap_unordered(fit_thresholds,[(w,i) for i in range(3) for w in ['nb','rc']]): print(path,flush=True)

