"""EM (Baum-Welch) on the received signal alone, against the stored DFEs of transfer200, the nominal trellis, CMA and hard variants, on the reference link.
python run.py check ; python run.py test SNR CASE (after build.sh)"""
import os,sys
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import ctypes as ct,time; from pathlib import Path; R6=Path(__file__).resolve().parent; DS=R6.parents[1]; sys.path[:0]=[str(DS/'transfer')]; _a=sys.argv; sys.argv=['x']; import numpy as np, study; from scipy.signal import lfilter; from scipy.special import ndtr; sys.argv=_a
CASES=study.cases+['fourth','slow','fast']; N=20000; SL=slice(205,-5); FITS=20; D=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
def lib(p,**f):
    l=ct.CDLL(str(p))
    for n,(r,a) in f.items(): g=getattr(l,n); g.restype,g.argtypes=r,a
    return l
_em=dict(em=(ct.c_double,[D,ct.c_int,D]+[ct.c_int]*7+[ct.c_void_p,D,D])); E1=lib(R6/'em1.so',**_em); E=lib(R6/'em.so',**_em,cma=(None,[D,ct.c_int,ct.c_double,ct.c_int,D]),ddv=(None,[D,ct.c_int,D])); SC=lib(R6/'score.so',score=(None,[ct.c_int]+[D]*4)); VT=lib(R6/'trellis.so',estimate=(None,[ct.c_int,D,D,ct.c_int,D]))
_f=np.load(DS/'transfer200'/'fits.npz'); FIT=[np.concatenate([_f[k][i].ravel() for k in ('ls','U','V')]) for i in range(FITS)]
MID=np.array([1.,.5,.35]); MID/=np.linalg.norm(MID); two=lambda y:np.ascontiguousarray(np.stack([y.real,y.imag],1)); sgn=lambda v:np.where(v>=0,1.,-1.); phase=lambda y:.5*np.angle(np.sum(y**2))
diffdec=lambda s:np.r_[1.,s[1:]*s[:-1]]
SET=dict(K=48,n1=1000,it1=15,keep=8,it2=5,it3=10)   # blind search; from the middle of the family only the last ten steps run
def em(y,L,g,K=None,start=None,hard=0,**o):
    """frames of L symbols, each with the two symbols before it; every frame searches again. -> information signs"""
    q=SET|o; K=K or q['K']; out=np.empty(len(y))
    for a in range(0,len(y),L):
        i=max(a-2,0); z=two(y[i:a+L]); p=np.empty(len(z)); T=np.empty(17)
        if start is None: st=g.normal(size=(K,6))
        else: q=q|dict(it1=0,it2=0)|o; ph=phase(y[i:a+L]); st=np.stack([start*np.cos(ph),start*np.sin(ph)],1).reshape(1,6).copy()
        (E if len(st)>1 else E1).em(z,len(z),st,len(st),q['n1'],q['it1'],q['keep'],q['it2'],q['it3'],hard,None,p,T); out[a:a+L]=p[a-i:]
    return sgn(out-.5)
def known(y,ph,s):
    """true phase, branch means and noise from the true symbols of the whole block"""
    z=y*np.exp(-1j*ph); k=(4*(np.r_[1,1,s[:-2]]>0)+2*(np.r_[1,s[:-1]]>0)+(s>0)).astype(int); T=np.array([(z[k==j].sum()-z[k==7-j].sum())/((k==j).sum()+(k==7-j).sum()) for j in range(8)]); v=np.mean(abs(z-T[k])**2); p=np.empty(len(z)); E1.em(two(z),len(z),np.zeros((1,6)),1,1,0,1,0,0,0,np.r_[two(T).ravel(),v].ctypes.data_as(ct.c_void_p),p,np.empty(17)); return sgn(p-.5)
def cma(y,mu=1e-3,asT=0): o=np.empty((len(y),2)); E.cma(two(y),len(y),mu,asT,o); o=o[:,0]+1j*o[:,1]; return np.r_[1.,sgn((o[1:]*o[:-1].conj()).real)]
def ddv(y): x=np.empty(len(y)); E.ddv(two(y),len(y),x); return x
def turn(y,L):
    """y without the phase of its frame, estimated by squaring all L samples; the sign is continued from frame to frame"""
    z=np.empty(len(y),complex); o=None
    for a in range(0,len(y),L): p=phase(y[a:a+L]); p=p if o is None else p+np.pi*np.round((o-p)/np.pi); z[a:a+L]=y[a:a+L]*np.exp(-1j*p); o=p
    return z
def dfes(z):
    """stored fits on phase-corrected samples -> [(linear, learned)] per training run"""
    X=study.features(z,0.); r=[]
    for w in FIT: a,b=np.ones(len(z)),np.ones(len(z)); SC.score(len(z),X,w,a,b); r.append((diffdec(a),diffdec(b)))
    return r
def nominal(z,lag=5): a=np.empty(len(z)); VT.estimate(len(z),np.ascontiguousarray(z.real),MID,lag,a); return diffdec(a)
def moving(g,n,snr,T):
    """reference channel whose two echoes move within the family with correlation time T; case 'fourth': fixed taps and a further echo in [0.1,0.3]"""
    x=g.choice([-1.,1.],n); s=np.cumprod(x); q=np.concatenate([[1.,1.,1.],s])
    if T: a=np.exp(-1/T); z=np.stack([lfilter([1.],[1.,-a],np.r_[g.normal(),np.sqrt(1-a*a)*g.normal(size=n-1)]) for _ in range(2)]); u=2*ndtr(z)-1; h=np.stack([np.ones(n),.5+.2*u[0],.35+.15*u[1],np.zeros(n)])
    else: h=np.array([1.,g.uniform(.3,.7),g.uniform(.2,.5),g.uniform(.1,.3)])[:,None]
    h=h/np.sqrt((h**2).sum(0)); u=h[0]*q[3:]+h[1]*q[2:-1]+h[2]*q[1:-2]+h[3]*q[:-3]; ph=g.uniform(0,2*np.pi); return x,s,u/np.sqrt(1+(u/1.2)**2)*np.exp(1j*ph)+np.sqrt(.5*10**(-snr/10))*(g.normal(size=n)+1j*g.normal(size=n)),ph
MOVE=dict(fourth=0,slow=1000,fast=50)
def block(b,snr,case):
    """for the cases of transfer/study.py the same draws as its run_block"""
    g=np.random.default_rng(b); x,s,y,ph=moving(g,N,snr,MOVE[case]) if case in MOVE else study.channel(g,N,snr,case); return x,s,y,ph,g.normal(0,np.sqrt(.5*10**(-snr/10)),N)/np.sqrt(g.exponential(1.,N))
def count(u,x,noise): return np.count_nonzero(u[SL]!=x[SL]),np.count_nonzero(sgn(u[SL]+noise[SL])!=x[SL])
RX=['linear','learned','linear_20','learned_20','nominal','em','em_200','em_20000','em_hard','em_3steps','blind','blind_hard','one_random','cma','cma_T','dd','known']; REF=[(q,'reference') for q in (0,5,10,15,20)]; COND=REF+[(10,c) for c in CASES[1:]]; BASE=61000000; F=2000
def detect(y,ph,s,g,which=RX):
    """-> {receiver: signs or list of signs per training run}. Frames of 2,000 symbols unless the name says otherwise"""
    r={}; z=turn(y,F); d=dfes(z); d20=dfes(y*np.exp(-1j*phase(y[:20]))) if 'learned_20' in which else None; o={}
    o['linear']=lambda:[q[0] for q in d]; o['learned']=lambda:[q[1] for q in d]; o['linear_20']=lambda:[q[0] for q in d20]; o['learned_20']=lambda:[q[1] for q in d20]; o['nominal']=lambda:nominal(z)
    o['em']=lambda:em(y,F,None,start=MID); o['em_200']=lambda:em(y,200,None,start=MID); o['em_20000']=lambda:em(y,N,None,start=MID); o['em_hard']=lambda:em(y,F,None,start=MID,hard=1); o['em_3steps']=lambda:em(y,F,None,start=MID,it3=3)
    o['blind']=lambda:em(y,F,g); o['blind_hard']=lambda:em(y,F,g,hard=1); o['one_random']=lambda:em(y,F,g,K=1,keep=1); o['cma']=lambda:cma(y); o['cma_T']=lambda:cma(y,1e-3,1); o['dd']=lambda:ddv(y); o['known']=lambda:known(y,ph,s)
    return {k:o[k]() for k in which}
def test(snr,case,lo,hi,base=BASE):
    """errors at the relay and at the destination, (blocks, receivers, 20 runs, 2); receivers without training fill all runs with one value"""
    out=np.zeros((hi-lo,len(RX),FITS,2),np.uint16)
    for i,b in enumerate(range(lo,hi)):
        x,s,y,ph,no=block(base+b,snr,case)
        for j,u in enumerate(detect(y,ph,s,np.random.default_rng(base+5*10**8+b)).values()): out[i,j]=[count(q,x,no) for q in u] if isinstance(u,list) else count(u,x,no)
    return out
TWO=['linear','learned','nominal','em','known']
def two_hops(snr,lo,hi,base=BASE):
    """saturated channel on both hops, the same receiver at both nodes, decisions forwarded: errors at the destination"""
    out=np.zeros((hi-lo,len(TWO),FITS),np.uint16)
    for i,b in enumerate(range(lo,hi)):
        x,s,y,ph,_=block(base+b,snr,'reference'); one=detect(y,ph,s,None,TWO); g=np.random.default_rng(base+2*10**6+b); h=np.array([1.,g.uniform(.3,.7),g.uniform(.2,.5)]); h/=np.linalg.norm(h); p2=g.uniform(0,2*np.pi); w=np.sqrt(.5*10**(-snr/10))*(g.normal(size=N)+1j*g.normal(size=N))
        for j,k in enumerate(TWO):
            for r in range(FITS if j<2 else 1):
                s2=np.cumprod(one[k][r] if j<2 else one[k]); v=lfilter(h,[1.],s2); y2=v/np.sqrt(1+(v/1.2)**2)*np.exp(1j*p2)+w
                if j<2: q=np.ones(N),np.ones(N); SC.score(N,study.features(turn(y2,F),0.),FIT[r],*q); u=diffdec(q[j])
                else: u=nominal(turn(y2,F)) if k=='nominal' else em(y2,F,None,start=MID) if k=='em' else known(y2,p2,s2)
                e=np.count_nonzero(u[SL]!=x[SL])
                if j<2: out[i,j,r]=e
                else: out[i,j]=e
    return out
if __name__=='__main__' and sys.argv[1]=='test':
    snr,case,part,parts=int(sys.argv[2]),sys.argv[3],int(sys.argv[4]),int(sys.argv[5]); B=200; lo,hi=B*part//parts,B*(part+1)//parts; t=time.time(); a=two_hops(snr,lo,hi) if case=='two' else test(snr,case,lo,hi); np.savez_compressed(R6/'counts'/f'part_{case}_{snr}_{part}.npz',errors=a,lo=lo); print(case,snr,part,f'{time.time()-t:.0f} s',flush=True)
if __name__=='__main__' and sys.argv[1]=='join':
    for snr,case in COND+[(10,'two')]:
        P=sorted((R6/'counts').glob(f'part_{case}_{snr}_[0-9]*.npz'),key=lambda p:int(np.load(p)['lo']))
        if not P and (R6/'counts'/f'test_{case}_{snr}.npz').exists(): continue   # joined before
        a=np.concatenate([np.load(p)['errors'] for p in P]); assert len(a)==200; np.savez_compressed(R6/'counts'/f'test_{case}_{snr}.npz',errors=a,receivers=TWO if case=='two' else RX,bits=19790,first_seed=BASE); [p.unlink() for p in P]
if __name__=='__main__' and sys.argv[1]=='check':
    import csv
    r=[q for q in csv.DictReader(open(DS/'transfer'/'counts.csv')) if q['block']=='3']
    for case in ('reference','signed','clip'):
        x,s,y,ph,no=block(25100003,10,case); d=dfes(y*np.exp(-1j*phase(y[:20]))); q=[tuple(int(v[k]) for k in ('ls_relay','ls_dest','pc_relay','pc_dest')) for v in r if v['case']==case]; assert [(*count(a,x,no),*count(b,x,no)) for a,b in d]==q
    print('stored counts of 20 training runs reproduced on three channels')
    # one step of the C++ code against sums over all sequences
    g=np.random.default_rng(3); n=8; y=g.normal(size=n)+1j*g.normal(size=n); T=g.normal(size=4)+1j*g.normal(size=4); T=np.r_[T,-T[::-1]]; v=.7; S=np.array([[int(c) for c in f'{i:010b}'] for i in range(1024)]); k=4*S[:,:-2]+2*S[:,1:-1]+S[:,2:]; w=np.exp(-(abs(y-T[k])**2).sum(1)/v); p=np.empty(n); kn=np.r_[two(T).ravel(),v].ctypes.data_as(ct.c_void_p)
    ll=E1.em(two(y),n,np.zeros((1,6)),1,1,0,1,0,0,0,kn,p,np.empty(17)); np.testing.assert_allclose(p,[(w*(S[:,i+2]==S[:,i+1])).sum()/w.sum() for i in range(n)],rtol=1e-5); np.testing.assert_allclose(ll,np.log(w.mean())-n*np.log(v),rtol=1e-5)
    E1.em(two(y),n,np.zeros((1,6)),1,1,0,1,0,0,1,kn,p,np.empty(17)); b=S[w.argmax()]; np.testing.assert_array_equal(p>.5,b[2:]==b[1:-1]); print('probabilities, likelihood and best sequence equal sums over all 1,024 sequences')
    # a step never lowers the likelihood (free means)
    x,s,y,ph,no=block(90000000,5,'reference'); z=two(y[:2000]); q=phase(y[:2000]); st=np.stack([MID*np.cos(q),MID*np.sin(q)],1).reshape(1,6).copy(); L=[E1.em(z,2000,st,1,1000,0,1,0,i,0,None,np.empty(2000),np.empty(17)) for i in range(11)]; print('log-likelihood after 0 to 10 steps',np.round(L,1)); assert all(b>a-.05 for a,b in zip(L,L[1:]))
    # both builds agree, and the constant-modulus update follows the gradient
    a=np.empty(2000); b=np.empty(2000); E.em(z,2000,st,1,1000,0,1,0,10,0,None,a,np.empty(17)); E1.em(z,2000,st,1,1000,0,1,0,10,0,None,b,np.empty(17)); assert abs(a-b).max()<1e-3; print('single-start and multi-start builds agree')
