"""Saturated channels too long for a table of averages. python run.py check | train SNR FAMILY | test SNR FAMILY.  Rules: PROTOCOL.md"""
import sys,time,json,ctypes as ct,subprocess
from pathlib import Path
R5=Path(__file__).resolve().parent; sys.path.insert(0,str(R5.parent/'m2_strong_relays'/'scripts'))
from train import *
import train_receivers as tr
def prof(q,n_=30): m=.5*q**np.arange(n_); return m,.4*m
PROF={'gentle':prof(.72),'slow':prof(.87)}
FAM=[(p,L,T) for p in PROF for L in (15,21,31) for T in (0,1000,50)]+[(p+'-pre',15,T) for p in ('gentle','slow') for T in (0,1000)]; name=lambda f:f'{f[0]}_L{f[1]}_T{f[2]}'
# '-pre': ideal predistortion, the amplifier is linear up to its saturation level and clips there
_rapp=c1.amplify
def amp(f): c1.amplify=(lambda u:np.clip(u,-c1.CFG['amplifier_A'],c1.CFG['amplifier_A'])) if f[0].endswith('-pre') else _rapp
TAGS=dict(train=75001,init=75002,val=75003,test=75004,dev=75999); HID=(24,96); VAL=120; NG=32; CS=C2['step_grid']+[.16,.32]
RX=['L','V','N','A16','C1','C4','C16','C64']      # A16: table of averages over the newest 11 symbols only; Ck: curve trellis with k states
_l=None
def lib5():
    global _l
    if _l is None:
        A=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS'); i,x=ct.c_int,ct.c_double; _l=ct.CDLL(str(R5/'curve.so'))
        _l.curve_trellis.argtypes=[i]*5+[A]*4+[i,x,x,A]; _l.ndfe_all.argtypes=[i]*4+[A]*4+[x,A]; _l.curve_trellis.restype=_l.ndfe_all.restype=None
        _l.red=ct.CDLL(str(R5.parent/'m4_long_memory'/'reduced.so')).reduced; _l.red.argtypes=[i]*5+[A,A,A,x,A]; _l.red.restype=None
    return _l
def compile_():
    o=['g++','-O3','-march=native','-ffp-contract=off','-shared','-fPIC']; subprocess.run(o+['curve.cpp','-o','curve.so'],cwd=R5,check=True); subprocess.run(o+['reduced.cpp','-o','reduced.so'],cwd=R5.parent/'m4_long_memory',check=True); build()
def channel(g,f):
    p,L,T=f; amp(f); a=PROF[p.split('-')[0]]; e=g.normal(size=(30,n))
    if T: rho=np.exp(-1./T); e[:,1:]*=np.sqrt(1-rho*rho); z=c1.lfilter([1.],[1.,-rho],e,axis=1)
    else: z=e[:,:1]
    return (a[0][:,None]+a[1][:,None]*(2*c1.ndtr(z)-1))[:L-1],np.exp(1j*g.uniform(0,2*np.pi))
def frames5(f,snr,tag,ids):
    o=[]
    for b in ids: g=np.random.default_rng([tag,FAM.index(f),snr,b]); ch=channel(g,f); x,s=draw_bits(g); o.append((align(transmit(s,ch,draw_noise(g,snr))),s,x))
    return [np.array(v) for v in zip(*o)]
def curve_eval(f,um,u): a=np.minimum(abs(u)/um*NG,NG-1e-9); i=a.astype(int); return np.sign(u)*(f[i]+(a-i)*(f[i+1]-f[i])),(f[i+1]-f[i])*NG/um
def fit_curve(X,Y,rounds=8):
    """Alternate: curve = least squares on its grid points given u = S w; weights = Gauss-Newton step given the curve. No amplifier law is used."""
    S=np.c_[Y,X[:,11:]]; z=X[:,5]; w=np.linalg.solve(S.T@S,S.T@z)
    for r in range(rounds):
        u=S@w; um=abs(w).sum()*1.05; a=abs(u)/um*NG; i=np.minimum(a.astype(int),NG-1); q=a-i; B=np.zeros((NG+1,NG+1)); c=np.zeros(NG+1); y=z*np.sign(u)
        for j,k,v in ((i,i,(1-q)**2),(i+1,i+1,q*q),(i,i+1,q*(1-q)),(i+1,i,q*(1-q))): np.add.at(B,(j,k),v)
        np.add.at(c,i,(1-q)*y); np.add.at(c,i+1,q*y); D=np.diff(np.eye(NG+1),2,axis=0); f=np.linalg.solve(B[1:,1:]+1e-4*len(z)*(D.T@D)[1:,1:]+1e-9*np.eye(NG),c[1:]); f=np.r_[0.,f]
        if r==rounds-1: break
        v,k=curve_eval(f,um,u); J=S*k[:,None]; w=w+np.linalg.solve(J.T@J+1e-6*len(z)*np.eye(S.shape[1]),J.T@(z-v))
    v,_=curve_eval(f,um,S@w); return w,f,um,float(np.mean((z-v)**2))
def detect(k,z,m):
    s=m['step_'+k]; d=np.empty(n)
    if k=='N':
        if m['all_N']: lib5().ndfe_all(n,P,m['L']-1,m['V'].size,z,PILOT,m['U'],m['V'],s,d)
        else: c1.lib().ndfe(n,P,m['L']-1,m['V'].size,z,PILOT,m['U'],m['V'],s,d,np.empty(n))
    elif k in 'LV': return run_V(z,m,s,k)[0]
    elif k=='A16': lib5().red(n,P,11,5,LAG,z,PILOT,m['mu'],s,d)
    else: lib5().curve_trellis(n,P,m['L'],int(np.log2(int(k[1:])))+1,LAG,z,PILOT,m['w'],m['f'],NG,m['um'],s,d)
    return d
def train(f,snr):
    L=f[1]; t0=time.time(); m=dict(L=L); q=R['blocks']//3; one=frames5(f,snr,TAGS['train'],range(R['blocks'])); mix=[frames5(f,s,TAGS['train'],range(1000+i*q,1000+(i+1)*q)) for i,s in enumerate(R['mixture_db'])]
    data=dict(one=inputs(*one[:2],L),mix=inputs(np.concatenate([v[0] for v in mix]),np.concatenate([v[1] for v in mix]),L)); X,Y=data['one']
    m['mu']=np.ascontiguousarray(train_trellis(X[:,:21],Y,11)[0],float); m['w'],m['f'],m['um'],mse=fit_curve(X,Y); Zv,_,Xv=frames5(f,snr,TAGS['val'],range(VAL)); row=dict(family=name(f),snr=snr,curve_mse=mse,table_mse=float(train_trellis(X[:,:21],Y,11)[2]))
    def search(k,cands,grid=GRID):
        out=[(errs([detect(k,z,{**m,**pa,'step_'+k:s}) for z in Zv],Xv),s,lab,pa) for lab,pa in cands for s in grid]; e,s,lab,pa=min(out,key=lambda o:o[0]); m.update(pa); m['step_'+k]=s; row.update({'val_'+k:e/(N*VAL),'step_'+k:s,'choice_'+k:lab})
    search('L',[(d,dict(w_L=fit_ls(*data[d],[]),id_L=np.zeros((0,3),np.int32))) for d in data])
    search('V',[(f'{d}_c{c}f{fb}',dict(id_V=(i:=monomials(L,c,fb)),w_V=fit_ls(*data[d],i))) for d in data for c,fb in C2['volterra_candidates']])
    c=[]
    for d in data:
        for h in HID:
            tr.H=h; U,W,_,_=tr.train_ndfe(*data[d],[TAGS['init'],snr,FAM.index(f),h,0]); c+=[(f'{d}_h{h}_{"all" if a else "out"}',dict(U=np.ascontiguousarray(U,float),V=np.ascontiguousarray(W,float),all_N=a)) for a in (0,1)]
    search('N',c)
    for k in RX[3:]: search(k,[('one',{})],CS if k[0]=='C' else GRID)
    row['seconds']=round(time.time()-t0,1); np.savez(R5/'checkpoints'/f'{name(f)}_{snr}.npz',**m); json.dump(row,open(R5/'results'/f'train_{name(f)}_{snr}.json','w'),default=float); print(row,flush=True)
def test(f,snr,B=300):
    q=np.load(R5/'checkpoints'/f'{name(f)}_{snr}.npz'); m={k:(q[k].item() if q[k].ndim==0 else q[k]) for k in q.files}; out=np.zeros((B,2,len(RX)),'u2')
    for b in range(B):
        g=np.random.default_rng([TAGS['test'],FAM.index(f),snr,b]); x,s=draw_bits(g); c,w,c2,w2=channel(g,f),draw_noise(g,snr),channel(g,f),draw_noise(g,snr); z=align(transmit(s,c,w))
        for j,k in enumerate(RX): d=detect(k,z,m); e=detect(k,align(transmit(d,c2,w2)),m); out[b,:,j]=bit_errors(d,x),bit_errors(e,x)
    np.savez_compressed(R5/'counts'/f'test_{name(f)}_{snr}.npz',errors=out,receivers=RX,bits=N); print('test',name(f),snr,{k:float(v) for k,v in zip(RX,(out[:,1].mean(0)/N).round(5))},flush=True)
def check():
    """with a frozen exact model and all states, the curve trellis makes the decisions of the table trellis"""
    g=np.random.default_rng(1); L=5; w=np.array([1.,.5,.35,.25,.15]); f=np.linspace(0,1.5,NG+1); f/=np.sqrt(1+(f/1.2)**2); um=2.5; S=np.array([[1 if j>>l&1 else -1 for l in range(L)] for j in range(32)]); mu=np.ascontiguousarray(curve_eval(f,um,S@w)[0]); z=g.normal(size=n)
    a,b=np.empty(n),np.empty(n); lib5().curve_trellis(n,P,L,L,LAG,z,PILOT,w,f,NG,um,0.,a); lib5().red(n,P,L,L,LAG,z,PILOT,mu,0.,b); assert (a==b).all(); print('curve trellis equals table trellis')
if __name__=='__main__':
    a=sys.argv[1:]
    if a[0]=='check': compile_(); check()
    else: {'train':train,'test':test}[a[0]](FAM[int(a[2])],int(a[1]))
