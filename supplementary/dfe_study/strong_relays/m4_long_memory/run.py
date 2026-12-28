"""Longer memory on the saturated channel. python run.py train SNR FAMILY | test SNR FAMILY [dev BLOCKS] | check | analyse.  Rules: PROTOCOL.md"""
import sys,time,json,ctypes as ct,subprocess
from pathlib import Path
R4=Path(__file__).resolve().parent; sys.path.insert(0,str(R4.parent/'m2_strong_relays'/'scripts'))
from train import *                 # base.py, common.py: frame, amplifier, linear and Volterra DFE, learned DFE, averages
PROF={'gentle':([.5,.35,.25,.18,.13,.09,.065,.045,.03,.02],[.2,.15,.10,.075,.055,.04,.03,.02,.013,.009]),   # first six taps: ../m1_pilot_selector
      'slow':([.5,.44,.38,.33,.29,.25,.22,.19,.17,.15],[.2,.18,.15,.13,.12,.10,.09,.08,.07,.06])}
FAM=[(p,L,T) for p in PROF for L in (7,9,11) for T in (0,1000,50)]; name=lambda f:f'{f[0]}_L{f[1]}_T{f[2]}'
TAGS=dict(train=74001,init=74002,val=74003,test=74004,dev=74999); RED=(3,5,7); HID=(12,24); VAL=120; GRID=C2['step_grid']
RX=['L','V','N','T']+[f'R{1<<(k-1)}' for k in RED]
_l=None
def red(z,m,K,step):
    global _l
    if _l is None: _l=ct.CDLL(str(R4/'reduced.so')); i=ct.c_int; A=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS'); _l.reduced.argtypes=[i]*5+[A,A,A,ct.c_double,A]; _l.reduced.restype=None
    d=np.empty(n); _l.reduced(n,P,m['L'],K,LAG,z,PILOT,m['mu'],step,d); return d
def compile_(): subprocess.run(['g++','-O3','-march=native','-ffp-contract=off','-shared','-fPIC','reduced.cpp','-o','reduced.so'],cwd=R4,check=True); build()
def channel(g,f):
    p,L,T=f; a=np.array(PROF[p][0]),np.array(PROF[p][1]); e=g.normal(size=(10,n))
    if T: rho=np.exp(-1./T); e[:,1:]*=np.sqrt(1-rho*rho); z=c1.lfilter([1.],[1.,-rho],e,axis=1)
    else: z=e[:,:1]
    return (a[0][:,None]+a[1][:,None]*(2*c1.ndtr(z)-1))[:L-1],np.exp(1j*g.uniform(0,2*np.pi))
def ndfe(z,m,step):
    d=np.empty(n);q=np.empty(n); c1.lib().ndfe(n,P,m['L']-1,m['V'].size,z,PILOT,m['U'],m['V'],step,d,q); return d
def frames4(f,snr,tag,ids):
    o=[]
    for b in ids: g=np.random.default_rng([tag,FAM.index(f),snr,b]); ch=channel(g,f); x,s=draw_bits(g); o.append((align(transmit(s,ch,draw_noise(g,snr))),s,x))
    return [np.array(v) for v in zip(*o)]
def detect(k,z,m):
    s=m['step_'+k]
    return ndfe(z,m,s) if k=='N' else run_V(z,m,s,k)[0] if k in 'LV' else red(z,m,m['L'] if k=='T' else int(np.log2(int(k[1:])))+1,s)
def train(f,snr):
    L=f[1]; t0=time.time(); m=dict(L=L); q=R['blocks']//3; one=frames4(f,snr,TAGS['train'],range(R['blocks'])); mix=[frames4(f,s,TAGS['train'],range(1000+i*q,1000+(i+1)*q)) for i,s in enumerate(R['mixture_db'])]
    data=dict(one=inputs(*one[:2],L),mix=inputs(np.concatenate([v[0] for v in mix]),np.concatenate([v[1] for v in mix]),L)); X,Y=data['one']; m['mu'],_,_=train_trellis(X,Y,L); m['mu']=np.ascontiguousarray(m['mu'],float)
    Zv,_,Xv=frames4(f,snr,TAGS['val'],range(VAL)); row=dict(family=name(f),snr=snr)
    def search(k,cands):
        out=[(errs([detect(k,z,{**m,**pa,'step_'+k:s}) for z in Zv],Xv),s,lab,pa) for lab,pa in cands for s in GRID]; e,s,lab,pa=min(out,key=lambda o:o[0]); m.update(pa); m['step_'+k]=s; row.update({'val_'+k:e/(N*VAL),'step_'+k:s,'choice_'+k:lab})
    search('L',[(d,dict(w_L=fit_ls(*data[d],[]),id_L=np.zeros((0,3),np.int32))) for d in data])
    search('V',[(f'{d}_c{c}f{fb}',dict(id_V=(i:=monomials(L,c,fb)),w_V=fit_ls(*data[d],i))) for d in data for c,fb in C2['volterra_candidates']])
    def net(d,h,i): c1.H=h; import train_receivers as tr; tr.H=h; U,W,_,_=tr.train_ndfe(*data[d],[TAGS['init'],snr,FAM.index(f),h,i]); return dict(U=np.ascontiguousarray(U,float),V=np.ascontiguousarray(W,float))
    search('N',[(f'{d}_h{h}_init{i}',net(d,h,i)) for d in data for h in HID for i in range(2)])
    for k in RX[3:]: search(k,[('one',{})])
    row['units_N']=m['V'].size; row['seconds']=round(time.time()-t0,1); np.savez(R4/'checkpoints'/f'{name(f)}_{snr}.npz',**m); json.dump(row,open(R4/'results'/f'train_{name(f)}_{snr}.json','w'),default=float); print(row,flush=True)
def test(f,snr,tag,B):
    q=np.load(R4/'checkpoints'/f'{name(f)}_{snr}.npz'); m={k:(q[k].item() if q[k].ndim==0 else q[k]) for k in q.files}; out=np.zeros((B,2,len(RX)),'u2')
    for b in range(B):
        g=np.random.default_rng([TAGS[tag],FAM.index(f),snr,b]); x,s=draw_bits(g); c,w,c2,w2=channel(g,f),draw_noise(g,snr),channel(g,f),draw_noise(g,snr); z=align(transmit(s,c,w))
        for j,k in enumerate(RX): d=detect(k,z,m); e=detect(k,align(transmit(d,c2,w2)),m); out[b,:,j]=bit_errors(d,x),bit_errors(e,x)
    np.savez_compressed(R4/'counts'/f'{tag}_{name(f)}_{snr}.npz',errors=out,receivers=RX,bits=N); print(tag,name(f),snr,dict(zip(RX,(out[:,1].mean(0)/N).round(5))),flush=True)
def check():
    """the reduced trellis with all states equals the trellis of M1 for L = 7"""
    f=('gentle',7,1000); Z,S,X=frames4(f,10,TAGS['dev'],range(5)); Xi,Y=inputs(Z,S,7); mu=np.ascontiguousarray(train_trellis(Xi,Y,7)[0],float); m=dict(L=7,mu=mu); assert all((red(z,m,7,.02)==c1.run_T(z,m,step=.02)[0]).all() for z in Z); print('full trellis equals M1')
if __name__=='__main__':
    a=sys.argv[1:]
    if a[0]=='check': compile_(); check()
    elif a[0]=='train': train(FAM[int(a[2])],int(a[1]))
    elif a[0]=='test': test(FAM[int(a[2])],int(a[1]),*(('dev',int(a[4])) if len(a)>3 else ('test',300)))
