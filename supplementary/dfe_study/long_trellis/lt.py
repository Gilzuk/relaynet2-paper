"""Long channels: linear DFE of the article against the same filter with a trellis of a few states behind it. Channels, code and noise of ../more_learning/cheap/hops.py.
python lt.py WORKDIR tune|test ...   (WORKDIR: a built copy of ../transfer200).  Rules: PROTOCOL.md"""
import sys,time; from pathlib import Path; LT=Path(__file__).resolve().parent; sys.path.insert(0,str(LT.parent/'more_learning'/'cheap'))
import hops as H; from hops import *
_t=LT/f'lt_{os.getpid()}.so'; subprocess.run(f'g++ -O3 -ffast-math -march=native -fPIC -shared {LT}/lt.cpp -o {_t}'.split(),check=True); ltf=c.ct.CDLL(str(_t)).lt; _t.unlink(); ltf.argtypes=[I_]*6+[c.ct.c_double,c.C]+[N1]*2; ltf.restype=None
def rxl(y,p,D,K,mu):
    q=np.empty(len(y)); S_,B,F_=WIN[D]; ltf(len(y),S_,B,F_,K,P,mu,y,p,q); return q
def tune(a):
    """relay only: wrong frames, wrong symbols for every (K, step)"""
    w,b,snr,cf=a; info,hop=link(w,b,snr); _,t,p,y,D=hop(info,0); r=[]
    for K,mu in cf: q=rxl(y,p,D,K,mu); r.append([(decode(mn(q,p))!=info).any(1).sum(),(np.sign(q[SL])!=t[SL]).sum()])
    if b%50==0: assert np.allclose(first(y,p,D,cf[0][1])[0],rxl(y,p,D,1,cf[0][1]),atol=1e-6)   # one state = the linear DFE
    return r
if __name__=='__main__' and sys.argv[2]=='tune':
    w=sys.argv[3]; w=w if w=='echo' else int(w); snr=float(sys.argv[4]); n=int(sys.argv[5]); Ks=[int(k) for k in sys.argv[6].split(',')]; cf=[(K,m) for K in Ks for m in ((.025,.05,.1,.2) if w=='echo' else (.025,.05,.1,.2))]; T=time.time()
    z=run(tune,[(w,257000+b,snr,cf) for b in range(n)]).astype(float)
    for (K,m),f,s in zip(cf,z[:,:,0].mean(0)*100/F,z[:,:,1].mean(0)/(404*F)): print(w,snr,'states',2**(K-1),'step',m,'bad relay frames %.3f%%'%f,'symbol errors %.5f'%s)
    print(round(time.time()-T),'s')
STEP={5:(.025,.05,.05),20:(.05,.025,.05),40:(.1,.1,.1),70:(.1,.1,.1),'echo':(.2,.2,.2),'hop2':(.025,)*3}; NM=['1 state','4 states','16 states','second look']
def trial2(a):
    w,b,snr=a; info,hop=link(w,b,snr); r=[]; k2='echo' if w=='echo' else 'hop2'
    def rx(i,key,v):
        if i==3: return node(key,v,only=3)[0][3]
        _,t,p,y,D=v; return decode(mn(rxl(y,p,D,2*i+1,STEP[key][i]),p))
    for i in range(4):
        R=rx(i,w,hop(info,0)); E=rx(i,k2,hop(R,1))!=info; r+=[(R!=info).any(1).sum(),E.any(1).sum(),E.sum()]
    return r
if __name__=='__main__' and sys.argv[2]=='test':
    w=sys.argv[3]; w=w if w=='echo' else int(w); lo,hi=int(sys.argv[4]),int(sys.argv[5]); T=time.time(); z=run(trial2,[(w,700000+b,11 if w=='echo' else 14) for b in range(lo,hi)]); np.savez_compressed(LT/f'test_{w}_{lo}.npz',z=z.astype('i4')); print(w,lo,hi,(z.reshape(-1,4,3).mean(0)[:,1]*100/F).round(3),round(time.time()-T),'s')
if __name__=='__main__' and sys.argv[2]=='collect':
    rows=[]; Z={k:np.concatenate([np.load(f)['z'] for f in sorted(LT.glob(f'test_{k}_*.npz'))]).reshape(-1,4,3).astype(float) for k in ('5','20','40','70','echo')}; assert [len(v) for v in Z.values()]==[3000]*4+[900]; Z['halls pooled']=np.concatenate([Z[k] for k in ('5','20','40','70')])
    for k,z in Z.items():
        for i,nm in enumerate(NM):
            r=dict(condition=k,receiver=nm,trials=len(z),relay_bad_pct=z[:,i,0].mean()*100/F,dest_bad_pct=z[:,i,1].mean()*100/F,dest_ber=z[:,i,2].mean()/7600)
            for j,t in ((0,'one_state'),(3,'second_look')): d=(z[:,i,1]-z[:,j,1])*100/F; h=1.96*d.std(ddof=1)/len(d)**.5; r|={f'minus_{t}':d.mean(),f'{t}_lo':d.mean()-h,f'{t}_hi':d.mean()+h}
            rows.append(r)
    r=pd.DataFrame(rows); r.to_csv(LT/'results.csv',index=False,float_format='%.5g'); print(r.round(4).to_string())
