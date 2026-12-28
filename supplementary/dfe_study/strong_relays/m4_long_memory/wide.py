"""Added after the main test: learned DFE with 48 or 96 units on the 12 primary families at 10 dB, same training frames, validation frames and test blocks.
python wide.py FAMILY   -> counts/wide_*.npz, results/wide_*.json"""
from run import *
import train_receivers as tr
f=FAM[int(sys.argv[1])]; snr=10; L=f[1]; q=R['blocks']//3; t0=time.time(); assert L>7
one=frames4(f,snr,TAGS['train'],range(R['blocks'])); mix=[frames4(f,s,TAGS['train'],range(1000+i*q,1000+(i+1)*q)) for i,s in enumerate(R['mixture_db'])]
data=dict(one=inputs(*one[:2],L),mix=inputs(np.concatenate([v[0] for v in mix]),np.concatenate([v[1] for v in mix]),L)); Zv,_,Xv=frames4(f,snr,TAGS['val'],range(VAL)); row=dict(family=name(f),snr=snr); out=np.zeros((300,2,2),'u2'); M=[]
for h in (48,96):
    c=[]
    for d in data:
        tr.H=h; U,V,_,_=tr.train_ndfe(*data[d],[TAGS['init'],snr,FAM.index(f),h,0]); m=dict(L=L,U=np.ascontiguousarray(U,float),V=np.ascontiguousarray(V,float))
        c+=[(errs([ndfe(z,m,s) for z in Zv],Xv),s,d,m) for s in GRID]
    e,s,d,m=min(c,key=lambda o:o[0]); M.append((m,s)); row|={f'val_{h}':e/(N*VAL),f'step_{h}':s,f'choice_{h}':d}
for b in range(300):
    g=np.random.default_rng([TAGS['test'],FAM.index(f),snr,b]); x,s=draw_bits(g); c,w,c2,w2=channel(g,f),draw_noise(g,snr),channel(g,f),draw_noise(g,snr); z=align(transmit(s,c,w))
    for j,(m,st) in enumerate(M): d=ndfe(z,m,st); e=ndfe(align(transmit(d,c2,w2)),m,st); out[b,:,j]=bit_errors(d,x),bit_errors(e,x)
np.savez_compressed(R4/'counts'/f'wide_{name(f)}_{snr}.npz',errors=out,units=[48,96],bits=N); row['test_48'],row['test_96']=(out[:,1].mean(0)/N).tolist(); row['seconds']=round(time.time()-t0,1); json.dump(row,open(R4/'results'/f'wide_{name(f)}_{snr}.json','w'),default=float); print(row,flush=True)
