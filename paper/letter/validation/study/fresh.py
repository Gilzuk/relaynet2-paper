import generate as g
from generate import *
from pathlib import Path
import json
profiles={'rc':['TDL-A30','TDL-C300','TDL-B100','robot1','Bdouble'],'nb':['EPA','ETU','EVA','robot1','EVAdouble']}
def create(t):
    w,ch,seed,part=t
    f=Path(f'confirm/{w}_{ch}_{part}.npz')
    if f.exists():return
    s,snr,sir=make[w](ch,250,seed,**SYNC)
    a,b,q,hit=believed(w,ch,s,seed,snr,sir)
    v=go(w,s,g.libs[w],a,b)
    with f.with_suffix('.tmp').open('wb') as fp:
        np.savez_compressed(fp,o=v,hit=hit,seed=seed)
    f.with_suffix('.tmp').replace(f)
if __name__=='__main__':
    imp.rc.TDL['Bdouble']=dict(imp.rc.TDL['TDL-B100'],delays=np.array(imp.rc.TDL['TDL-B100']['delays'])*2)
    d,p=imp.link.PDP['EVA'];imp.link.PDP['EVAdouble']=(np.array(d)*2,p)
    g.libs={w:crc.lib(w) for w in profiles}
    imp.mix=toeplitz
    groups={(w,ch):[(w,ch,1837000000+100000*i+5000*j+part,part) for part in range(24 if j<4 else 16)] for i,w in enumerate(profiles) for j,ch in enumerate(profiles[w])}
    tasks=[a[k] for k in range(24) for a in groups.values() if k<len(a)]
    assert len(set(t[2] for t in tasks))==224
    t0=time.time()
    with mp.get_context('fork').Pool(int(os.getenv('JOBS',7))) as pool:
        for i,_ in enumerate(pool.imap_unordered(create,tasks)):
            if (i+1)%4==0:print((i+1)*250,'packets',round(time.time()-t0,1),flush=True)
    for (w,ch),job in groups.items():
        z=[dict(np.load(f'confirm/{w}_{ch}_{k}.npz')) for _,_,_,k in job]
        assert [int(r['seed']) for r in z]==[t[2] for t in job]
        np.savez_compressed(f'data/{w}_fresh_{ch}.npz',o=np.concatenate([r['o'] for r in z]),hit=np.concatenate([r['hit'] for r in z]),seeds=[t[2] for t in job])

