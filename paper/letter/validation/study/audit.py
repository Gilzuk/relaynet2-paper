from generate import *
from score import *
from pathlib import Path
import numpy as np
torch.set_num_threads(1)
orig=imp.mix
for w in ('rc','nb'):
    f=crc.lib(w)
    for ch in chans[w]:
        seed=1830017899; n=60; obs=[]
        for fn in (orig,toeplitz):
            imp.mix=fn
            s,_,_=make[w](ch,n,seed,**SYNC)
            obs.append(go(w,s,f,s['tau']+.05,s['nu']+5))
        print(w,ch,'different entries',np.sum(obs[0]!=obs[1]),'/',obs[0].size,flush=True)
        a,b=[crc.views(w,arr)[0] for arr in obs]
        assert np.array_equal(data(w,a)['ok'],data(w,b)['ok'])
imp.mix=orig
print("Receiver success flags match across the two integrators")

