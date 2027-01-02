"""Post-hoc control. Refit only the two checkpoint heads using the same inputs minus decoder diagnostics.
The 16 units, input shape, training subset, optimizer schedule and quantization match the original.
"""
from score import *
from analysis import interp,loss
import pandas as pd
def mask(d,w):
    fields=['bad'] if w=='rc' else ['fd0','fd']
    return d | {k:np.zeros_like(d[k]) for k in fields}
def fit_mask(job):
    w,seed=job;file=f'control/mask_{w}_{seed}.npz'
    if Path(file).exists():return file
    a,b,false=crc.views(w,inputs_split(w,'fit',TRAIN[w]))
    d=data(w,b);m=mask(d,w)
    mdl=dict(np.load(f'out/{w}_{seed}.npz'))
    X=inputs(w,m);Y=targets(w,m)
    if w=='nb':
        op=m['closed']==0;ok=m['ok']
        Y[4]=(op[:,0],ok[op[:,0],0]);Y[5]=(op[:,1:],ok[:,1:][op[:,1:]])
    dims=mod[w].NI
    for i,base in ([(1,0),(4,3)] if w=='rc' else [(4,0),(5,2)]):
        ni=dims[i];u,y=Y[i];x=X[i][u].reshape(-1,X[i].shape[-1])[:,:ni].astype(np.float32)
        assert np.all(x[:,dims[base]:]==0)
        np.testing.assert_array_equal(x[:,:dims[base]],X[base][u].reshape(-1,X[base].shape[-1])[:,:dims[base]].astype(np.float32))
        mu=x.mean(0);sd=x.std(0)+1e-6
        model=selector.fit(x,y,16,seed,10000)
        l1,l2=[v for v in model.net if hasattr(v,'weight')]
        weight=l1.weight.detach().numpy()/sd
        bias=l1.bias.detach().numpy()-weight@mu
        q=np.clip(np.round(weight*65536),-32767,32767)
        q[:,dims[base]:]=0
        mdl['W1'][i]=0
        mdl['W1'][i,:,:ni]=q
        mdl['B1'][i]=np.round(bias*65536+((weight*65536)[:,:ni]-q)@mu)
        mdl['W2'][i]=np.clip(np.round(l2.weight.detach().numpy()[0]*4096),-32767,32767)
        mdl['B2'][i]=np.round(l2.bias.item()*4096*4096)
    for v,l in zip(mod[w].scores(mdl,d),mod[w].scores(mdl,m)):np.testing.assert_array_equal(v,l)
    np.savez(file,**mdl)
    return file
if __name__=='__main__':
    Path('control').mkdir(exist_ok=True)
    with mp.get_context('fork').Pool(3) as pool:
        for p in pool.imap_unordered(fit_mask,[(w,i) for i in range(3) for w in ['nb','rc']]): print(p,flush=True)

