from isolate import *
from analysis import B
names=['early','deferred','masked','informed']
def setup(w,k):
    mdl=dict(np.load(f'control/mask_{w}_{k}.npz'))
    d,s,f=pack(w,k,'cal',TRAIN[w])
    m=mod[w].scores(mdl,d)
    pre=np.load(f'out/price_{w}_{k}.npz')
    gp=pre['grid'];tp=pre['thresholds'][:,3];prices=pre['prices']
    assert X[3]==1
    gs=np.stack([np.quantile(v,Q).astype('i8') for v in m])
    replays=[matrix(w,(d,s,f),0,gp), matrix(w,(d,m,f),1,gs)]
    tt=np.empty((2,len(prices),4),dtype='i')
    for i,r in enumerate(replays):
        C.tune(r.ctypes.data,len(r),w=='rc',1,1.,prices.ctypes.data,len(prices),len(Q),tt[i].ctypes.data)
    np.savez(f'control/recal_{w}_{k}.npz',delayed=tt[0],masked=tt[1],maskgrid=gs)
    return mdl,gp,gs,[tp[0],tt[0],tt[1],tp[1]]
def replay(w,k,split,ch,settings):
    d,s,f=pack(w,k,split,[ch])
    mdl,gp,gs,th=settings
    m=mod[w].scores(mdl,d)
    for i in ([2] if w=='rc' else [1,3]):
        np.testing.assert_array_equal(m[i],s[i])
    for i,j in zip(m,mod[w].scores(mdl,mask(d,w))): np.testing.assert_array_equal(i,j)
    a=matrix(w,(d,s,f),0,gp); b=matrix(w,(d,m,f),1,gs);c=matrix(w,(d,s,f),1,gp)
    F=ev(w,a,-1,[[0]*4])
    vals=[]
    for idx,row in enumerate([a,a,b,c]):
        tmp=ev(w,row,int(idx!=0),th[idx])
        assert (tmp[:,:,0]<=F[:,:,0]).all()
        vals.append(np.concatenate([tmp,F]))
    return np.stack(vals)
def run(w):
    setups=[setup(w,k) for k in range(3)]
    for split in ['test','sync']:
        archive=pd.read_csv(f'out/channels_{split}.csv')
        saved=[]
        for ch in chans[w]:
            z=np.stack([replay(w,k,split,ch,setups[k]) for k in range(3)])
            n=z.shape[-2]
            # Reuse the paired resamples from the original sweep.
            rw=np.random.default_rng(9521+sum(map(ord,w+split+ch)))
            sw=np.random.default_rng(4741)
            weights=np.vstack([np.full(n,1/n),rw.multinomial(n,np.full(n,1/n),B)/n])
            seedweights=np.vstack([[1/3]*3,sw.multinomial(3,[1/3]*3,B)/3])
            # Only the total at nominal cost is needed.
            z[:,:,:,:,1]=z[:,:,:,:,1:].sum(-1)
            z=z[:,:,:,:,:2]
            raw=weights@z.transpose(3,0,1,2,4).reshape(n,-1)
            means=np.einsum('bk,bkamp->bamp',seedweights,raw.reshape(B+1,3,4,-1,2))
            means=np.pad(means,((0,0),(0,0),(0,0),(0,2)))
            costs=np.array([[interp(v,1.,p[0,-1,0]-loss[w])[1] for v in p] for p in means])
            assert np.isfinite(costs).all()
            base=archive.query('receiver==@w and channel==@ch and x==1').iloc[0]
            np.testing.assert_allclose(costs[0,[0,3]],[base.before,base.inside],rtol=1.e-8)
            early,deferred,masked,inf=costs.T
            effects=np.array([100*(masked-early)/early,100*(masked-inf)/early,100*(early-inf)/early,100*(deferred-inf)/early,100*(masked-inf)/masked]).T
            np.testing.assert_allclose(effects[:,1]-effects[:,0],effects[:,2],atol=1.e-8)
            saved.append(effects)
            rawrows.append([w,split,ch,n,*costs[0],*effects[0]])
        mean=np.mean(saved,axis=0)
        for col,name in enumerate(metrics):
            lo,hi=np.percentile(mean[1:,col],[2.5,97.5])
            rows.append([w,split,name,mean[0,col],lo,hi])
            print(w,split,name,np.round([mean[0,col],lo,hi],3),flush=True)
        reference=pd.read_csv(f'out/summary_{split}.csv').query('receiver==@w and x==1').iloc[0]
        np.testing.assert_allclose([mean[0,2],*np.percentile(mean[1:,2],[2.5,97.5])],[reference.saving,reference.lo,reference.hi],atol=1.e-7)
if __name__=='__main__':
    rows=[];rawrows=[]
    metrics=['delay_cost','readout_benefit','net_benefit','reuse_check','vs_masked']
    for w in ['rc','nb']:run(w)
    pd.DataFrame(rows,columns=['receiver','split','metric','estimate','lower','upper']).to_csv('control/summary.csv',index=False)
    pd.DataFrame(rawrows,columns=['receiver','split','channel','n',*names,*metrics]).to_csv('control/channels.csv',index=False)

