from score import *
import pandas as pd
B=499
loss=dict(rc=.0015,nb=.0038)
def interp(arr,x,tgt):
    # rows [correct,fixed,decode,gate]. Interpolate the lower boundary.
    y=arr[:,1]+arr[:,2]*x+arr[:,3];p=arr[:,0]
    h=[]
    for j in np.lexsort((y,p)):
        if h and p[j]==p[h[-1]]:continue
        while len(h)>1:
            i,k=h[-2:]
            if (p[k]-p[i])*(y[j]-y[i])>(p[j]-p[i])*(y[k]-y[i]):break
            h.pop()
        h.append(j)
    h=h[int(np.argmin(y[h])):]
    if p[h[0]]>tgt+1e-10 or p[h[-1]]<tgt-1e-10:return np.full(4,np.nan)
    for n,j in enumerate(h):
        if p[j]>=tgt-1e-10:
            if n==0:return arr[j]
            i=h[n-1];a=(tgt-p[i])/(p[j]-p[i])
            ans=arr[i]*(1-a)+arr[j]*a
            assert abs(ans[0]-tgt)<1.e-7
            return ans
    raise RuntimeError()
def get_curves(w,split,ch,seed):
    b=pack(w,seed,split,[ch]);z=np.load(f'out/price_{w}_{seed}.npz');grid=z['grid'];ts=z['thresholds']
    test=matrix(w,b,0,grid)
    f=ev(w,test,-1,[[0]*4])[0]
    assert np.array_equal(f[:,0],out(w,b[0],b[1],[LO]*len(b[1]),0,16)[0]&~b[2])
    yield f,b[2].sum()
    for m in range(2):
        r=matrix(w,b,m,grid)
        for i,x in enumerate(X):
            t=ts[m,i]
            u=ev(w,r,m,t)
            assert np.all(u[:,:,0]<=f[:,0])
            yield np.concatenate([u,f[None]])
def channel(w,split,ch,ci=0):
    gens=[get_curves(w,split,ch,seed) for seed in range(3)]
    ft=[next(g) for g in gens];f=ft[0][0];n=len(f)
    assert all(np.array_equal(f,h[0]) for h in ft)
    count=ci+1
    rw=np.random.default_rng(9521+sum(map(ord,w+split+ch)))
    sw=np.random.default_rng(4741)
    weights=np.vstack([np.full(n,1/n),rw.multinomial(n,np.full(n,1/n),ci)/n])
    seedweights=np.vstack([[1/3]*3,sw.multinomial(3,[1/3]*3,ci)/3])
    target=(weights@f[:,0])-loss[w]
    stats={};samples={};aux=[]
    for m in range(2):
        for i,x in enumerate(X):
            raw=np.stack([next(g) for g in gens])
            pts=raw.mean(2)
            # paired draws across all actions, cost ratios and both placements
            z=raw.transpose(2,0,1,3).reshape(n,-1)
            mean=(weights@z).reshape(count,3,-1,4)
            mean=np.einsum('ij,ijkm->ikm',seedweights,mean)
            np.testing.assert_allclose(mean[0],pts.mean(0),atol=.00001)
            stats[m,i]=np.stack([interp(a,x,t) for a,t in zip(mean,target)])
            for delta in [0.5,1,2]:
                for k,ar in enumerate([*pts,pts.mean(0)]):
                    v=interp(ar,x,f[:,0].mean()-loss[w]*delta)
                    aux.append([w,split,ch,x,m,delta,k if k<3 else -1,*v])
    records=[]
    for i,x in enumerate(X):
        a,b=[stats[m,i] for m in range(2)]
        def summarize(y):return y[:,1]+y[:,2]*x+y[:,3]
        c,d=map(summarize,(a,b))
        diff=100*(1-d/c)
        samples[x]=diff
        lo,hi=np.nanpercentile(diff[1:],[2.5,97.5]) if ci else (np.nan,np.nan)
        records.append([w,split,ch,n,ft[0][1],x,f[:,0].mean(),target[0],c[0],d[0],diff[0],lo,hi,np.isfinite(diff[1:]).sum(),*a[0,1:],*b[0,1:]])
    return records,samples,aux
def run(split,ci):
    records=[];aux=[];summary=[]
    for w in ('rc','nb'):
        allch=[]
        for ch in (TRAIN[w] if split=='cal' else chans[w]):
            rows,samples,other=channel(w,split,ch,ci)
            records+=rows;aux+=other;allch.append(samples)
            print(split,w,ch,' '.join('%.2f'%row[10] for row in rows),flush=True)
        for x in X:
            a=np.array([v[x] for v in allch])
            mean=a.mean(0)
            lo,hi=np.nanpercentile(mean[1:],[2.5,97.5]) if ci else (np.nan,np.nan)
            summary.append([w,split,x,mean[0],lo,hi,int(np.isfinite(mean[1:]).sum()),a[:,0].min(),a[:,0].max()])
    def save(name,vals,cols):
        df=pd.DataFrame(vals,columns=cols.split());df.to_csv('out/'+name+'_'+split+'.csv',index=False)
        return df
    save('channels',records,'receiver split channel n false_crc x full target before inside saving lo hi valid fix_before decode_before gate_before fix_inside decode_inside gate_inside')
    save('sensitivity',aux,'receiver split channel x mode loss_ratio seed correct fixed decode gate')
    print(save('summary',summary,'receiver split x saving lo hi valid worst best').round(3).to_string(index=False),flush=True)
if __name__=='__main__':
    for s in (sys.argv[1:] or ['cal','test','sync']):run(s,0 if s=='cal' else B)

