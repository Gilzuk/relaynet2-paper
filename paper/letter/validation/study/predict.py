"""Frozen nominal-price library. Run python3 predict.py before python3 confirm_eval.py."""
from analysis import *
GRID=np.array([.075,.15,.20,.35,.75,1,1.5,3,7.5])
ARMS=('early','masked','informed')
def bank(w,k,split,ch):
    d,s,f=pack(w,k,split,[ch])
    h=np.load(f'out/price_{w}_{k}.npz')
    gp=h['grid'];tp=h['thresholds'][:,3]
    assert X[3]==1
    q=np.load(f'control/recal_{w}_{k}.npz')
    mdl=dict(np.load(f'control/mask_{w}_{k}.npz'))
    m=mod[w].scores(mdl,d)
    for i in ([2] if w=='rc' else [1,3]):np.testing.assert_array_equal(m[i],s[i])
    u=d|{i:np.zeros_like(d[i]) for i in (['bad'] if w=='rc' else ['fd0','fd'])}
    for a,b in zip(mod[w].scores(mdl,u),m):np.testing.assert_array_equal(a,b)
    r=matrix(w,(d,s,f),0,gp)
    F=ev(w,r,-1,[[0]*4])
    v=[]
    for r0,i,t in [(r,0,tp[0]),(matrix(w,(d,m,f),1,q['maskgrid']),1,q['masked']),(matrix(w,(d,s,f),1,gp),1,tp[1])]:
        z=ev(w,r0,i,t)
        assert np.all(z[:,:,0]<=F[:,:,0])
        v.append(np.concatenate([z,F]))
    return np.stack(v)
def candidates(arr,target):
    # All extreme points under a single equality for correct delivery.
    p=arr[:,0];pts=[];weights=[]
    for j in np.flatnonzero(abs(p-target)<1.e-11):
        a=np.zeros(len(arr));a[j]=1;weights.append(a)
    for j in np.flatnonzero(p<target-1.e-11):
        for k in np.flatnonzero(p>target+1.e-11):
            a=np.zeros(len(arr));a[k]=(target-p[j])/(p[k]-p[j]);a[j]=1-a[k];weights.append(a)
    assert weights
    w=np.stack(weights);u=w@arr
    np.testing.assert_allclose(u[:,0],target,atol=1.e-10)
    return np.stack([u[:,1]+u[:,3],u[:,2]],1),w
def totals(lines,x):return lines[:,0]+x*lines[:,1]
def curved(arr,target,xs):
    lines,_=candidates(arr,target)
    ans=np.array([min(totals(lines,x)) for x in xs])
    for j,x in enumerate(xs):
        a=interp(arr,x,target)
        if np.isfinite(a[0]):np.testing.assert_allclose(ans[j],a[1]+a[2]*x+a[3],rtol=1.e-8)
    return ans
def locks(w):
    # Per-channel selection benchmark. Deployment audit uses pooled calibration.
    v=np.stack([np.mean([bank(w,k,'cal',ch).mean(2) for k in range(3)],0) for ch in TRAIN[w]])
    forecast=[];L=[];weights=[]
    for ch,z in zip(TRAIN[w],v):
        target=z[0,-1,0]-loss[w]
        forecast.append(np.stack([curved(t,target,GRID) for t in z]))
        L.append([candidates(t,target)[0] for t in z])
    costs=np.mean(forecast,0)
    pool=v.mean(0);tgt=pool[0,-1,0]-loss[w]
    for i,u in enumerate(pool):
        lines,mix=candidates(u,tgt)
        choice=np.argmin(totals(lines,1.))
        weights.append(mix[choice])
    np.savetxt(f'confirm/fixed_{w}.csv',weights,delimiter=',',fmt='%.17g')
    legacy=pd.read_csv('out/cal_forecast.csv').query('receiver==@w').iloc[0]
    table=pd.DataFrame(dict(receiver=w,x=GRID,early=costs[0],masked=costs[1],informed=costs[2],
                    choose_inside=(costs[0]>costs[2]).astype(int),fixed=int(w=='nb'),
                    legacy=(legacy.A+GRID*legacy.D>0).astype(int)))
    # Locate all sign changes exactly by partitioning at line intersections.
    knots={min(GRID),max(GRID)}
    for z in L:
        for i in [0,2]:
            lines=z[i];f,d=lines.T
            a,b=np.triu_indices(len(lines),1);ok=abs(d[a]-d[b])>1.e-7;a,b=a[ok],b[ok]
            breaks=(f[a]-f[b])/(d[b]-d[a])
            knots.update(breaks[(breaks>min(GRID)) & (breaks<max(GRID))].tolist())
    def diff(x):return np.mean([min(totals(z[0],x))-min(totals(z[2],x)) for z in L])
    k=np.array(sorted(knots));y=np.array([diff(x) for x in k])
    roots=[a-ya*(b-a)/(yb-ya) for a,b,ya,yb in zip(k,k[1:],y,y[1:]) if ya*yb<0]+list(k[abs(y)<1e-8])
    print(w,'calibration roots on grid span',roots,'fixed weights',[(np.flatnonzero(z),z[z>0]) for z in weights])
    print(table.to_string(index=False))
    return table
if __name__=='__main__':
    pd.concat([locks(w) for w in ['rc','nb']]).to_csv('confirm/predictions.csv',index=False)

