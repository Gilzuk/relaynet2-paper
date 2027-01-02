"""Paired validation. No fit or threshold search. Run after predict.py and fresh.py."""
from predict import *
from fresh import profiles
import sys
from pathlib import Path
BOOT=1999
NAMES=['delay_cost','readout_benefit','net_benefit']
def effects(cost):
    a,b,c=np.moveaxis(cost,-1,0)
    return 100*np.stack([b-a,b-c,a-c],-1)/a[...,None]
def at_target(u,loss):
    # Simultaneous solution at exactly Full-loss. u dimensions are draw,arm,operating point,(success,cost).
    gap=u[...,0]-u[:,0,-1,0,None,None]+loss
    v=u[...,1]
    result=np.min(np.where(abs(gap)<1.e-10,v,np.inf),axis=-1)
    for i in range(gap.shape[-1]-1):
        a,b=gap[:,:,i,None],gap[:,:,i+1:]
        ok=((a>1.e-10)&(b< -1.e-10)) | ((b>1.e-10)&(a< -1.e-10))
        t=a/np.where(ok,a-b,1)
        cost=v[:,:,i,None]+t*(v[:,:,i+1:]-v[:,:,i,None])
        result=np.minimum(result,np.min(np.where(ok,cost,np.inf),-1))
    assert np.isfinite(result).all()
    return result
def paired(raw,w,j,R):
    n=raw.shape[-2]
    gen=np.random.default_rng(625080+j+100*(w=='rc'))
    weights=np.random.default_rng(87451).multinomial(3,[1/3]*3,R)/3
    # Flatten the same per-packet outcomes across all arms and seeds to pair each bootstrap replicate.
    a=raw[...,:2].copy()
    a[...,1]=raw[...,1:].sum(-1)
    z=np.ascontiguousarray(a.transpose(3,0,1,2,4).reshape(n,-1))
    result=[at_target(a.mean((0,3))[None],loss[w])]
    for k in range(0,R,100):
        p=weights[k:k+100];m=len(p)
        q=gen.multinomial(n,np.full(n,1/n),m)/n
        x=(q@z).reshape(m,3,3,-1,2)
        r=np.einsum('ij,ijklm->iklm',p,x)
        result.append(at_target(r,loss[w]))
    return np.concatenate(result)
def assess(w,ch,j,split,R):
    raw=np.stack([bank(w,k,split,ch) for k in range(3)])
    z=raw.mean((0,3))
    assert np.max(abs(raw[:,:, -1,:,:]-raw[0,0,-1,:,:]))<1.e-7
    full=z[0,-1,0];tgt=full-loss[w]
    curves=np.stack([curved(u,tgt,GRID) for u in z])
    costs=paired(raw,w,j,R)
    np.testing.assert_allclose(costs[0],curves[:,5],rtol=1.e-9)
    mix=np.loadtxt('confirm/fixed_'+w+'.csv',delimiter=',')
    audit=np.einsum('ij,ijk->ik',mix,z)
    frozen=[]
    for arm,a in zip(ARMS,audit):
        frozen.append([w,ch,arm,full,a[0],100*(full-a[0]),100*loss[w],full-a[0]<=loss[w]+1e-10,a[1:].sum(),z[0,-1,1:].sum()])
    d=np.load(f'data/{w}_{split}_{ch}.npz')
    n=len(d['o'])
    if split=='fresh':assert n==(6000 if j<4 else 4000)
    f=crc.views(w,d['o'])[2].any(1)
    detail=[w,ch,n,int(f.sum()),d['hit'].mean() if 'hit' in d else float('nan'),full,tgt,*costs[0],*effects(costs[0])]
    return detail,curves,effects(costs),frozen
def evaluate(split,R,folder):
    pred=pd.read_csv('confirm/predictions.csv')
    details=[];fixed=[];grid=[];summary=[];reps={}
    for w in ['rc','nb']:
        rules=pred.query('receiver==@w').reset_index(drop=True)
        agg=[]
        for j,ch in enumerate(profiles[w][:4 if split=='sync' else 5]):
            row,curves,fx,frozen=assess(w,ch,j,split,R)
            print(w,ch,np.round(fx[0],3),flush=True)
            fixed+=frozen;details.append(row)
            if j<4:agg.append(fx)
            for k,x in enumerate(GRID):
                a,b,c=curves[:,k];best=min(a,c)
                ans=[w,ch,('original' if j<4 else 'stress'),x,a,b,c,int(a>c),100*(a-c)/a]
                for col in ['choose_inside','fixed','legacy']:
                    inside=int(rules.loc[k,col])
                    ans.extend([inside,int(inside==int(a>c)),100*((c if inside else a)/best-1)])
                grid.append(ans)
        a=np.mean(agg,0)
        reps[w]=a
        for l,name in enumerate(NAMES):
            ci=np.percentile(a[1:,l],[2.5,97.5,1.25,98.75])
            summary.append([w,name,a[0,l],*ci])
        if split=='sync':
            ref=pd.read_csv('control/summary.csv').query("receiver==@w and split=='sync'")
            np.testing.assert_allclose(a[0],[ref.query('metric==@t').estimate.iloc[0] for t in NAMES],rtol=1.e-8)
    def table(name,rows,cols):
        df=pd.DataFrame(rows,columns=cols.split())
        df.to_csv(f'{folder}/{name}.csv',index=False)
        return df
    np.savez_compressed(folder+'/replicates.npz',**reps)
    table('channels',details,'receiver channel n any_false_crc identity_hit full target early masked informed delay_cost readout_benefit net_benefit')
    fix=table('fixed_audit',fixed,'receiver channel arm full delivery loss_pp budget_pp meets cycles full_cycles')
    print(fix.groupby(['receiver','arm']).agg({'meets':'sum','loss_pp':'mean'}))
    print(table('summary',summary,'receiver metric estimate low95 high95 low97p5 high97p5').round(4).to_string(index=False))
    g=table('sweep',grid,'receiver channel group x early masked informed best_inside net_benefit rule_inside rule_hit rule_excess fixed_inside fixed_hit fixed_excess legacy_inside legacy_hit legacy_excess')
    metrics=[]
    for group,df in g[g.x!=1].groupby('group'):
        for method in ['rule','fixed','legacy']:
            metrics.append([group,method,len(df),df[method+'_hit'].sum(),df[method+'_excess'].mean(),df[method+'_excess'].max()])
    print(table('transfer',metrics,'group method cases hits mean_excess max_excess').round(4).to_string(index=False))
if __name__=='__main__':
    check='--check' in sys.argv
    if check:Path('confirm/check').mkdir(exist_ok=True)
    evaluate('sync' if check else 'fresh',49 if check else BOOT,'confirm/check' if check else 'confirm')

