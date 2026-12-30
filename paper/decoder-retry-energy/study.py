"""No cancellation, no false positive feedback on a skip. All costs in mJ."""
import numpy as np,pandas as pd,json
from pathlib import Path
from scipy.stats import beta
from policy import load,book,samples,infer
cases=('mixed','noise','interference','persistent','reliable')
kinds=('rc','nb')
modes=('first','last','both')
overhead={'pilot':1000,'log':3000,'linear':35000,'mlp':40000,'prior':1000}
N=20000
delta=.05/(2*5*13*3)
def data(kind,case,test):
    q=load(('test_' if test else ('new_' if case=='reliable' else ''))+kind,case)
    if test:
        assert len(q)==N and q.seed.min()>=20000000
    else:assert q.seed.max()<20000000
    a=book(q,kind)
    a['unit']=.319+a['rx']+.1+a['front']/3e7
    a['price']=a['unit']+2000/3e7
    a['D']=a['cost1']/3e7; a['K']=a['cost2']/3e7
    a['cr']=a['pass1']
    a['ok']=a['good1']|(~a['cr']&a['good2'])
    a['E0']=a['unit']+a['D']+(~a['cr'])*(a['price']+a['K'])
    a['M']=(67983+20*554794+2324 if kind=='rc' else 131545+9289.33+274247+624)/3e7
    assert max(a['D'].max(),a['K'].max())<=a['M']+1e-14
    x,y=samples(q)
    scores={'pilot':(x[:,0],y[:,0]),'log':(10*np.log10(np.expm1(x[:,1])),10*np.log10(np.expm1(y[:,1])))}
    for t in ('linear','mlp'):
        pars=json.loads(Path(f'models/{kind}_{t}.json').read_text())['weights']
        scores[t]=(infer(x,pars[0]),infer(y,pars[2]))
    scores['prior']=scores['pilot']
    return a,scores
def apply(a,p,t,u,v):
    f=(p[0]<=u)&(u!=-100)
    r=~a['cr']|f
    h=r&(p[1]<=v)&(v!=-100)
    extra=f&a['cr']
    lost=a['ok'] & ~( (~f&a['good1']) | (r&~h&a['good2']) )
    win=(~f&a['good1'])|(r&~h&a['good2'])
    cost=overhead[t]/3e7*(1.+r)
    gain=f*a['D']+(~a['cr']&h)*a['K']-(extra&~h)*a['K']
    b=gain-cost
    e=a['unit']+(~f)*a['D']+r*a['price']+(r&~h)*a['K']+cost
    assert np.allclose(a['E0']-e,b-a['price']*extra)
    assert np.all(extra.astype(int)==r.astype(int)-(~a['cr']).astype(int))
    assert np.all((~f&a['good1'])<=a['good1'])
    assert np.all((f&a['good1'])<=extra)
    return f,r,h,extra,lost,win,gain,cost,b,e
def grid(t):
    if t in ['pilot','log']:return np.r_[-100,np.arange(-14,3.01,.25)]
    return np.array([-100,0,.00001,.0001,.0005,.001,.002,.003,.005,.007,.01,.015,.02,.03,.04,.05,.06,.08,.10,.12,.14,.16,.18,.2,.25,.3,.4,.5,.6,.8,.9])
def search(a,s,t):
    # For every first threshold sort the terminal score once. Evaluate all final skips by cumulative sums.
    x,y=s[t];g=grid(t); n=len(x)
    order=np.argsort(y);idx=np.searchsorted(y[order],g,side='right');idx[0]=0
    prefix=lambda z:np.r_[0,np.cumsum(z[order])][idx]
    matrix=np.full((len(g),len(g)),np.inf)
    for i,u in enumerate(g):
        f=(x<=u)&(u!=-100)
        r=~a['cr']|f
        if (f&a['cr']).sum()>.005*n:continue
        ok1=~f&a['good1']
        recover=r&a['good2']
        lost=(a['ok']&~ok1&~recover).sum()+prefix(a['ok']&~ok1&recover)
        en=(a['unit']+(~f)*a['D']+r*(a['price']+a['K'])+(1.+r)*overhead[t]/3e7).mean()-prefix(r*a['K'])/n
        matrix[i]=np.where(lost<=.002*n,en,np.inf)
    return matrix
def fit():
    spec={}
    for k in kinds:
        dev=[data(k,case,False) for case in cases]
        spec[k]={'prior':[-3 if k=='rc' else -2,-100]}
        for t in ('pilot','log','linear','mlp'):
            m=np.mean([search(a,s,t) for a,s in dev],axis=0)
            for mode in modes:
                z={'both':m,'first':m[:,:1],'last':m[:1,:]}[mode]
                i,j=np.unravel_index(np.argmin(z),z.shape)
                u,v=map(float,grid(t)[[i,j]])
                assert np.isfinite(z[i,j])
                assert np.isclose(np.mean([apply(a,s[t],t,u,v)[-1].mean() for a,s in dev]),z[i,j])
                spec[k][t+'_'+mode]=[u,v]
        print(k,spec[k])
    Path('models/cuts.json').write_text(json.dumps(spec,indent=2))
def upper(x):
    s=x.sum()
    return 1 if s==len(x) else beta.ppf(1-delta,s+1,len(x)-s)
def assess():
    cuts=json.loads(Path('models/cuts.json').read_text())
    rows=[]; paired=[]
    for k in kinds:
        assert len(cuts[k])==13
        for case in cases:
            a,s=data(k,case,True); vals={}
            for name,(u,v) in cuts[k].items():
                t=name.split('_')[0]
                f,r,h,x,l,w,g,c,b,e=apply(a,s[t],t,u,v)
                vals[name]=(e,w)
                disabled=(u==-100)
                if disabled:assert not f.any()
                pu=0 if disabled else upper(x)
                lu=upper(l)
                # B is in [-M-2h,2M-h] with h=charge per copy.
                width=3*a['M']+overhead[t]/3e7
                R=np.log(2/delta)
                lower=b.mean()-np.sqrt(2*b.var(ddof=1)*R/N)-7*width*R/(3*(N-1))
                price=a['price']; benefit=a['E0']-e
                ref=a['E0'].mean()
                def saving(factor,mult):
                    denom=ref+(factor-1)*(a['D']+(~a['cr'])*a['K']).mean()
                    return 100*(factor*g.mean()-mult*c.mean()-price*x.mean())/denom
                assert np.isclose(saving(1,1),100*benefit.mean()/ref)
                assert np.all(l==(a['ok']&~w))
                ratio=e.mean()/ref
                rows.append(dict(receiver=k,profile=case,policy=name,n=N,first_cut=u,final_cut=v,base_delivery_pct=100*a['ok'].mean(),delivery_pct=100*w.mean(),lost=int(l.sum()),rescued=int((~a['ok']&w).sum()),extra=int(x.sum()),gross_pct=100*l.mean(),loss_pp=100*(a['ok'].mean()-w.mean()),delayed_pct=100*(f&a['good1']).mean(),defer_pct=100*f.mean(),skip_final_pct=100*h.mean(),extra_pct=100*x.mean(),base_mJ=ref,policy_mJ=e.mean(),repeat_mJ=price,decoder_saved_pct=100*g.mean()/(a['D']+(~a['cr'])*a['K']).mean(),B_mJ=b.mean(),saving_pct=saving(1,1),half95=196*(e-ratio*a['E0']).std(ddof=1)/np.sqrt(N)/ref,
                  gross_upper_pct=100*lu,extra_upper_pct=100*pu,B_lower_mJ=lower,saving_lower_mJ=lower-price*pu,certified=lu<=.005 and pu<=.01 and lower>price*pu,nominal_break_even_mJ=b.mean()/x.mean() if x.any() else np.nan,certified_ceiling_mJ=lower/pu if pu and lower>0 else np.nan,fast_decoder_pct=saving(.1,1),overhead_x5_pct=saving(1,5),crc_false1=int((a['cr']&~a['good1']).sum()),crc_false2=int((a['pass2']&~a['good2']).sum())))
            for name,(e,w) in vals.items():
                best,deliv=vals['mlp_both']
                ratio=best.mean()/e.mean()
                paired.append([k,case,name,100*(1-ratio),196*(best-ratio*e).std(ddof=1)/np.sqrt(N)/e.mean(),100*(w.mean()-deliv.mean())])
    df=pd.DataFrame(rows)
    assert len(df)==130
    df.to_csv('results/results.csv',index=False,float_format='%.10g')
    pd.DataFrame(paired,columns='receiver profile comparator neural_saving_pct half95 neural_loss_pp'.split()).to_csv('results/paired.csv',index=False,float_format='%.10g')
    print(df[df.policy=='mlp_both'].round(5).to_string(index=False))
if __name__=='__main__':
    import sys
    if sys.argv[1:] == ['fit']:fit()
    elif sys.argv[1:] == ['test']:assess()
    else:raise SystemExit('Use study.py fit or study.py test')
