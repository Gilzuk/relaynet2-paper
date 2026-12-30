"""Link analysis and compact outcome tables for the separate network experiments."""
from generate import profiles
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.stats import beta

out=Path('results')
out.mkdir(exist_ok=True)
cols=['x'+str(i) for i in range(11)]+['metric1','noise_db','residual_db','it1']
def load(k,c,s):
    a=pd.read_csv(f'pairs/{s}_{k}_{c}.csv.gz')
    assert len(a)==(8000 if s=='dev' else 20000)
    assert (a.pass1==(a.itj==0)).all()
    for j in ['1','j','2']:
        assert (a['good'+j]<=a['pass'+j]).all()
    return a
def prices(k,a):
    # mJ. The processor proxies are drawn from the original stopping study.
    rc=k=='rc'
    def decode(t):
        return ((70307+t*554794+2324*(t>4)) if rc else (141458.33+274247*(t==3)))/3e7
    c=.319+(.33561 if rc else .22213)+(426819.8 if rc else 13891.7)/3e7
    return (c+decode(a.it1.values),c+2000/3e7+decode(a.it2.values),
            (6378560 if rc else 1043000)/3e7+decode(a.itj.values))
def train(k,dev):
    d=dev.loc[~dev.pass1]
    _,rep,cost=prices(k,d)
    # Separate predictions permit varying feedback power and retry availability.
    dest=[d.goodj.to_numpy(float),rep*d.goodj.values,cost]
    funcs={}
    for family in ('linear','tree'):
        def new():
            if family=='linear':return make_pipeline(StandardScaler(),Ridge(alpha=1))
            return HistGradientBoostingRegressor(max_iter=60,max_leaf_nodes=12,
                min_samples_leaf=60,learning_rate=.10,early_stopping=False,random_state=7)
        funcs[family]=[new().fit(d[cols],y) for y in dest]
    return funcs
def scores(models,a):
    return {family:tuple(m.predict(a[cols]) for m in ms) for family,ms in models.items()}
def select(a,pr,q=1,feedback=.1,penalty=0,scale=1,family='tree'):
    chance,cash,cost=pr[family]
    return (~a.pass1.values)&(q*(cash+(feedback+penalty)*np.clip(chance,0,1))>scale*cost)
def replay(k,c,a,pr,name,q,f,lam,scale):
    first,rep,cost=prices(k,a)
    valid=a.pass1.values
    fail=~valid
    fire=select(a,pr,q,f,lam,scale,'linear' if name=='linear' else 'tree')
    h=40000/3e7 if name!='linear' else 35000/3e7
    if name in ('base','all'): fire=fail&(name=='all');h=0.
    ack=fire&a.passj.values
    good=fire&a.goodj.values
    R0=fail.astype(float)*q
    R=(fail&~ack).astype(float)*q
    assert (R<=R0).all() and not (ack&valid).any()
    D0=a.good1.values+R0*a.good2.values
    D=(a.good1.values|good)+R*a.good2.values
    A0=valid+R0*a.pass2.values
    A=(valid|ack)+R*a.pass2.values
    B=first+f+R0*(rep+f)
    E=first+f+R*(rep+f)+fire*cost*scale+fail*h
    assert np.allclose(B-E,q*ack*(rep+f)-fire*cost*scale-fail*h)
    assert np.all(D>=D0-(ack&~good).astype(int))
    # Device transmits one application response per acknowledged command (1 mJ assumed).
    # Denominator counts only responses to correctly decoded commands.
    J0=(B+A0).mean()/D0.mean()
    J=(E+A).mean()/D.mean()
    z=(E+A-J*D)/D.mean()-(B+A0-J0*D0)/D0.mean()
    m=int((ack&~good).sum())
    return dict(code=k,profile=c,policy=name,q=q,feedback=f,lambda_mJ=lam,scale=scale,n=len(a),
        attempts_pct=100*fire.mean(),base_retries=100*R0.mean(),retries=100*R.mean(),
        avoided_per100=100*(R0-R).mean(),correct_avoided_per100=100*q*good.mean(),
        base_delivery=100*D0.mean(),delivery=100*D.mean(),base_mJ=J0,policy_mJ=J,
        net_uJ=1000*(B-E).mean(),saving_pct=100*(1-J/J0),
        delta_mJ=J-J0,half95=1.96*z.std(ddof=1)/np.sqrt(len(z)),false_rescue=m,
        false_upper_pct=100*beta.ppf(.95,m+1,len(a)-m),tx_feedback_mJ=f*(1+R.mean()),
        tx_reply_mJ=A.mean(),lost_per100=100*np.maximum(D0-D,0).mean())
def main():
    rows=[]
    for k in ['rc','nb']:
        trainset=pd.concat([load(k,c,'dev').iloc[:6000] for c in profiles],ignore_index=True)
        model=train(k,trainset)
        for split in ['dev','test']:
            for c in profiles:
                a=load(k,c,split); pr=scores(model,a)
                # 3 bits per outcome: ACK on first, true first success, true combined success.
                masks=[]
                for name,fire in [('base',np.zeros(len(a),bool)),('tree',select(a,pr)),
                                  ('air',select(a,pr,penalty=.5)),('all',~a.pass1.values)]:
                    ack=a.pass1.values|(fire&a.passj.values)
                    correct=a.good1.values|(fire&a.goodj.values)
                    masks.append(ack.astype('u1')+2*correct+4*a.good2.values)
                np.asarray(masks,dtype='u1').tofile(out/f'{split}_{k}_{c}.bin')
                if split!='test':continue
                for q,f,s in [(1,.1,1),(.5,.1,1),(1,.02,1),(1,1,1),(1,.1,2),(1,.1,.5)]:
                    for name in ['base','linear','tree','air','all']:
                        rows.append(replay(k,c,a,pr,name,q,f,.5 if name=='air' else 0,s))
    df=pd.DataFrame(rows)
    df.to_csv(out/'device.csv',index=False,float_format='%.10g')
    print(df.query("feedback==0.1 and q==1 and scale==1")[['code','profile','policy','avoided_per100','delivery','saving_pct','net_uJ','false_rescue']].round(3).to_string(index=False))
if __name__=='__main__':main()
