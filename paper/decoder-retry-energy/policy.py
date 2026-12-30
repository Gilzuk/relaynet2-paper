"""Data-driven receiver policies and event accounting."""
import json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit
from itertools import product
def load(k,case):
    p=pd.read_csv(f'packets/{k}_{case}.csv.gz')
    assert not p.isna().any().any()
    return p
def samples(q):
    return [q.filter(regex='^'+prefix+'[0-9]+$').to_numpy() for prefix in ('x','y')]
def fit(q,model):
    from sklearn.neural_network import MLPClassifier
    from sklearn.linear_model import LogisticRegression
    xx,yy=samples(q)
    labels=[q.good1,q.good1|q.good2,q.good2]
    pars=[]
    for j,(x,label) in enumerate(zip([xx,xx,yy],labels)):
        mean=x.mean(0); scale=x.std(0); scale[scale<1e-7]=1
        z=(x-mean)/scale
        if model=='mlp':
            f=MLPClassifier(hidden_layer_sizes=(16,),activation='tanh',random_state=110+j,batch_size=256,
                early_stopping=True,validation_fraction=.15,max_iter=180,learning_rate_init=.004,n_iter_no_change=20)
            f.fit(z,label)
            w=f.coefs_;b=f.intercepts_
        else:
            f=LogisticRegression(C=2,max_iter=700).fit(z,label)
            w=[f.coef_.T];b=[f.intercept_]
        par=dict(mean=mean.tolist(),scale=scale.tolist(),W=[a.tolist() for a in w],b=[a.tolist() for a in b])
        assert np.allclose(infer(x,par),f.predict_proba(z)[:,1])
        pars.append(par)
    return pars
def infer(x,p):
    z=(x-np.array(p['mean']))/np.array(p['scale'])
    for j,(w,b) in enumerate(zip(p['W'],p['b'])):
        if j:z=np.tanh(z)
        z=z@np.array(w)+np.array(b)
    return expit(z[:,0])
def scores(q,kind,par):
    x,y=samples(q)
    if kind=='threshold':return x[:,0],x[:,0],y[:,0]
    return infer(x,par[0]),infer(x,par[1]),infer(y,par[2])
def actions(sc,cut,crc):
    current,recoverable,combined=sc
    drop=recoverable<cut[1]
    decode=(~drop)&(current>=cut[0])
    repeat=(~drop)&~(decode&crc)
    combine=repeat&(combined>=cut[2])
    return decode,repeat,combine,drop
def book(q,k):
    a={j:q[j].to_numpy() for j in ['good1','good2','pass1','pass2','it1','it2']}
    if k=='rc':
        v=pd.read_csv('input/parts_rc.csv').set_index('part').cycles
        a['front']=v['simple']+v['scaling']
        for i in (1,2):a[f'cost{i}']=v['decoder start']+v['decoder iteration']*a[f'it{i}']+2324
    else:
        v=pd.read_csv('input/parts_nb.csv').set_index('part').network
        a['front']=v['simple']
        for i in (1,2):a[f'cost{i}']=v['round 1']+v['peek']+v['rounds 2 and 3']*(a[f'it{i}']==3)+624
    a['rx']=pd.read_csv('input/energy.csv').query('receiver==@k').radio_uJ.mean()/1000.
    return a
# Conservative illustrative overhead for feature extraction and controller per observed block.
extra={'base':0,'threshold':1000,'linear':35000,'mlp':40000}
def account(a,act,model):
    d,r,c,drop=act
    first=d&a['good1']
    success=first|(c&a['good2'])
    rounds=d*a['it1']+c*a['it2']
    copies=1.+r
    cycles=d*a['cost1']+c*a['cost2']+copies*(a['front']+extra[model])+2000*r
    # One monitoring, radio and explicit feedback event per scheduled copy.
    energy=copies*(.319+a['rx']+.1)+cycles/3e7
    return success,first,rounds,copies,energy
def baseline(a):
    b=np.ones(len(a['it1']),bool)
    return (b,~a['pass1'],~a['pass1'],~b)
def grid(model):
    if model=='threshold':
        return ([-100]+list(np.arange(-12,3,.5)),[-100,-25,-20,-17,-15,-13,-11,-10,-9,-8,-7,-6],[-100]+list(np.arange(-12,3,.5)))
    return ([0,.0001,.0005,.001,.002,.005,.01,.02,.03,.05,.08,.12,.18,.25,.35,.5,.65,.8,.9],
            [0,.00001,.0001,.0005,.001,.002,.005,.01,.02,.03,.05,.08,.1,.15,.2],
            [0,.0001,.0005,.001,.002,.005,.01,.02,.03,.05,.08,.12,.18,.25,.35,.5,.65,.8,.9])
def optimize(q,k,model,params):
    # Sort final confidence once to evaluate all final-action thresholds by prefix sums.
    a=book(q,k); sc=scores(q,model,params)
    b=account(a,baseline(a),'base')
    n=len(q)
    ga,gb,gc=grid(model)
    order=np.argsort(sc[2]); idx=np.searchsorted(sc[2][order],gc)
    gc=np.array(gc)
    def removed(v):return np.r_[0,np.cumsum(v[order])][idx]/n
    rows=[]
    for i,j in product(ga,gb):
        d,r,c,drop=actions(sc,(i,j,gc[0]),a['pass1'])
        success,first,rounds,tx,energy=account(a,(d,r,c,drop),model)
        lost1=b[1].mean()-first.mean()
        txinc=tx.mean()-b[3].mean()
        lost=b[0].mean()-success.mean()+removed(c&a['good2'])
        cost=energy.mean()-removed(c*a['cost2'])/3e7
        valid=(lost<=.005000001)&(lost1<=.010000001)&(txinc<=.010000001)
        for ix in np.where(valid)[0]:
            rows.append([cost[ix],float(i),float(j),float(gc[ix]),lost[ix],lost1,txinc])
    def best(z):
        v=min(z)
        return dict(cut=v[1:4],validation_mJ=v[0],loss_pp=100*v[4],early_loss_pp=100*v[5],tx_per100=100*v[6])
    opt={'joint':best(rows)}
    if model=='mlp':
        opt['defer']=best(r for r in rows if r[2]==0 and r[3]==0)
        opt['keep_first']=best(r for r in rows if r[2]==0)
        opt['drop_only']=best(r for r in rows if r[1]==0)
        opt['cautious']=best(r for r in rows if r[4]<=.002000001 and r[5]<=.005000001 and r[6]<=.005000001)
    for result in opt.values():
        v=account(a,actions(sc,result['cut'],a['pass1']),model)
        assert np.isclose(v[-1].mean(),result['validation_mJ'])
        assert np.isclose((b[0].mean()-v[0].mean())*100,result['loss_pp'])
    return opt
if __name__=='__main__':
    Path('models').mkdir(exist_ok=True)
    for k in ('nb','rc'):
        tr=load(k,'train'); val=load(k,'validation')
        for model in ('threshold','linear','mlp'):
            p=fit(tr,model) if model!='threshold' else []
            opt=optimize(val,k,model,p)
            Path(f'models/{k}_{model}.json').write_text(json.dumps(dict(weights=p,policies=opt),indent=2))
            print(k,model,opt,flush=True)
