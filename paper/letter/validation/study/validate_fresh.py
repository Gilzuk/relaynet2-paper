"""Audit seeds, channel curves and aggregate results after evaluation."""
from pathlib import Path
import numpy as np,pandas as pd
from predict import *
from fresh import profiles
from confirm_eval import NAMES
D=Path('confirm')
df=pd.read_csv(D/'channels.csv')
summary=pd.read_csv(D/'summary.csv')
g=pd.read_csv(D/'sweep.csv')
r=np.load(D/'replicates.npz')
assert len(df)==10 and df.n.sum()==56000 and len(g)==90
assert len(pd.read_csv(D/'fixed_audit.csv'))==len(pd.read_csv(D/'conservative_audit.csv'))==30
seeds=set();rawrows=[]
for i,w in enumerate(profiles):
    for j,ch in enumerate(profiles[w]):
        v=np.load(f'data/{w}_fresh_{ch}.npz')
        e=df.query('receiver==@w and channel==@ch').iloc[0]
        u=v['seeds']
        np.testing.assert_array_equal(u,1837000000+100000*i+5000*j+np.arange(e.n//250))
        assert not seeds.intersection(u)
        seeds.update(u)
        assert np.isfinite(v['o']).all() and len(v['o'])==e.n
        assert 0<e.identity_hit<=1 and abs(e.full-e.target-loss[w])<1e-10
        assert abs(e.readout_benefit-e.delay_cost-e.net_benefit)<1e-8
        data_by_seed=[]
        for k in range(3):
            b=bank(w,k,'fresh',ch)
            d,s,f=pack(w,k,'fresh',[ch])
            assert np.array_equal(b[0,-1,:,0],out(w,d,s,[LO]*len(s),0,16)[0]&~f)
            data_by_seed.append(b.mean(2))
        records=np.stack(data_by_seed)
        for k,vv in enumerate([*records,records.mean(0)]):
            vals=[interp(v1,1,e.target) for v1 in vv]
            a,b,c=np.array([v1[1:].sum() for v1 in vals])
            assert np.isfinite([a,b,c]).all()
            rawrows.append([w,ch,k if k<3 else -1,a,b,c,100*(a-c)/a])
            if k==3:
                np.testing.assert_allclose([a,b,c],[e.early,e.masked,e.informed],rtol=1.e-8)
                for z in g.query('receiver==@w and channel==@ch').itertuples():
                    for v1,v2 in zip(vv,[z.early,z.masked,z.informed]):
                        t=interp(v1,z.x,e.target)
                        np.testing.assert_allclose(t[1]+z.x*t[2]+t[3],v2,rtol=1.e-8)
    means=df.query('receiver==@w and n==6000')[NAMES].mean()
    assert r[w].shape==(2000,3)
    np.testing.assert_allclose(r[w][0],means.values)
    for k,m in enumerate(NAMES):
        a=summary.query('receiver==@w and metric==@m').iloc[0]
        np.testing.assert_allclose([a.low95,a.high95,a.low97p5,a.high97p5],np.percentile(r[w][1:,k],[2.5,97.5,1.25,98.75]))
assert len(seeds)==224 and min(seeds)>1720400000
pd.DataFrame(rawrows,columns='receiver channel seed early masked informed net_benefit'.split()).to_csv(D/'seed_check.csv',index=False)
print('Verified 224 distinct fresh batch seeds, 56,000 packets, 90 matched curves for three arms against the prior hull code, CRC-based full processing against the reference, bootstrap endpoints and aggregates.')
print('Packets flagging any false CRC on a candidate path',df.any_false_crc.sum())

