"""Independent arithmetic and endpoint checks. Run after study.py test and envelope.py."""
from itertools import product
import pandas as pd, numpy as np
from scipy.stats import binom
from study import kinds,cases,data,delta,overhead,N
from envelope import lines,value
from pathlib import Path

def main():
    df=pd.read_csv('results/results.csv')
    assert len(df)==130 and not df.duplicated(['profile','receiver','policy']).any()
    # All Boolean outcomes, including undetected errors, without probabilistic assumptions.
    for A,F,S in product((0,1),repeat=3):
        r0=1-A
        r=1-(1-F)*A
        X=F*A
        assert r-r0==X
        for d1,d2 in product([0,.5,1],repeat=2):
            literal=d1+r0*d2-((1-F)*d1+r*(1-S)*d2)
            assert literal==F*d1+(1-A)*S*d2-X*(1-S)*d2
    seen=set()
    for k,case in product(kinds,cases):
        a,s=data(k,case,True)
        q=pd.read_csv(f'packets/test_{k}_{case}.csv.gz')
        assert not seen.intersection(set(q.seed))
        seen.update(q.seed)
        assert len(q)==N and (q.good1<=q.pass1).all() and (q.good2<=q.pass2).all()
        raw=df[(df.receiver==k)&(df.profile==case)]
        assert len(raw)==13
        for row in raw.itertuples():
            t=row.policy.split('_')[0]
            # Re-evaluate comparisons at full threshold precision.
            import json
            d,v=json.loads(Path('models/cuts.json').read_text())[k][row.policy]
            deferred=(s[t][0]<=d)&(d!=-100)
            first=~deferred & q.pass1.values
            rerun=~first
            final=rerun & ((s[t][1]>v)|(v==-100))
            delivered=(first&q.good1.values)|(final&q.good2.values)
            assert np.isclose(row.delivery_pct,100*delivered.mean())
            assert row.lost==np.sum(a['ok']&~delivered)
            assert row.extra==int(rerun.sum()-(~a['cr']).sum())
            en=a['unit']+np.where(first,0,a['price'])+np.where(deferred,0,a['D'])+np.where(final,a['K'],0)+(1+rerun.astype(float))*overhead[t]/3e7
            assert np.isclose(en.mean(),row.policy_mJ)
            assert np.isclose(100*(1-en.mean()/a['E0'].mean()),row.saving_pct)
            assert np.isclose(row.saving_lower_mJ,row.B_lower_mJ-row.repeat_mJ*row.extra_upper_pct/100)
            for z,u in [(row.lost,row.gross_upper_pct),(row.extra,row.extra_upper_pct)]:
                if u==0: assert d==-100 and z==0
                else:assert abs(binom.cdf(z,N,u/100)-delta)<1e-9
    boundaries=pd.read_csv('results/envelope.csv')
    for k in kinds:
        # All five profiles at nominal cost. No admissible rule has positive worst-case evidence.
        for _,g in df[df.receiver==k].groupby("policy"):
            assert len(g)==5
            assert g.gross_upper_pct.max()>.5 or g.extra_upper_pct.max()>1 or g.saving_lower_mJ.min()<=0
        r=lines(k)
        z=boundaries[boundaries.receiver==k]
        for x in np.linspace(0,100,10001):
            win=z.winner.values[np.searchsorted(z.from_mJ.values,x,side='right')-1]
            b=value(r,x)
            assert b[win]>=max(b.values())-1e-10
    print('PASS: 200,000 packet positions, 130 configurations, all Boolean paths, binomial limits, 20,002 price checks.')
if __name__=='__main__':main()
