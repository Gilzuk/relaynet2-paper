"""Audit a newly generated block in each test cell and all binary outcomes."""
import numpy as np
from generate import batch,profiles
from device import load
from joint import joint
from pathlib import Path
import pandas as pd
def main():
    ids=set()
    for k in ('nb','rc'):
        for c in profiles:
            for split,n in [('dev',8000),('test',20000)]:
                q=load(k,c,split)
                seeds=set(q.seed)
                assert len(seeds)==n//500 and seeds.isdisjoint(ids)
                ids.update(seeds)
                a=np.fromfile(f'results/{split}_{k}_{c}.bin','u1').reshape(4,n)
                assert np.array_equal(a[0],q.pass1.astype(int)+2*q.good1+4*q.good2)
                assert np.all((a&1)>=(a[0]&1)) and np.all((a>>2)==q.good2.to_numpy())
                assert np.all((a&2)<=2*(a&1))
                assert (a[:,q.pass1]==a[0,q.pass1]).all()
                if split=='test':
                    z=batch((k,c,0,500,40000000))
                    np.testing.assert_allclose(q[z.columns].iloc[:500].to_numpy(float),z.to_numpy(float),rtol=1e-7,atol=1e-10)
                    df=pd.read_csv('results/device.csv')
                    rows=df.query('code==@k and profile==@c and feedback==.1 and scale==1 and q==1').set_index('policy')
                    for j,p in enumerate(['base','tree','air','all']):
                        ack=(a[j]&1)>0
                        ok=((a[j]&2)>0)|(~ack&q.good2.values)
                        assert np.isclose(100*ok.mean(),rows.loc[p,'delivery'])
                        assert np.isclose(100*(~ack).mean(),rows.loc[p,'retries'])
                        assert np.isclose((ack&~q.pass1&~q.goodj).sum(),rows.loc[p,'false_rescue'])
    print('PASS. 280000 original positions, four pilot/control outcomes per position, 5000 full test regenerations.')
if __name__=='__main__':main()
