"""Matched trial contrasts conditional on the shared empirical link tables."""
import pandas as pd, numpy as np
from scipy.stats import t
import sys
fresh=len(sys.argv)>1
name="fresh_" if fresh else ""
s=pd.read_csv("results/"+name+"site.csv")
keys=['code','load','lag']
metrics=['delivery_pct','retries_per100','retries_per100_delivered','expired_pct','dl_pct','ul_pct','edge_pct','jain','delay','p95']
assert len(s)==(5760 if fresh else 4320) and s.groupby(keys+['trial']).arrivals.nunique().max()==1
assert (s.arrivals==s.expired+s.failed+s.delivered).all()
assert (s.slots<=3520).all()
m=s.groupby(keys+['policy'])[metrics].mean().reset_index()
m.to_csv("results/"+name+"means.csv",index=False)
rows=[]
for params,g in s.groupby(keys):
    for col in metrics:
        z=g.pivot(index='trial',columns='policy',values=col)
        assert z.shape==(40,12 if fresh else 9) and not z.isna().any().any()
        for other in z.columns:
            d=(z.price if fresh else z.coordinated)-z[other]
            rows.append([*params,col,other,d.mean(),d.sem()*t.ppf(.975,39),d.sem()*t.ppf(1-.025/12,39)])
d=pd.DataFrame(rows,columns=keys+['metric','comparison','delta','half95','half12'])
d.to_csv("results/"+name+"contrast.csv",index=False)
print(m.query('load==0.95 and lag==1').round(3).to_string(index=False))
print(d.query("metric=='delivery_pct' and comparison=='separate'").round(3).to_string(index=False))
