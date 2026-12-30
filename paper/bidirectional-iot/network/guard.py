import pandas as pd
from scipy.stats import t
s=pd.read_csv("results/guard.csv")
assert len(s)==640 and (s.arrivals==s.expired+s.failed+s.delivered).all()
m=['delivery_pct','dl_pct','ul_pct','retries_per100','edge_pct','delay','expired_pct']
z=[]
for (k,lag),g in s.groupby(['code','lag']):
    for metric in m:
        x=g.pivot(index='trial',columns='policy',values=metric)
        assert x.shape==(40,4)
        for r in ('price','priceBlind','guardBlind'):
            d=x.guarded-x[r]
            z.append([k,lag,metric,r,x.guarded.mean(),x[r].mean(),d.mean(),t.ppf(.975,39)*d.sem()])
df=pd.DataFrame(z,columns='code lag metric reference guarded baseline delta half95'.split())
df.to_csv('results/guard_comparisons.csv',index=False)
print(df.query("reference=='priceBlind' and metric=='ul_pct'").round(3))
