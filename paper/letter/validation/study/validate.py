from pathlib import Path
import pandas as pd,numpy as np
frames=[];fc=pd.read_csv("out/cal_forecast.csv").set_index('receiver')
for split in ('test','sync'):
 a=pd.read_csv(f'out/channels_{split}.csv')
 assert len(a)==56 and a.target.lt(a.full).all()
 print(split,'minimum successful draws per channel',a.valid.min())
 for col in ['before','inside']:
    np.testing.assert_allclose(a[col],a['fix_'+col]+a['gate_'+col]+a.x*a['decode_'+col])
 for r in a.itertuples():
    h=fc.loc[r.receiver]
    held=r.channel in ['TDL-B100','EVA','robot1']
    for method,inside in [('1x cost decomposition',h.A+r.x*h.D>0),('fixed placement',r.receiver=='nb')]:
        picked=r.inside if inside else r.before
        frames.append([split,r.receiver,r.channel,r.x,held,method,int(inside),int(r.inside<r.before),100*(picked/min(r.before,r.inside)-1)])
 q=pd.read_csv(f'out/sensitivity_{split}.csv')
 q['cost']=q.fixed+q.gate+q.x*q.decode
 df=q.pivot(index=['receiver','split','channel','x','loss_ratio','seed'],columns='mode',values='cost').reset_index()
 df['saving']=100*(1-df[1]/df[0]);df.to_csv(f'out/paired_{split}.csv',index=False)
 print(split,'sensitivity comparison missing',df.saving.isna().sum())
 print(df.query('seed==-1').groupby(['receiver','loss_ratio','x']).saving.mean().unstack().round(2).to_string())
 print(df.query('seed>=0 and loss_ratio==1').groupby(['receiver','seed','x']).saving.mean().unstack().round(2).to_string())
df=pd.DataFrame(frames,columns='split receiver channel x held_out_profile method predicted_inside observed_inside regret_pct'.split())
df['hit']=df.predicted_inside==df.observed_inside
df.to_csv('out/forecast_checks.csv',index=False)
print(df[df.held_out_profile].groupby(['split','method']).agg(hits=('hit','sum'),n=('hit','count'),mean_regret=('regret_pct','mean'),maximum=('regret_pct','max')).to_string())

