"""Exploratory forecast based on the 1x operating points on calibration channels only."""
import pandas as pd,numpy as np
x=pd.read_csv("out/channels_cal.csv")
x=x[x.x==1].copy()
x['A']=x.fix_before+x.gate_before-x.fix_inside-x.gate_inside
x['D']=x.decode_before-x.decode_inside
a=x.groupby('receiver')[['A','D']].mean()
a['ratio']=-a.A/a.D
a['positive_root']=a.ratio.where(a.ratio>0)
print(a);a.to_csv('out/cal_forecast.csv')
