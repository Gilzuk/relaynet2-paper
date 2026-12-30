"""Read the paired comparison on a phone-sized page."""
import pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
d=pd.read_csv('results/fresh_means.csv').query("load==0.95 and lag==1").set_index(["code","policy"])
ink,slate,teal,red="#142F45","#425D72","#006B60","#A33F26"
f=plt.figure(figsize=(6,7.6))
a=f.add_axes([0,0,1,1],xlim=(0,600),ylim=(760,0));a.set_axis_off()
def t(x,y,s,size=14,c=ink,b=False,h='left'):
    a.text(x,y,s,ha=h,va='center',fontsize=size,color=c,weight='bold' if b else 'normal')
t(22,30,'HEAVY LOAD    /    32 DEVICES    /    40 PAIRED RUNS',11,teal,True)
t(22,80,'Does coordination help?',22,ink,True)
t(22,126,'Both schedules use the same receiver.',14,slate)
t(22,160,'Only the scheduler’s success estimates change.',13,slate)
for i,k in enumerate(['rc','nb']):
    y=212+225*i
    t(22,y,['RedCap-like LDPC','NB-IoT-like TBCC'][i],16,ink,True)
    for x,s in [(305,'Unaware'),(463,'Coordinated'),(578,'Change')]:t(x,y+41,s,12,slate,True,'right')
    for j,(name,field) in enumerate([('On time','delivery_pct'),('Uplink','ul_pct'),('Repeats','retries_per100')]):
        yy=y+85+46*j
        if j%2==0:a.add_patch(Rectangle((12,yy-21),576,42,facecolor='#EDF4F5',lw=0))
        t(22,yy,name,14,ink,True)
        l,r=[d.loc[(k,p),field] for p in ['priceBlind','price']]
        for x,v in [(305,l),(463,r)]:t(x,yy,f'{v:.2f}',14,ink,False,'right')
        t(578,yy,f'{r-l:+.2f}'.replace('-','−'),14,red if j==1 else teal,True,'right')
t(22,659,'Counts per 100 arrivals. Uplink uses only',13,slate)
t(22,691,'uplink arrivals. Values round independently.',13,slate)
t(22,733,'More packets delivered, fewer uplink successes.',12.7,ink,True)
f.savefig('Coordination_Results.png',dpi=200)
