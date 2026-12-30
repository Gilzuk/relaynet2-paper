"""Generate the letter figures and a stand-alone visual comparison."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
from envelope import lines
plt.rcParams.update({'font.size':8,'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0})
ink='#122F46';teal='#007068';blue='#30579B';orange='#B04C16';slate='#52697F';grid='#D9E1E5'
q=pd.read_csv('results/results.csv').set_index(['receiver','profile','policy'])
def get(k,case,p,col='saving_pct'):return q.loc[(k,case,p),col]
rc=['mixed','noise','interference','persistent','reliable']
label=['Mixed','High noise','Interference','Persistent','Reliable']
funcs=[('prior','Prior',slate,'o'),('pilot_both','Pilot',orange,'^'),('log_both','Log',blue,'s'),('mlp_both','Neural',teal,'D')]
fig,ax=plt.subplots(1,2,figsize=(3.5,2.13),sharey=True)
fig.subplots_adjust(left=.223,right=.99,top=.755,bottom=.23,wspace=.18)
for i,(k,a) in enumerate(zip(['rc','nb'],ax)):
    a.grid(axis='x',color=grid,lw=.5)
    a.axvline(0,color='#707880',lw=.55)
    for j,(name,l,col,mark) in enumerate(funcs):
        x=[get(k,c,name) for c in rc]
        a.errorbar(x,np.arange(5)+(j-1.5)*.176,xerr=[get(k,c,name,'half95') for c in rc],fmt=mark,color=col,ms=2.8,mew=.45,lw=.6,label=l)
    a.set(xlim=((-2.5,24) if i==0 else (-.3,1.28)),ylim=(4.52,-.52))
    a.set_xticks([0,10,20] if i==0 else [0,.5,1])
    a.set_yticks(range(5),label)
    a.set_title(['LDPC','TBCC'][i],pad=3,fontsize=8,weight='bold')
    a.tick_params(labelsize=7.2,pad=2)
fig.legend(*ax[0].get_legend_handles_labels(),loc='upper center',ncol=4,handletextpad=.15,columnspacing=.8,frameon=False,fontsize=7.2,handlelength=1.1)
fig.text(.58,.026,'Device energy saved (%)',ha='center',fontsize=8)
fig.savefig('comparison.pdf')
plt.close(fig)
fig,axs=plt.subplots(2,1,figsize=(3.48,2.85))
fig.subplots_adjust(left=.16,right=.96,top=.965,bottom=.165,hspace=.32)
for i,(k,a) in enumerate(zip(['rc','nb'],axs)):
    r=lines(k);x=np.linspace(0,52 if i==0 else 2,1501)
    ys={j:1000*np.min(z[:,0,None]+x*z[:,1,None],axis=0) for j,z in r.items()}
    a.grid(axis='y',color=grid,lw=.5)
    a.set_xlim(0,x[-1]);a.set_ylim(0,164 if i==0 else 4.9)
    a.tick_params(pad=2,labelsize=7.2)
    if i==0:
        pick=[('mlp_both',teal),('prior',slate),('log_last',blue)]
        a.set_yticks([0,50,100,150]);a.set_xticks([0,10,20,30,40,50])
        a.text(15,109,'Neural, both',color=teal,fontsize=7)
        a.text(31,56,'Prior',color=slate,fontsize=7)
        a.text(34,7,'Log, last only',color=blue,fontsize=7)
    else:
        pick=[('pilot_both',orange),('pilot_last',blue)]
        a.set_yticks([0,2,4]);a.set_xticks([0,.5,1,1.5,2])
        a.text(.54,3.25,'Pilot, both',color=orange,fontsize=7)
        a.text(1.15,1.78,'Pilot, last only',color=blue,fontsize=7)
    for j,col in pick:
        a.plot(x,ys[j],lw=.85,color=col,ls='--')
        a.plot(x,np.where(ys[j]>=np.max(list(ys.values()),axis=0)-1e-9,ys[j],np.nan),lw=2,color=col)
    a.text(.98,.88,['LDPC','TBCC'][i],transform=a.transAxes,weight='bold',va='top',ha='right',color=ink)
fig.text(.015,.57,'Lower bound (µJ / original)',rotation=90,va='center')
fig.text(.55,.014,'Cost of one extra copy (mJ)',ha='center')
fig.savefig('envelope.pdf');plt.close(fig)
# Horizontal bars and direct labels for a phone-sized reading view.
fig=plt.figure(figsize=(9.3,7.2),facecolor='white')
def title(x,y,s,size=12,c=ink,**kwargs):fig.text(x,y,s,fontsize=size,color=c,**kwargs)
title(.04,.946,'When does delaying a decode save energy?',20,weight='bold')
title(.04,.898,'Modeled device energy saved vs. immediate decoding  •  20,000 packets per case',12,slate)
for j,(name,l,col) in enumerate([('prior','Previous pilot rule',slate),('pilot_both','Tuned pilot rule',orange),('mlp_both','Neural rule',teal)]):
    title([.04,.377,.688][j],.835,'■  '+l,12,col,weight='bold')
for i,k in enumerate(['rc','nb']):
    left=.208+i*.406
    a=fig.add_axes([left,.143,.354,.596])
    title(left,.77,['RedCap-like LDPC','NB-IoT-like TBCC'][i],13,weight='bold')
    xs=24 if not i else 1.26
    a.set(xlim=(-.20*xs,1.35*xs),ylim=(4.55,-.55))
    a.axvline(0,color='#7E8994',lw=.85)
    a.grid(axis='x',color=grid,lw=.7)
    a.set_xticks([0,10,20] if not i else [0,.5,1])
    a.tick_params(axis='x',labelsize=10,colors=slate)
    a.set_yticks([])
    for t,case in enumerate(rc):
        if i==0:a.text(-.22*xs,t,label[t],ha='right',va='center',fontsize=11,color=ink,weight='bold')
        if t<4:a.axhline(t+.50,color='#EFF2F5',lw=1)
        for j,(p,col) in enumerate([('prior',slate),('pilot_both',orange),('mlp_both',teal)]):
            y=t+(j-1)*.244; v=get(k,case,p)
            a.barh(y,v,height=.19,color=col)
            val=f'{v:.2f}%' if abs(v)>=.005 else '≈0%'
            a.text(max(v,0)+.027*xs,y,val,va='center',ha='left',color=col,fontsize=10.2,weight='bold' if j==2 else 'normal')
title(.04,.054,'Each panel has its own scale. Negative savings mean the receiver used more energy.',11,slate)
fig.savefig('Receiver_Energy.png',dpi=190)
plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(9.3,4.8))
fig.subplots_adjust(left=.091,right=.967,bottom=.276,top=.679,wspace=.22)
title(.036,.91,'When is another copy too expensive?',20,weight='bold')
title(.036,.84,'Lower bound on device energy saved per original packet (µJ)',12,slate)
for i,(k,a) in enumerate(zip(['rc','nb'],axs)):
    r=lines(k);x=np.linspace(0,52 if not i else 2.05,1800)
    ys={name:1000*np.min(z[:,0,None]+x*z[:,1,None],axis=0) for name,z in r.items()}
    a.grid(axis='y',color=grid)
    a.set_xlim(0,x[-1]);a.set_ylim(0,166 if not i else 5)
    a.tick_params(labelsize=10,colors=slate)
    a.set_title(['LDPC','TBCC'][i],size=13,weight='bold',color=ink)
    if not i:
        pick=[('mlp_both',teal),('prior',slate),('log_last',blue)]
        a.text(10,134,'Neural, both stages',color=teal,fontsize=10)
        a.text(33,57,'Previous rule',color=slate,fontsize=10)
        a.text(25,7,'Log, final only',color=blue,fontsize=10)
        a.set_yticks([0,50,100,150])
    else:
        pick=[('pilot_both',orange),('pilot_last',blue)]
        a.text(.54,3.7,'Pilot, both stages',color=orange,fontsize=10)
        a.text(1,1.86,'Pilot, final only',color=blue,fontsize=10)
        a.set_xticks([0,.5,1,1.5,2])
    for j,col in pick:
        a.plot(x,ys[j],color=col,lw=1.2,ls='--')
        a.plot(x,np.where(ys[j]>=np.max(list(ys.values()),axis=0)-1e-9,ys[j],np.nan),lw=3,color=col)
    a.set_xlabel('Extra copy cost (mJ)',fontsize=11,color=ink)
title(.036,.094,'Solid segments show the largest lower bound across the four difficult profiles.',11,slate)
title(.036,.041,'The reliable profile is separate. Immediate decoding used less energy there.',11,slate)
fig.savefig('Retry_Cost.png',dpi=180)
