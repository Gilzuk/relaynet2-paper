"""Figure for the link manuscript. All values are computed from device.csv."""
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({'pdf.fonttype':42,'font.size':8,'font.family':'DejaVu Sans'})
a=pd.read_csv('results/device.csv').query("profile=='mixed' and feedback==0.1 and q==1 and scale==1")
f,axes=plt.subplots(2,1,figsize=(3.5,2.55))
f.subplots_adjust(top=.88,bottom=.095,left=.235,right=.825,hspace=.66)
for k,ax,head in zip(['rc','nb'],axes,['RedCap-like LDPC','NB-IoT-like TBCC']):
    b=a[a.code==k].set_index('policy').loc[['base','linear','tree','air','all']]
    y=range(len(b))
    ax.barh(y,b.retries,height=.58,color=['#718499','#43659B','#007164','#305065','#904E28'])
    ax.set(xlim=(0,55),ylim=(4.55,-.55),yticks=list(y),yticklabels=['Standard','Linear','Trees','Priced','Always'],xticks=[0,20,40])
    ax.set_title(head,loc='left',fontsize=8.5,weight='bold',pad=3)
    ax.tick_params(length=0,pad=2)
    ax.spines[:].set_visible(False)
    for j,v in enumerate(b.retries):ax.text(56,j,f'{v:.2f}',ha='left',va='center')
    ax.grid(axis='x',lw=.4,color='#D3DDE5');ax.set_axisbelow(True)
f.savefig('retries.pdf')
