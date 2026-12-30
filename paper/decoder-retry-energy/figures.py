"""Reproduce manuscript figures and portrait views from the frozen results."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from envelope import lines

plt.rcParams.update({"font.family":"DejaVu Sans", "pdf.fonttype":42,
                     "font.size":8, "axes.spines.top":False,
                     "axes.spines.right":False, "axes.spines.left":False,
                     "axes.spines.bottom":False, "xtick.major.size":0,
                     "ytick.major.size":0, "axes.axisbelow":True})
ink, grey, teal, blue = "#122E43","#465E71","#006B60","#255597"
red, pale, rule = "#A2371B","#ECF6F4","#CEDBE2"
df=pd.read_csv("results/results.csv").set_index(["receiver","profile","policy"])
sw=pd.read_csv("results/envelope.csv")
names={"rc":"RedCap-like LDPC","nb":"NB-IoT-like TBCC"}
methods=["prior","pilot_both","log_both","mlp_both"]
colors=[grey,blue,"#83512C",teal]
def num(v):
    return (f"{v:.3f}" if 0<abs(v)<.005 else f"{v:.2f}").replace("-","−")
def get(k,p,c="mixed",field="saving_pct"):
    return df.loc[(k,c,p),field]
def switches(k):
    return sw.loc[sw.receiver==k,"from_mJ"].to_numpy()[1:]

# Fig. 1. Direct labels keep the two codes separate and retain uncertainty.
def comparison():
    f=plt.figure(figsize=(3.5,2.32))
    for i,k in enumerate(names):
        top=.935-i*.5
        f.text(.005,top,names[k],color=ink,weight="bold",fontsize=8.5)
        f.text(.995,top,"Energy saved",color=grey,ha="right")
        a=f.add_axes([.26,top-.322,.54,.30])
        a.set(ylim=(3.45,-.45),xlim=((-0.5,12.5) if i==0 else (-.15,.51)))
        a.set_xticks([0,4,8,12] if i==0 else [-.1,0,.2,.4])
        a.set_yticks(range(4),["Fixed","Pilot","Log","Neural"])
        a.axvline(0,color=grey,lw=.7)
        a.grid(axis="x",color=rule,lw=.5)
        a.tick_params(colors=ink,pad=2,labelsize=8)
        for j,p in enumerate(methods):
            x=get(k,p)
            a.errorbar(x,j,xerr=get(k,p,field="half95"),color=colors[j],
                       fmt="o",markersize=3.5,lw=1.2,capsize=2,mew=1)
            a.text(1.36,j,num(x)+"%",ha="right",va="center",
                   transform=a.get_yaxis_transform(),color=ink,
                   weight="bold" if j==3 else "normal")
    f.savefig("comparison.pdf")
    plt.close(f)

# Fig. 2. Only the maximizing bound is drawn. Each tick marks a switch.
def envelope():
    f=plt.figure(figsize=(3.5,2.77))
    for i,k in enumerate(names):
        a=f.add_axes([.138,.606-.44*i,.842,.27])
        r=lines(k)
        edges=[0,*switches(k),56 if i==0 else 2]
        tags=["Neural\nboth","Fixed\nfirst","Log\nlast"] if i==0 else ["Pilot, both","Pilot, last"]
        a.set(xlim=(0,edges[-1]),ylim=(0,161 if i==0 else 4.9))
        a.set_yticks([0,75,150] if i==0 else [0,2,4])
        a.grid(axis="y",color=rule,lw=.5)
        a.set_xticks(edges,["0",*[num(z) for z in edges[1:-1]],str(edges[-1])])
        a.tick_params(labelsize=8,colors=ink,pad=2)
        a.text(-.15,1.22,"LDPC" if k=="rc" else "TBCC",transform=a.transAxes,
               color=ink,weight="bold",va="center",fontsize=8.2)
        for j,(lo,hi) in enumerate(zip(edges,edges[1:])):
            mid=(lo+hi)/2
            x=np.linspace(lo,hi,700)
            vals=np.array([np.min(z[:,0,None]+x*z[:,1,None],axis=0) for z in r.values()])
            a.axvspan(lo,hi,color=[pale,"#EFF2FA","#F8F3EA"][j],zorder=-3)
            a.plot(x,1000*vals.max(axis=0),lw=1.9,color=ink)
            a.text(mid,1.22,tags[j],ha="center",va="center",color=ink,
                   fontsize=8,linespacing=1.03,transform=a.get_xaxis_transform())
            if j:
                a.axvline(lo,color=grey,lw=.75,ls="--")
        a.margins(x=0)
    f.text(.006,.73,"µJ",color=ink,rotation=90,va="center",fontsize=8)
    f.text(.006,.29,"µJ",color=ink,rotation=90,va="center",fontsize=8)
    f.text(.55,.01,"Cost per extra copy (mJ)",ha="center",color=ink,fontsize=8.5)
    f.savefig("envelope.pdf")
    plt.close(f)

# Portrait figures use a common 0–12 percent reference for both radio types.
def page():
    f=plt.figure(figsize=(6,7.1))
    a=f.add_axes([0,0,1,1],xlim=(0,600),ylim=(710,0))
    a.set_axis_off()
    def label(x,y,t,size=15,c=ink,b=False,align="left"):
        a.text(x,y,t,color=c,fontsize=size,weight="bold" if b else "normal",
               ha=align,va="center")
    def box(x,y,w,h,c):
        a.add_patch(Rectangle((x,y),w,h,facecolor=c,lw=0))
    return f,label,box

def energy():
    f,t,rect=page()
    t(26,31,"TWO-ROUND HARQ    /    MIXED CHANNEL",12,teal,True)
    t(26,80,"Receiver energy saved",24,ink,True)
    t(26,124,"Compared with decoding immediately",15,grey)
    for i,k in enumerate(names):
        y=180+i*215
        t(26,y,names[k],17,ink,True)
        for j,p in enumerate(["prior","pilot_both","mlp_both"]):
            yy=y+50+50*j
            x=get(k,p)
            col=red if x<0 else [grey,blue,teal][j]
            t(26,yy,["Fixed pilot","Tuned pilot","Neural"][j],14.5,ink,j==2)
            rect(211,yy-11,248,22,"#EBEFF1")
            width=x*248/12
            rect(211,yy-11,width,22,col)
            t(574,yy,num(x)+"%",15,col,True,"right")
        rect(210,y+32,1,136,grey)
    rect(24,592,552,1.5,rule)
    t(26,623,"Both groups use the same scale.",14,ink,True)
    t(26,656,"Negative means more energy used.",13.5,grey)
    t(26,686,"Modeled over 20,000 packets per receiver.",13.5,grey)
    f.savefig("Mixed_Energy.png",dpi=220)
    plt.close(f)

def costs():
    f,t,rect=page()
    t(26,31,"TWO-ROUND HARQ    /    FOUR ADVERSE PROFILES",11.5,teal,True)
    t(26,80,"When should you skip?",23,ink,True)
    t(26,121,"The choice depends on the cost of a repeat.",14,grey)
    for i,k in enumerate(names):
        y=[175,414][i]
        t(26,y,names[k],16.5,ink,True)
        t(574,y,f"Model  {get(k,'prior',field='repeat_mJ'):.2f} mJ",13,teal,True,"right")
        x=switches(k)
        prices=[f"Below {x[0]:.2f}"]
        if i==0: prices.append(f"{x[0]:.2f}–{x[1]:.2f}")
        prices.append(f"Above {x[-1]:.2f}")
        choices=(["Neural at both stages","Fixed at first only","Log at last only"]
                 if i==0 else ["Pilot at both stages","Pilot at last only"])
        t(26,y+40,"REPEAT COST (mJ)",11.5,grey,True)
        t(260,y+40,"PREFERRED RULE",11.5,grey,True)
        for j,price in enumerate(prices):
            yy=y+81+j*47
            if j==0: rect(18,yy-22,564,44,pale)
            t(26,yy,price,14,ink)
            t(260,yy,choices[j],14,teal if j==0 else ink,j==0)
    rect(24,582,552,1.5,rule)
    t(26,609,"Each rule maximizes the worst-case lower",13.5,grey)
    t(26,638,"bound on savings. Thresholds are rounded.",13.5,grey)
    t(26,675,"With all five profiles, decode immediately.",13.4,ink,True)
    f.savefig("Repeat_Decisions.png",dpi=220)
    plt.close(f)

def profiles():
    f,t,rect=page()
    t(24,30,"MODELED RECEIVER ENERGY    /    ALL PROFILES",11.5,teal,True)
    t(24,75,"Savings by channel",23,ink,True)
    t(24,112,"Relative to immediate decoding, in percent",14,grey)
    for i,k in enumerate(names):
        y=164+259*i
        t(24,y,names[k],16,ink,True)
        for j,name in enumerate(["Fixed","Pilot","Log","Neural"]):
            t(278+99*j,y+36,name,13,grey,True,"right")
        for h,(case,name) in enumerate(zip(["mixed","noise","interference","persistent","reliable"],
                                           ["Mixed","High noise","Interference","Persistent","Reliable"])):
            yy=y+72+34*h
            if h%2==0:rect(16,yy-16,568,32,"#F0F4F6")
            t(24,yy,name,13.5)
            for j,p in enumerate(methods):
                x=get(k,p,case)
                t(278+99*j,yy,num(x),13.5,red if x<0 else ink,j==3,"right")
    t(24,684,"Negative values mean higher energy use.",13.5,grey)
    f.savefig("Channel_Savings.png",dpi=220)
    plt.close(f)

if __name__=="__main__":
    comparison()
    envelope()
    energy()
    costs()
    profiles()
