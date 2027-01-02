"""Reproduce the second table using the archived per-channel estimates.
Source revision c7f20d2d34115a7ae5bb999823cc2871066b57e8, Gilzuk/relaynet2-paper
Directory supplementary/dfe_study/letter_gain/3gpp/real. Use Python 3.
Run from the directory containing the two CSV files. Output goes to stdout.
"""
import csv
from decimal import Decimal, ROUND_HALF_UP, getcontext
getcontext().rounding=ROUND_HALF_UP
def rows(f):
    with open(f+'.csv',newline='') as h:
        return list(csv.DictReader(h))
a=rows('ablation')
c=rows('coordination')
assert len(a)==8 and sum(int(r['n']) for r in a)==400000
assert len(set((r['receiver'],r['channel']) for r in a))==8
def ci(row,keys,d):
    v,l,h=[100*Decimal(row[k]) for k in keys]
    assert 0<l<v<h
    return f'{v:.{d}f} [{l:.{d}f}, {h:.{d}f}]'
names={'robot1':'Factory','TDL-A30':'TDL-A','TDL-B100':'TDL-B','TDL-C300':'TDL-C'}
last=None
for r in a:
    k,chan=r['receiver'],r['channel']
    assert r['real_checksum']=='True'
    if k!=last:
        if last:print(r'\midrule')
        print(r'\multicolumn{4}{@{}l}{\emph{'+('RedCap' if k=='rc' else 'NB-IoT')+r'}}\\')
        last=k
    pool=[p for p in c if p['receiver']==k and p['channel']==chan and p['policy'] in ['linear together','linear alone','linear own cost']]
    assert len(pool)==3 and all(p['covered']=='True' and p['n']==r['n'] for p in pool)
    p=min(pool,key=lambda z:float(z['fewer']))
    assert p['policy']==('linear together' if k=='rc' else 'linear own cost')
    s=float(p['fewer'])
    assert abs(float(r['saved'])-float(p['saved_network']))<0.00002
    assert abs(float(r['full_correct'])-float(r['network_correct'])-float(r['lost']))<2e-6
    m=float(r['network_M'])*1000*s/(1-s)
    print(names.get(chan,chan),'&',ci(r,['lost','lost_lo','lost_hi'],3),'&',ci(p,['fewer','lo','hi'],1),'&',round(m),r'\\')

