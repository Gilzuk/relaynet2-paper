"""Illustration, neither simulated nor measured: energy of the receivers from their clock cycles (ablation.csv) and published power figures -> energy.csv (one packet), budget.csv (whole device). python energy.py
Processor: Vega, a 22 nm chip with the same family of core (RI5CY, now CV32E40P): up to 15 mW at 450 MHz with its memory on, 33 pJ per cycle (D. Rossi et al., arXiv:2110.09101, Sec. III). For the range: 28.7 pJ, the core alone, dynamic power, 65 nm, 1.08 V; 80 pJ, a 65 nm cluster
with memory running one core, 4 mW at 50 MHz (M. Gautschi et al., arXiv:1608.08376, Table V and Sec. VI-A).
Radio and device: commercial modules, measured (A. Sørensen et al., IEEE Internet Things J. 9(12), 2022, arXiv:2106.13286, Table X). NB-IoT: N211. No measured figure of a RedCap module was found; LTE-M (R410M), with the same 72 subcarriers, stands in for it. The receive power of a module contains its own decoding, so the shares are rather too small."""
import pandas as pd; from pathlib import Path; HM = Path(__file__).resolve().parent; T = 1e-3                                            # one packet lasts 1 ms
PJ = dict(main=15e-3 / 450e6, low=28.7e-12, high=4e-3 / 50e6); RX = dict(nb=.222134, rc=.335607); TX = 1.322157                          # W
SLEEP = dict(nb=9.5e-6, rc=46e-6); SYNC = dict(nb=.160, rc=1.095); CDRX, ON = 34.458e-3, .319e-3                                       # W power saving mode; J synchronization at each wake-up; W sleep and J on-duration while connected (LTE-M)
d = pd.read_csv(HM / 'ablation.csv').rename(columns=dict(full_M='M_full', network_M='M_network')); R = []
for r in d.itertuples():
    q = dict(receiver=r.receiver, channel=r.channel, radio_uJ=1e6 * RX[r.receiver] * T)
    for k, e in PJ.items():
        f, n = (1e12 * e * m for m in (r.M_full, r.M_network)); s = '' if k == 'main' else '_' + k; q |= {f'full_uJ{s}': f, f'network_uJ{s}': n, f'saved_uJ{s}': f - n, f'saved_reception{s}': (f - n) / (f + 1e6 * RX[r.receiver] * T)}
    R.append(q)
e = pd.DataFrame(R); e.to_csv(HM / 'energy.csv', index=False, float_format='%.5g'); print(e.round(3).T.to_string()); m = e.groupby('receiver')[['full_uJ', 'saved_uJ', 'radio_uJ']].mean() * 1e-6; B = []
for w in ('rc', 'nb'):                                                                                                                  # one report per hour with one downlink packet; the budget is a lower bound: sleep and synchronization only, sending is left out
    b = 3600 * SLEEP[w] + SYNC[w] + m.radio_uJ[w] + m.full_uJ[w]; B.append(dict(receiver=w, use='one report per hour, budget without sending', budget_mJ=1e3 * b, saved_mJ=1e3 * m.saved_uJ[w], saved=m.saved_uJ[w] / b))
for ms in (20, 100, 1000):                                                                                                              # connected device: one downlink packet per period, answered with 1 ms at 23 dBm; sleep between
    b = CDRX * (ms / 1e3 - 3e-3) + ON + m.radio_uJ.rc + m.full_uJ.rc + TX * T; B.append(dict(receiver='rc', use=f'connected, one packet and answer every {ms} ms', budget_mJ=1e3 * b, saved_mJ=1e3 * m.saved_uJ.rc, saved=m.saved_uJ.rc / b))
b = pd.DataFrame(B); b.to_csv(HM / 'budget.csv', index=False, float_format='%.5g'); print(b.to_string())
