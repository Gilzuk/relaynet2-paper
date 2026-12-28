"""Estimated arithmetic energy of the receivers in pair.csv -> pair_energy.csv. Energy per 16-bit floating-point operation at 45 nm, 0.9 V: multiplication 1.1 pJ, addition 0.4 pJ;
read of a small (8 KB) memory 10 pJ (M. Horowitz, ISSCC 2014). Not measured; data transport, control and leakage are left out for both receivers.
Per symbol: network 860 multiplications, as many additions, 60 activations by table (one memory read each). Search: 6,976 multiplications; per pass of 128 multiplications (64 branches, I and Q)
128 subtractions, 64 sums of I and Q, 64 path additions and 48 comparisons; as many additions as multiplications in the least-squares steps."""
import pandas as pd
from pathlib import Path
H = Path(__file__).resolve().parent; MUL, ADD, MEM, T = 1.1, .4, 10., 82
def search_energy(m): p = m / (128 + 464 / T); return m * MUL + p * (128 + 64 + 64 + 48 + 464 / T) * ADD
NET, HI, LO = 860 * (MUL + ADD) + 60 * MEM, search_energy(6976), search_energy(860); d = pd.read_csv(H / 'pair.csv'); f = lambda r: (r.mults - 860) / 6976
d['uJ_per_packet'] = [{'network alone': NET, 'trellis 6976': HI}.get(r.receiver, (LO if r.receiver == 'classical pair' else NET) + f(r) * HI) * T * 1e-6 for r in d.itertuples()]
d['mult_M_per_packet'] = d.mults * T / 1e6; d['energy_saving'] = 1 - d.uJ_per_packet / (HI * T * 1e-6); d['mult_saving'] = 1 - d.mults / 6976; d['error_free_per_uJ'] = d.packets0 / d.uJ_per_packet
d = d[['sir', 'receiver', 'packets0', 'mult_M_per_packet', 'mult_saving', 'uJ_per_packet', 'energy_saving', 'error_free_per_uJ']]; d.to_csv(H / 'pair_energy.csv', index=False, float_format='%.5g'); print(d.round(3).to_string())
