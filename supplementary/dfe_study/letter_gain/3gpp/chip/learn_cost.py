"""python learn_cost.py -> learn_cost.csv: cycles saved by the selector on the CV32E40P after paying for its own training on the same chip. NB-IoT, one copy.
Paid by the chip: receive() of every block; for each labelled block all five decodings and all four joint attempts (the CRC then says which were right, no known data needed); all training steps (1024 blocks each, six classifiers, software floating point, learn_parts.csv); the threshold search. Left out for both selectors: random numbers, scaling and sorting. Memory for the training blocks is not counted either.
For each number N of received blocks the amount of training with the least cycles + 60 million x lost blocks (the price of the final test) is taken, among those that lose at most 0.5 points (the limit of the protocol); "strict": least cycles among those that lose at most 0.3 points, where noise around the limit decides more. Chosen on the same blocks it is measured on."""
import numpy as np, pandas as pd; from pathlib import Path; HD = Path(__file__).resolve().parent; NI = (8, 8, 6, 13, 13, 11); JUDGED = 15
r = pd.read_csv(HD / 'learn.csv').groupby(['units', 'budget', 'steps'])[['threshold_runs', 'lost', 'saved', 'Mcycles_full', 'Mcycles']].mean().reset_index(); P = pd.read_csv(HD / 'learn_parts.csv'); follow = P[P.units == -1].cycles_per_block.iloc[0]; C = {h: pd.read_csv(HD / f"rx_parts-O3_{'network' if h else 'linear'}.csv").cycles.to_numpy() for h in (0, 16)}
def train(q):
    c = C[int(q.units)]; p = P[P.units == q.units].set_index('inputs'); label = c[0] + c[1] + 5 * (c[3] + c[4] + c[5]) + 4 * (c[6] + c[7]); step = sum(1024 * p.cycles_per_block[n] + p.cycles_per_update[n] for n in NI); thr = q.budget / 6 * (JUDGED * c[2] + q.threshold_runs * follow); return pd.Series(dict(label=label * q.budget / 1e6, steps_=step * q.steps / 1e6, thresholds=thr / 1e6))
r = pd.concat([r, r.apply(train, axis=1)], axis=1); r['training'] = r.label + r.steps_ + r.thresholds; r['pays_after'] = (r.training - r.budget * r.Mcycles) / (r.Mcycles_full - r.Mcycles); r['pays_after'] = r[['pays_after', 'budget']].max(axis=1); out = []
for rule, lim, price in (('main', .005, 60), ('strict', .003, 0)):
    g = r[r.lost <= lim]
    for N in (1e4, 3e4, 1e5, 3e5, 1e6, 3e6, 1e7, 3e7, 1e8, 3e8, 1e9):
        two = {}
        for h in (16, 0):
            q = g[(g.units == h) & (g.budget <= N)]; w = q.training + (N - q.budget) * q.Mcycles; full = N * r.Mcycles_full.iloc[0]; t = w + price * q.lost * (N - q.budget)
            if len(q) and t.min() < full: i = t.idxmin(); b = q.loc[i]; two[h] = t[i]; out.append(dict(rule=rule, blocks=N, units=h, net_saved=1 - w[i] / full, saved_when_trained=b.saved, lost=b.lost, training_blocks=b.budget, steps=b.steps, training_Mcycles=b.training))
            else: two[h] = full; out.append(dict(rule=rule, blocks=N, units=h, net_saved=0, lost=0))                                  # training costs more than it saves: do not train
        out[-2]['cost_vs_linear'] = two[16] / two[0]
o = pd.DataFrame(out); o.to_csv(HD / 'learn_cost.csv', index=False, float_format='%.6g'); r.to_csv(HD / 'learn_ledger.csv', index=False, float_format='%.6g')
if __name__ == '__main__': pd.set_option('display.width', 250); print(o.round(4).to_string())
