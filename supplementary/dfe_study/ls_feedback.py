"""Fitted feedback of the Study D LS DFE, for the reading of Proposition 1 in the IEEE paper.

Proposition 1 says the ML one-sample decision subtracts the correlations E[z_k s_{k-l}] from z_k:
damped feedback, (0.242, 0.172) for the midpoint taps against the physical (0.427, 0.299). This
script records what the LS-trained DFE of Study D actually fits. It retrains the classical models of
RelayNet_Composite_DFE.train for the three Study D seeds (11, 22, 33), unchanged and deterministic
(least squares on the same family data), and writes the 13 coefficients of 'Coherent-DFE-LS'.

The DFE decides sign(w_c . z_window + w_f1 s_{k-1} + w_f2 s_{k-2}). Dividing by the weight w_5 of
the current sample z_k gives its feedback as thresholds on z_k, in the units of Proposition 1:
t_l = -w_f,l / w_5. No test data is used. Output: ls_feedback.csv, next to this script.

Run from this directory:  python ls_feedback.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

import RelayNet_Composite_DFE as m

SEEDS = [11, 22, 33]  # Study D training runs (RelayNet_Composite_DFE.SEEDS)
assert SEEDS == list(m.SEEDS)

rows = []
for seed in SEEDS:
    w = m.train(seed, classical_only=True)['Coherent-DFE-LS']
    assert w.shape == (13,)
    row = dict(seed=seed, w_current=float(w[5]), w_fb1=float(w[11]), w_fb2=float(w[12]),
               threshold_1=float(-w[11] / w[5]), threshold_2=float(-w[12] / w[5]))
    for j in range(11):
        row[f'w_z{j - 5:+d}'] = float(w[j])
    rows.append(row)

out = Path(__file__).with_name('ls_feedback.csv')
pd.DataFrame(rows).to_csv(out, index=False)
d = pd.DataFrame(rows)
print(d[['seed', 'threshold_1', 'threshold_2']].round(4).to_string(index=False))
print(f'wrote {out.name}')
