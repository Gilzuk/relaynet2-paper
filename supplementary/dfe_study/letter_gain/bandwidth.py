"""How much the measured robot channels (DICHASUS CA02, 200 points, 50 MHz in 1024 tones; ../transfer200/FIELD.md) vary inside the bandwidth of IoT standards: strongest minus weakest tone, dB, over windows along the band. -> bandwidth.csv"""
import numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).parent; H = np.load(HERE.parent / 'transfer200/ca02_subset.npz')['csi']; df = 50e6 / 1024; rows = []
for name, bw in (('NB-IoT', .18), ('EC-GSM-IoT', .2), ('LTE-M', 1.08), ('eRedCap', 5.), ('10 MHz', 10.), ('RedCap', 20.)):
    n = max(2, round(bw * 1e6 / df) + 1); r = [10 * np.log10(p.max() / p.min()) for h in H for s in range(100, 900 - n, max(1, (800 - n) // 12)) for p in [abs(h[s:s + n]) ** 2]]
    rows.append(dict(name=name, mhz=bw, tones=n, median_db=np.median(r), q95_db=np.quantile(r, .95)))
d = pd.DataFrame(rows); d.to_csv(HERE / 'bandwidth.csv', index=False, float_format='%.4g'); print(d)
