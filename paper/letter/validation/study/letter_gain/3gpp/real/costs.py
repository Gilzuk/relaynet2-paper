"""Clock cycles of the parts, receivers with offset correction (chip.py parts). One RedCap judgement and its features as in ../redcap/rc_test.py (both rounded up)."""
import csv; from pathlib import Path; import numpy as np; HM = Path(__file__).resolve().parent
def cost(w, H):
    r = list(csv.DictReader(open(HM / f'parts_{w}.csv'))); return np.array([float(q['network' if H else 'linear']) for q in r]) if w == 'nb' else [*(float(q['cycles']) for q in r), 1180 if H else 60, 20000]

