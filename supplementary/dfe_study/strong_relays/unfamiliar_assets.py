r"""Tables, macros and the figure of the unfamiliar-channel test in the IEEE paper, from committed results only.

Usage: python supplementary/dfe_study/strong_relays/unfamiliar_assets.py   (from anywhere)
Writes into paper/ieee/figures/:
  unfamiliar_values.tex     macros \uf... used in main.tex and supplementary.tex
  unfamiliar_contrasts.tex  rows of the supplement's table of paired comparisons
  unfamiliar_ber.tex        rows of the supplement's table per channel type
  unfamiliar.pdf            supplement figure (copy of the study's figure)
"""
from pathlib import Path
import json
import shutil

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
M3 = HERE / "m3_unfamiliar"
OUT = HERE.parents[2] / "paper" / "ieee" / "figures"
S = pd.read_csv(M3 / "results" / "summary.csv")
C = pd.read_csv(M3 / "results" / "contrasts.csv")
V = json.loads((M3 / "results" / "verdict.json").read_text())
POOL = "unfamiliar, 10 and 25 pilots"

# the table values are recounted from the raw error counts
for snr in (10, 15):
    z = np.load(M3 / "counts" / f"test_snr{snr}.npz")
    e, cells, pil, rx = z["errors"].astype(float), list(z["cells"]), list(z["pilots"]), list(z["receivers"])
    for r in S[(S.snr == snr) & (S.window == "frame")].itertuples():
        x = e[cells.index(r.cell), pil.index(r.pilots), :r.blocks, 1, rx.index(r.receiver), 0].mean() / 2000
        assert abs(x - r.destination_ber) < 1e-12


def con(p, r, snr=10, group=POOL, window="frame"):
    q = C[(C.snr == snr) & (C.window == window) & (C.group == group) & (C.policy == p) & (C.reference == r)]
    assert len(q) == 1, (p, r, snr, group)
    return q.iloc[0]


def ber(cell, P, r, snr=10):
    q = S[(S.snr == snr) & (S.window == "frame") & (S.cell == cell) & (S.pilots == P) & (S.receiver == r)]
    assert len(q) == 1
    return q.iloc[0].destination_ber


pct = lambda x: f"{100 * x:+.1f}".replace("-", "$-$").replace("+", "$+$")
ci = lambda q: f"[{100 * q.lo:.1f}, {100 * q.hi:.1f}]".replace("-", "$-$")
mac = []
m = lambda k, v: mac.append(r"\newcommand{\uf" + k + "}{" + v + "}")
a, b = con("rapp", "genie"), con("neural", "rapp")
assert V["decision"] == "stop" and a.status == b.status == "prespecified"
assert np.isclose(V["headroom"]["relative"], a.relative) and np.isclose(V["neural_vs_classical"]["relative"], b.relative)
m("Room", f"{100 * a.relative:.1f}"); m("RoomCI", ci(a)); m("Net", f"{100 * b.relative:.1f}"); m("NetCI", ci(b))
q = con("neural", "rapp", 15); m("NetHigh", f"{-100 * q.relative:.1f}"); m("NetHighCI", ci(q))
q = con("neural", "lmmse", 15); m("NetLin", f"{100 * q.relative:.1f}"); m("NetLinCI", ci(q))
q = con("neural", "rapp", group="otherlaw, 10 pilots"); assert q.hi < 0; m("LawTen", f"{-100 * q.relative:.1f}")
q = con("neural", "rapp", group="otherlaw, 25 pilots"); assert q.lo > 0; m("LawTwentyFive", f"{100 * q.relative:.1f}")
m("LawRoomTen", f"{100 * con('rapp', 'genie', group='otherlaw, 10 pilots').relative:.0f}")
m("LawRoomTwentyFive", f"{100 * con('rapp', 'genie', group='otherlaw, 25 pilots').relative:.0f}")
m("BayesBest", f"{-100 * min(con('mixture', 'rapp', group=f'{c}, {P} pilots').relative for c in ('familiar', 'covered') for P in (10, 25)):.1f}")
m("DfeTimes", f"{1 + con('N_broad', 'rapp').relative:.1f}"); m("VnTimes", f"{1 + con('W_broad', 'rapp').relative:.1f}")
m("StoredMore", f"{100 * con('T_broad', 'rapp').relative:.0f}")

NAME = {"rapp": "Rapp fit", "genie": "known channel", "neural": "Network", "lmmse": "linear estimate", "mixture": "Bayesian estimate", "T_broad": "Stored averages", "N_broad": "Learned DFE", "W_broad": "ViterbiNet"}
cap = lambda s: s[0].upper() + s[1:]
rows = []
for p, r in (("rapp", "genie"), ("neural", "rapp"), ("neural", "lmmse"), ("lmmse", "rapp"), ("mixture", "rapp"), ("T_broad", "rapp"), ("N_broad", "rapp"), ("W_broad", "rapp")):
    x, y = con(p, r), con(p, r, 15)
    star = "$^\\ast$" if x.status == "prespecified" else "$^\\dagger$" if x.status.startswith("added") else ""
    rows.append(f"{cap(NAME[p])} / {NAME[r]}{star} & {pct(x.relative)} & {ci(x)} & {pct(y.relative)} & {ci(y)}\\\\")
(OUT / "unfamiliar_contrasts.tex").write_text("\n".join(rows) + "\n")

CELL = {"familiar": "Familiar", "covered": "Broad set", "stronger": "Stronger distortion", "otherlaw": "Other amplifier law"}
COL = ("L_broad", "N_broad", "W_broad", "T_broad", "lmmse", "rapp", "mixture", "neural", "genie")
rows = []
for snr in (10, 15):
    if snr == 15:
        rows.append(r"\midrule")
    for c in CELL:
        for P in (10, 25):
            v = [1000 * ber(c, P, r, snr) for r in COL]
            lo = min(v[:-1])
            f = [f"{x:.1f}" if snr == 10 else f"{x:.2f}" for x in v]
            f = [r"\textbf{" + t + "}" if x == lo and i < len(v) - 1 else t for i, (t, x) in enumerate(zip(f, v))]
            rows.append(f"{snr if (c, P) == ('familiar', 10) else ''} & {CELL[c] if P == 10 else ''} & {P} & " + " & ".join(f) + r"\\")
(OUT / "unfamiliar_ber.tex").write_text("\n".join(rows) + "\n")
shutil.copyfile(M3 / "results" / "fig_unfamiliar.pdf", OUT / "unfamiliar.pdf")
(OUT / "unfamiliar_values.tex").write_text("% generated by supplementary/dfe_study/strong_relays/unfamiliar_assets.py\n" + "\n".join(mac) + "\n")
print("\n".join(mac))
