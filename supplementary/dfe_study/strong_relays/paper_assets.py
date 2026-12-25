r"""Tables, macros and the figure of the strong-relay study in the IEEE paper, from committed results only.

Usage: python supplementary/dfe_study/strong_relays/paper_assets.py   (from anywhere)
Writes into paper/ieee/figures/:
  strong_values.tex     macros \sr... used in main.tex and supplementary.tex
  strong_uncoded.tex    rows of the main paper's table of uncoded receivers
  strong_coded.tex      rows of the main paper's table of coded relays
  strong_families.tex   rows of the supplement's table per channel family
  strong_contrasts.tex  rows of the supplement's table of paired comparisons
  strong_cost.tex       rows of the supplement's cost table
  strong_relays.pdf     supplement figure
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                # noqa: E402
import numpy as np                             # noqa: E402
import pandas as pd                            # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "m2_strong_relays" / "results"
CNT = HERE / "m2_strong_relays" / "counts"
OUT = HERE.parents[2] / "paper" / "ieee" / "figures"
S = pd.read_csv(RES / "summary.csv")
C = pd.read_csv(RES / "contrasts.csv")
F = pd.read_csv(RES / "per_family.csv")
K = pd.read_csv(RES / "cost.csv")
NAME = {"L": "Linear DFE", "V": "Volterra DFE", "N": "Learned DFE", "W": "ViterbiNet", "T": "Trellis, learned table"}
mac = []


def m(name, value):
    mac.append(f"\\newcommand{{\\sr{name}}}{{{value}}}")


def val(mode, snr, metric, system):
    r = S[(S["mode"] == mode) & (S.snr == snr) & (S.metric == metric) & (S.system == system)]
    assert len(r) == 1
    return float(r.value.iloc[0])


def con(mode, snr, metric, p, r):
    q = C[(C["mode"] == mode) & (C.snr == snr) & (C.metric == metric) & (C.policy == p) & (C.reference == r)]
    assert len(q) == 1
    return q.iloc[0]


def num(x, d):
    s = f"{x:.{d}f}"
    return "$-$" + s[1:] if s.startswith("-") and float(s) != 0 else s.lstrip("-")


def iv(r, a, b, d, k=1):
    return f"[{num(k * r[a], d)}, {num(k * r[b], d)}]"


# ------------------------------------------------------------- the summary must agree with the raw counts
for snr in (5, 10, 15):
    z = np.load(CNT / f"uncoded_test_snr{snr}.npz")
    for i, k in enumerate(z["receivers"]):
        assert abs(z["dest"][:, :, i].mean() / 2000 - val("uncoded", snr, "dest_ber", k)) < 1e-12
for snr in range(3, 8):
    z = np.load(CNT / f"coded_test_snr{snr}.npz")
    for i, k in enumerate(z["systems"]):
        assert abs((z["dest"][:, :, i] > 0).mean() - val("coded", snr, "block_failures", k)) < 1e-12

# ------------------------------------------------------------- uncoded
rows = []
c7 = K[K.L == 7].drop_duplicates("name").set_index("name")
KN = {"L": "linear DFE", "V": "Volterra DFE", "N": "compact network", "W": "ViterbiNet, frozen", "T": "trellis, learned table"}
for k in "LVNWT":
    b = [val("uncoded", s, "dest_ber", k) for s in (5, 10, 15)]
    st = f"{int(c7.loc[KN[k], 'stored_numbers']):,}".replace(",", "{,}")
    e = [f"{b[0]:.4f}", f"{b[1]:.4f}", f"{1e3 * b[2]:.3f}"]
    if k == "T":
        e = [f"\\textbf{{{x}}}" for x in e]
    rows.append(f"{NAME[k]} & " + " & ".join(e) + f" & {st}\\\\")
(OUT / "strong_uncoded.tex").write_text("\n".join(rows) + "\n")
for nm, p, r in (("VN", "V", "N"), ("WN", "W", "N"), ("WT", "W", "T"), ("NL", "N", "L"), ("TN", "T", "N")):
    q = con("uncoded", 10, "dest_ber", p, r)
    m(nm, f"{abs(100 * q.relative):.1f}")
    m(nm + "CI", iv(q, "rel_lo", "rel_hi", 1, 100))
z = {s: np.load(CNT / f"uncoded_test_snr{s}.npz") for s in (5, 10, 15)}
tot = {s: z[s]["dest"].astype(int).sum(1) for s in z}
R = list(z[10]["receivers"])
wins = {s: {(a, b): int((tot[s][:, R.index(a)] < tot[s][:, R.index(b)]).sum()) for a in "LVNTW" for b in "LVNTW" if a != b} for s in z}
assert all(wins[s]["W", "N"] == 12 and wins[s]["T", "N"] == 12 for s in wins)
assert wins[5]["N", "V"] == wins[10]["N", "V"] == 12 and wins[15]["N", "V"] == 10
assert (wins[5]["T", "W"], wins[10]["T", "W"], wins[15]["T", "W"]) == (12, 10, 6)

# ------------------------------------------------------------- coded
SYS = (("N_hard/T3", "Learned DFE", "forward symbols"), ("T_hard/T3", "Trellis, table", "forward symbols"),
       ("N_dec/T3", "Learned DFE", "decode"), ("T_dec/T3", "Trellis, table", "decode"),
       ("T3_dec/T3", "Trellis, table", "decode, iterate"), ("perfect/T3", "Error-free relay", "--"))


def pct(x):
    return "0" if x == 0 else f"{100 * x:.1f}" if x < .9995 else "100"


rows = []
for k, a, b in SYS:
    rows.append(f"{a} & {b} & " + " & ".join(pct(val("coded", s, "block_failures", k)) for s in (4, 5, 6, 7)) + "\\\\")
(OUT / "strong_coded.tex").write_text("\n".join(rows) + "\n")
for nm, k in (("NH", "N_hard/T3"), ("ND", "N_dec/T3"), ("TD", "T_dec/T3"), ("TI", "T3_dec/T3"), ("PF", "perfect/T3"),
              ("NN", "N_dec/N"), ("LL", "L_dec/L"), ("WD", "W_dec/T3")):
    m("Fail" + nm, pct(val("coded", 5, "block_failures", k)))
q = con("coded", 5, "info_ber", "T_dec/T3", "N_hard/T3")
m("CodedNew", f"{q.value:.5f}"); m("CodedOld", f"{q.reference_value:.3f}")
q = con("coded", 5, "block_failures", "N_dec/N", "L_dec/L")
m("BothDiff", num(100 * q.absolute, 1)); m("BothDiffCI", iv(q, "abs_lo", "abs_hi", 1, 100))
for s in (3, 7):
    q = con("coded", s, "block_failures", "N_dec/N", "L_dec/L")
    assert q.abs_lo < 0 < q.abs_hi
for s in (4, 5, 6):
    assert con("coded", s, "block_failures", "N_dec/N", "L_dec/L").abs_hi < 0

# ------------------------------------------------------------- supplement tables
rows = []
u = F[(F["mode"] == "uncoded") & (F.metric == "dest_ber") & (F.snr == 10)]
g = F[(F["mode"] == "coded") & (F.metric == "block_failures") & (F.snr == 5)].set_index("family")
TN = {"0": "static", "1000": "1000", "50": "50", "2": "2"}
for i, r in enumerate(u.itertuples()):
    L, T = r.family[1:].split("_T")
    a = {k: getattr(r, k) for k in "LVNWT"}
    lo = min(a.values())
    e = [f"\\textbf{{{1e3 * v:.1f}}}" if round(1e3 * v, 1) == round(1e3 * lo, 1) else f"{1e3 * v:.1f}" for v in a.values()]
    d = [pct(g.loc[r.family, k]) for k in ("N_dec/T3", "T_dec/T3", "T3_dec/T3")]
    rows.append(("\\midrule\n" if i and i % 4 == 0 else "") + f"{L} & {TN[T]} & " + " & ".join(e + d) + "\\\\")
(OUT / "strong_families.tex").write_text("\n".join(rows) + "\n")

LAB = {"N_hard/T3": "learned, forward", "N_dec/T3": "learned, decode", "T_dec/T3": "trellis, decode", "T3_dec/T3": "trellis, iterate",
       "W_dec/T3": "ViterbiNet, decode", "N_dec/N": "learned at both nodes", "L_dec/L": "linear at both nodes", "T_hard/T3": "trellis, forward"}
rows = []
for s, p, r in ((10, "V", "N"), (10, "W", "N"), (10, "N", "L"), (5, "W", "T"), (10, "W", "T"), (15, "W", "T")):
    q = con("uncoded", s, "dest_ber", p, r)
    star = "$^\\ast$" if q.status != "exploratory" else ""
    d = 3 if s == 15 else 2
    rows.append(f"{NAME[p]} $-$ {NAME[r].replace('Trellis, learned table', 'trellis').replace('Learned', 'learned').replace('Linear', 'linear')}{star} & {s} & {num(1e3 * q.absolute, d)} & "
                f"{iv(q, 'abs_lo', 'abs_hi', d, 1e3)} & {num(100 * q.relative, 1)}\\%\\\\")
rows.append("\\midrule\\multicolumn{5}{@{}l}{Coded, information BER ($\\times10^{-3}$)}\\\\")
q = con("coded", 5, "info_ber", "T_dec/T3", "N_hard/T3")
rows.append(f"Trellis, decode $-$ learned, forward$^\\ast$ & 5 & {num(1e3 * q.absolute, 1)} & {iv(q, 'abs_lo', 'abs_hi', 1, 1e3)} & {num(100 * q.relative, 1)}\\%\\\\")
rows.append("\\midrule\\multicolumn{5}{@{}l}{Coded, failed blocks (percentage points)}\\\\")
for p, r in (("N_dec/T3", "N_hard/T3"), ("T_dec/T3", "N_dec/T3"), ("W_dec/T3", "T_dec/T3"), ("T3_dec/T3", "T_dec/T3"), ("T3_dec/T3", "perfect/T3"), ("N_dec/N", "L_dec/L")):
    q = con("coded", 5, "block_failures", p, r)
    a = LAB[p][0].upper() + LAB[p][1:]
    rows.append(f"{a} $-$ {LAB.get(r, 'error-free relay')} & 5 & {num(100 * q.absolute, 1)} & {iv(q, 'abs_lo', 'abs_hi', 1, 100)} & \\\\")
(OUT / "strong_contrasts.tex").write_text("\n".join(rows) + "\n")

rows = []
for nm, lab in (("linear DFE", "Linear DFE"), ("Volterra DFE", "Volterra DFE"), ("compact network", "Learned DFE"), ("trellis, learned table", "Trellis, learned table"),
                ("ViterbiNet, frozen", "ViterbiNet, frozen"), ("ViterbiNet, trained online", "ViterbiNet, trained online"),
                ("relay decoding, one pass (equalizer BCJR + decoder)", "Relay decoding, one pass"), ("relay decoding, four passes", "Relay decoding, four passes")):
    q = K[K.name == nm].set_index("L")
    st = [f"{int(q.loc[L, 'stored_numbers']):,}".replace(",", "{,}") if pd.notna(q.loc[L, "stored_numbers"]) else "--" for L in (3, 5, 7)]
    rows.append(f"{lab} & " + " & ".join(st + [f"{q.loc[L, 'ms_per_frame']:.1f}" if q.loc[L, "ms_per_frame"] < 50 else f"{q.loc[L, 'ms_per_frame']:.0f}" for L in (3, 5, 7)]) + "\\\\")
(OUT / "strong_cost.tex").write_text("\n".join(rows) + "\n")
m("TimeN", f"{c7.loc['compact network', 'ms_per_frame']:.1f}"); m("TimeT", f"{c7.loc['trellis, learned table', 'ms_per_frame']:.1f}")
online = [pd.read_csv(RES / f"receiver_training_snr{s}.csv") for s in (5, 10, 15)]
m("Frozen", " ".join(["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"][int((online[1].lr_W == 0).sum())].split()))

# ------------------------------------------------------------- figure
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
TEAL, ORANGE, GREY, BLUE, PLUM = "#006c78", "#bc4305", "#8a8a8a", "#3b6fb6", "#7b3f8c"
fig, ax = plt.subplots(1, 2, figsize=(7.05, 2.9), layout="constrained")
for k, col, mk, ls in (("L", GREY, "v", "-"), ("V", BLUE, "s", "-"), ("N", ORANGE, "o", "-"), ("W", PLUM, "D", "-"), ("T", TEAL, "^", "-")):
    x = [5, 10, 15]
    ax[0].semilogy(x, [val("uncoded", s, "dest_ber", k) for s in x], color=col, marker=mk, ls=ls, lw=1.2, ms=4.5, label=NAME[k])
ax[0].set_xticks([5, 10, 15]); ax[0].set_ylabel("Destination BER"); ax[0].set_title("(a) Same receiver at both nodes, uncoded", fontsize=8.5)
for k, lab, col, mk, ls in (("N_hard/T3", "Learned DFE, forward symbols", ORANGE, "o", ":"), ("T_hard/T3", "Trellis, forward symbols", TEAL, "^", ":"),
                            ("N_dec/T3", "Learned DFE, decode", ORANGE, "o", "--"), ("T_dec/T3", "Trellis, decode", TEAL, "^", "--"),
                            ("T3_dec/T3", "Trellis, decode and iterate", TEAL, "^", "-"), ("perfect/T3", "Error-free relay", "#222222", "x", "-")):
    d = [(s, val("coded", s, "block_failures", k)) for s in range(3, 8)]
    d = [(s, 100 * v) for s, v in d if v > 0]
    ax[1].semilogy(*zip(*d), color=col, marker=mk, ls=ls, lw=1.2, ms=4.5, label=lab)
ax[1].set_xticks(range(3, 8)); ax[1].set_ylim(.00012, 170); ax[1].set_ylabel("Blocks with errors (%)"); ax[1].set_title("(b) Coded link, same destination", fontsize=8.5)
ax[1].set_yticks([.01, .1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
for a in ax:
    a.grid(axis="y", alpha=.25); a.set_xlabel("SNR per hop (dB)"); a.legend(frameon=False, fontsize=7, loc="lower left")
fig.savefig(OUT / "strong_relays.pdf", metadata={"CreationDate": None})
plt.close(fig)
(OUT / "strong_values.tex").write_text("% generated by supplementary/dfe_study/strong_relays/paper_assets.py\n" + "\n".join(mac) + "\n")
print("\n".join(mac))
