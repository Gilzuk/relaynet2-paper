# Decision-feedback study

These experiments compare decision-feedback equalizers (DFE-LMS, DFE-LS, warm-start and blind DFEs,
and a fixed model-based nonlinear DFE) with the learned relay of the thesis on the thesis channel
models. They are independent implementations: no thesis code or checkpoint is imported. They back
Sections IV, VI and VII of the article and the matching supplementary sections. The folders
`transfer/`, `transfer200/`, `streaming/` and `strong_relays/` hold the later experiments and have their own READMEs.

All scripts write beside themselves. Running them overwrites the archived CSVs and figures, so work
in a copy and compare with `git diff`.

## Run order

| # | Command | Writes | Notes |
|---|---|---|---|
| 1 | `python RelayNet_DFE_simulation.py` | `RelayNet_DFE_results.csv`, `RelayNet_DFE_summary.csv` | fixed ISI [1, .7, .5]/‖h‖, seeds 11/22/33, SNR 0–16 dB |
| 2 | `python RelayNet_Composite_DFE.py` | `RelayNet_Composite_DFE_raw.csv`, `RelayNet_Composite_DFE_summary.csv` | composite channel, 10 dB per hop, 50 blocks × 20k bits |
| 3 | `python composite_paired.py` | `RelayNet_Composite_DFE_paired.csv` | per-block BER averaged over the three seeds, paired t interval over 50 blocks |
| 4 | `python RelayNet_DFE_NoTraining.py` | `RelayNet_DFE_NoTraining.csv` | imports step 2's module; nominal fixed-tap DFEs |
| 5 | `python RelayNet_DFE_Robustness.py` | `RelayNet_Robustness_{raw,summary,paired}.csv` | seeds 101/202/303; SNR, saturation, taps and uncertainty sweeps |
| 6 | `python RelayNet_DFE_Nonlinear_Control.py` | appends nonlinear-DFE rows to step 5's CSVs | must run after step 5 |
| 7 | `python validate_damped_dfe.py` | `validation_damped_dfe_{composite,sweep}.csv`, `validation_damped_dfe_summary.{json,md}` | fresh-draw validation of the damped DFE; about 2 minutes on 4 cores |
| 8 | `python dfe_low_snr.py` | `dfe_low_snr_{composite,isi}.csv`, `dfe_low_snr_summary.{json,md}` | 0 dB and 5 dB per hop on new seeds; self-check first; about 10 minutes |
| 9 | `python review_checks.py` | `review_checks_part_{r,s}.csv`, `review_checks_summary.{json,md}` | relay BER, analytic DFE, PC-MLP, oracles and fixed effective SNR |
| 10 | `python review_checks_2.py` | `review_checks_2_part_{e,t,g}.csv`, `review_checks_2_summary.{json,md}` | 20 training seeds, equivalence tests, ablation, saturation tail and unseen families; imports step 9 |
| 11 | `python ls_feedback.py` | `ls_feedback.csv` | the 13 LS DFE coefficients of step 2's training for seeds 11/22/33, with the feedback expressed as thresholds on $z_k$; uses no test data |
| 12 | `python make_paper_assets.py` | `paper/` (figures, tables, `values.tex`, `paper_values.tex`) | reads the archived outputs of steps 1–8; imports helper functions from `make_validation_note_assets.py` |
| 13 | `python make_review_assets.py` | `paper/review_values.tex`, `paper/tab_review_composite.tex`, `paper/tab_review_saturation.tex`, `paper/fig_review_relay.pdf` | reads steps 7, 9 and 11 |
| 14 | `python make_review2_assets.py` | `paper/review2_values.tex`, `paper/tab_review2_*.tex`, `paper/fig_review2_*.pdf` | reads step 10 |

Steps 12–14 read only archived outputs, so they regenerate the article's tables, figures and
in-text numbers without rerunning a simulation. `paper/` also holds a few outputs of these scripts
that the article does not include.

Steps 1, 2 and 5 also write diagnostic plots, and step 5 model checkpoints; the article uses neither, and `.gitignore` excludes them.

Requirements: Python 3 with NumPy, SciPy, Numba, pandas, Matplotlib and PyTorch (CPU). On 4 CPU
cores each of steps 1–6 takes under a minute.

## Independent rerun

Steps 1–6 were rerun in a clean directory with Python 3.13, NumPy 2.5.3, SciPy 1.18.1, Numba
0.68.1, PyTorch 2.15.0+cpu, pandas 3.0.5 and Matplotlib 3.11.2.

| Experiment | Outcome |
|---|---|
| Fixed ISI (step 1) | Byte-identical results and summary CSVs. |
| Composite (step 2) | Summary identical except *MLP-differential hard*: 0.0909763 archived against 0.0909759 rerun, one bit out of 2,968,500 (seed 11, block 12). The raw CSV lists the blind-DFE rows in a different order with identical values. |
| Paired differences (step 3) | Identical from both the archived and the rerun raw CSV. |
| No-training DFE (step 4) | Byte-identical. |
| Robustness and nonlinear control (steps 5–6) | Of 13,700 raw rows, 7 differ, each by exactly one bit error, all in *MLP frozen* rows. The largest relative change in any summary BER is 0.0008%. Every DFE and nonlinear-DFE row is identical. |

The single-bit MLP differences are consistent with floating-point nondeterminism of PyTorch training
across machines. The archived CSVs are the original outputs, not the rerun.

## Fresh-draw validation of the damped DFE

The damped feedback ratios (0.3, 0.2) were chosen on the composite test blocks. `validate_damped_dfe.py`
tests the frozen coefficients on channel realizations no earlier script had drawn; its hypotheses,
seeds and decision rules were fixed before the run, and it first reproduces every archived DFE and
MLP row on the original seeds. Part A uses 1000 composite blocks (seeds 7,000,000–7,000,999, 10 dB per
hop); Part B repeats all 21 robustness settings with 200 blocks each (seeds 8,000,000–8,000,199).
Full tables are in `validation_damped_dfe_summary.md`.

## Low-SNR check

`dfe_low_snr.py` repeats the pilot-free comparisons at 0 dB and 5 dB per hop on new seeds. Its
comparisons, seeds and decision rule were fixed before any new block was drawn, and its self-check
first reproduces every archived 10 dB composite row and every 0 dB fixed-ISI row. Results are in
`dfe_low_snr_summary.md`.

## Scope

Everything here is one channel family: real positive taps, block-constant phase and a p = 1 Rapp
law, with a compensated Rayleigh second hop. Complexity figures are analytical multiplication
counts, not hardware measurements.
