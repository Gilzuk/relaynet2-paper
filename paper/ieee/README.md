# Compact Neural Equalization and Decoding in Nonlinear Two-Hop Links

**Current IEEE manuscript** · [R4, IEEE TMLCN format](main.pdf) · 8 pages · 28 December 2026

[Supplement R4](supplementary.pdf) · 51 pages. Run `bash build.sh` in this directory with the supplied bibliographies.

The R1 and R2 snapshots (IEEE Open Journals format) are in relaynet2 at `6986d1b2`, under `paper/ieee/`. See the [experiment history](EXPERIMENTS.md) and [replication guide](REPRODUCE.md). This article is maintained separately from the thesis.

`main.tex` is an IEEE Transactions manuscript (IEEEtran, journal option, two columns) for TMLCN, built from
the M.Sc. thesis *Deep Learning Architectures for Two-Hop Relay Communication* and the later
decision-feedback study (`supplementary/dfe_study/`). `supplementary.tex` is its Supplementary
Material: the thesis-level detail the paper summarizes. `main.pdf` and
`supplementary.pdf` are the compiled documents.

## Saturation and training-seed analyses

Run `python paper/ieee/secondary.py` from the repository root with NumPy, SciPy, pandas and Matplotlib to regenerate the original secondary tables and saturation sweep. The source CSVs are the two review_checks_part files under supplementary/dfe_study at ee3b7554. Compile both documents as below. The generated tables and vector figures are included for builds without Python.

The fixed-effective-SNR figure uses the 200 existing blocks per setting. The paired difference in panel (b) is retrained MLP minus nonlinear DFE, opposite the sign of the last column in the original saturation table. The intervals describe variation across blocks conditional on fitted networks. The follow-up study is separate. Run python supplementary/dfe_study/make_review2_assets.py to regenerate its plots and tables from the archived CSVs and summary. The study comes from 529f4a20. In the merged version integer error totals identify a tie in block 267 at A=0.45. The corrected S2 sign test uses 843 of 999 non-tied blocks. The 20 PyTorch pairs include the initial three seeds. Keep them separate from the 20 NumPy transfer pairs.

## Structure, 28 December 2026

The article follows one line: the problem, the solution, what exists today, what is new, the background and the idea of the experiments, then the experiments, the choice of a receiver and the limits. Numbers start in the experiment sections. The full detail is in Supplementary Sections S32 to S40. Notes below that name older sections use the R3 numbers; [EXPERIMENTS.md](EXPERIMENTS.md) maps them to the new ones. See [FOCUSED.md](../../supplementary/dfe_study/transfer200/FOCUSED.md) for replication, including the per-SNR results and service targets.

## Where the numbers come from

- **Thesis results** are quoted from the thesis on **`origin/main`**, the authoritative branch for
  `thesis/chapters/**` (commit `d30bd82c`, 2026-10-17). The chapters on this feature branch date
  from 2026-09-03 and are out of date: main later corrected the AF normalization, the coded study
  (matched metric), the unknown-ISI table and penalties, the pilot and blind results, the MMSE
  table and the cost arithmetic. Nothing in `thesis/` or `results/` on this branch is modified.
- **Figures** in `figures/` are copied byte-for-byte from main's `results/` (git blobs as listed):

  | file | blob | last changed on main |
  |---|---|---|
  | `canonical_qpsk_rayleigh_ci.png` | `afbda30` | `6cedb148`, 2026-10-12 |
  | `e6_unknown_channel.pdf` | `11403d5` | `b7ca2e6f`, 2026-09-17 |
  | `e6_composite.pdf` | `2b21f45` | `b7ca2e6f`, 2026-09-17 |
  | `e6_partial_short_blocks_overhead.png` | `5fcb2e2` | `b7ca2e6f`, 2026-09-17 |
  | `e6_blind.png` | `9adc64f` | `b7ca2e6f`, 2026-09-17 |

  The branch's own `results/` copies of these figures differ from main's and are no longer on the
  `\graphicspath`.
- **Figures the talks added** are redrawn for the paper by `python paper/ieee/make_figures.py`
  (run from the repository root), which also writes `figures/figure_values.tex`, the numbers the
  paper quotes from them, as macros. It asserts each one against the value the decks and the
  thesis print, and reruns byte-identically.

  | file | talk slide | reads |
  |---|---|---|
  | `fig_chain.pdf` | V32 slide 6, seminar slide 11 | `supplementary/seminar/seminar_constellations.json` (one seeded realization; illustration, not BER data) |
  | `fig_levels.pdf` | V32 slides 20, 24-25 | nothing: the noiseless levels for the layer-2 and fixed-composite taps and the Rapp law |
  | `fig_pilot_sweep.pdf` | seminar slide 18, V32 slide 30 | `e6_unknown_channel_results/e6_partial_ported_results.npy` (thesis Fig. 6.5(a); same blob on main), all six budgets with 95% intervals |

  `fig_pilot_sweep.pdf` replaces the thesis's pilot-budget panel, which showed intervals at 5 and 10
  pilots only.
- **DFE results** are not typed in: the paper `\input`s `supplementary/dfe_study/paper/paper_values.tex`,
  `values.tex` and the generated `tab_*.tex`, and includes its `fig_*.pdf`, all written by
  `supplementary/dfe_study/make_paper_assets.py` from committed data. This is still the latest
  complete DFE run: main does not contain `supplementary/dfe_study`, and the
  `chatgpt/hybrid-dfe` branch adds only a partial import (`supplementary/hybrid_dfe_study/`) whose
  own status file says not to run or cite it.
- The DFE study re-implemented and retrained every detector, the MLP included, so its numbers are
  comparable with one another but not with the thesis tables. The paper keeps them apart as Study T
  (thesis) and Study D (re-implementation); the supplement still marks Study-D material with a dagger.

### The 16 dB MLP cell

The paper quotes the thesis value $1.20\times10^{-7}$ (36 errors in $3\times10^{8}$ bits, three
checkpoints at $10^{8}$ bits each) from
`e6_unknown_channel_results/codex_isi_fixed_budget_validation.json` on main. Main also holds two
larger fixed-budget runs of the same cell, `results/rare_event_fixed_budget_16db.json`
(443 errors in $3\times10^{9}$ bits, $1.48\times10^{-7}$) and its replicate
(428 errors, $1.43\times10^{-7}$). The thesis does not quote them, but main's provenance ledger
(`memory-bank/table_provenance.md`, `provenance_audit.py`) names them as the data for this cell.
All three runs agree within the thesis's descriptive across-checkpoint interval
($\pm2.37\times10^{-7}$), so no conclusion changes; the paper keeps the thesis value.

## Checking

`THESIS_REPO=../relaynet2 python paper/ieee/check_numbers.py [ref [file ...]]` (run from the
repository root; `THESIS_REPO` is a relaynet2 clone, default `../relaynet2`; `ref` defaults
to `origin/main`, the files to `main.tex` and `supplementary.tex`) reads the thesis chapters with
`git -C $THESIS_REPO show <ref>:thesis/chapters/*.tex` and the DFE values from the working tree, then lists every
number that does not appear verbatim in those sources. Against `d30bd82c` it reports, for
`main.tex`: `3.5` (`\tabcolsep`), `0.95` (table-footnote width), `0.325` (minipage width),
`1,0.5` (the midpoint taps $(1,0.5,0.35)$ of the ranges $\mathcal U[0.3,0.7]$ and
$\mathcal U[0.2,0.5]$) and `160,000` (Study D's composite training set, 53,334 + 53,333 + 53,333
samples per seed in `RelayNet_Composite_DFE.py`, `review_checks.py`); for `supplementary.tex`:
`0.95` and `1.05` (widths).

Since the second merge (2026-12-18) the script also reads `transfer200/*.tex` and the summary
CSVs of `transfer200/`. Against `d30bd82c` it then leaves 34 numbers of `main.tex` unmatched, all
checked by hand: percentages and dB values that the CSVs hold at higher precision (`18.8`, `22.9`,
`8.4`, `22.89`, `8.34`, `8.37`, `72.63`, `2.29`, `9.12`, `8.88`, `22.73`, `22.7`, `35.8` from
`summary.csv`, `gain_decomposition.csv`, `snr_savings.csv`, `cascade_summary.csv` and
`viterbi_summary.csv`); the profile means `0.12421` and `0.15792` (means over the eight profiles of
`mobile_summary.csv` at 10 dB for V4 at 70 Hz and Slice+P at 300 Hz); the CPU medians `21.3` and
`216.8` (`stress_timing.csv`); counts and seeds (`180`, `180,000`, `40,000`, `4101`, `4300`,
`11,22`, `1,024`, `160,000`); the widths and taps listed above; and the commit hashes (`446435`,
`74`, `3008`, `36209465`, `856`, `529`).

`python provenance_audit.py` passes on this branch.

## Build

```bash
cd paper/ieee
pdflatex supplementary && pdflatex main && bibtex main && bibtex supplementary
pdflatex main && pdflatex supplementary && pdflatex main && pdflatex supplementary
```

R1 and R2 used IEEEoj.cls (2020-06-19 v1.0) from the IEEE Open Journals template for both documents. R3 uses IEEEtran.cls from TeX Live (journal option) for both. `refs.bib` is main's
`thesis/chapters/references.bib`, unchanged, followed by the entries added for this version
(the thesis itself, the repository, the DFE manuscript, Belfiore-Park, Qureshi, Rapp, Adam,
Widrow-Hoff), and for the review revision Meta-ViterbiNet, the Bayesian DFE (Chen, Mulgrew and
McLaughlin), the neural DFE of Siu, Gibson and Cowan, model-based deep learning (Shlezinger et al.),
model-driven deep learning (He et al.) and Benedetto-Biglieri on nonlinear equalization.

## Open points for the authors

- Verify the acknowledgment and AI disclosure before submission.
- Still open after the six channel shifts: unequal per-hop
  SNR, a ViterbiNet baseline and hardware evaluation of the coded receiver. The hybrid-DFE archive on
  `chatgpt/hybrid-dfe` is incomplete and was not used.
- No e-mail addresses are given.
- The DFE manuscript is cited as unpublished; replace it once it has a public version.


## Independent training draws and channel shifts

The reference transfer study uses 200 NumPy training pairs crossed with 200 test blocks at four SNRs. See ../../supplementary/dfe_study/transfer200/README.md for the expanded study. The original 20 pairs are retained for the separate mobility and tracking experiments.

The dynamics experiments use the transfer directory's dynamics.pdf and memory_rows.tex and mobility_rows.tex. See the transfer README for the two simulation protocols and the numerical checks.

The supplement reports the paired continuous phase experiment and the separate matched mobility fits. The scripts and weights live in supplementary/dfe_study/transfer. Run tracking_report.py in that directory to regenerate phase_tracking.pdf and the table rows.

## Focused decision-feedback revision

Study D2 is the NumPy replication. The main article compares matched feedback inputs, states a conditional saturation penalty bound and shows the reference BER bounds. The supplement covers pilot sweeps, mobility, held-out profiles, the evidence summary, crossed bootstrap checks and the genie derivation. See ../../supplementary/dfe_study/transfer200/README.md for raw count formats and instructions. The original four-point transfer grid and enlarged reference sweep have different block budgets at 20 dB.

## Second review (2026-12-16, second round)

(History. The focused rewrite of 2026-12-17 later dropped Corollary 1 and moved the ablation, tests
and tail tables to the supplement; the experiments below are unchanged.)

The second review asked for four experiments (10-20 training seeds, 1,000 new blocks under strong
saturation, unseen channel families, an ablation) and a list of wording fixes. The experiments are
`supplementary/dfe_study/review_checks_2.py` (protocol and self-check committed in `58f57a51`
before any new block was drawn; results in `856bcc5a`), whose outputs `make_review2_assets.py`
turns into `review2_values.tex` (macros `\rb...`), `tab_review2_{tests,ablation,tail,ood}.tex`
and `fig_review2_{seeds,tail}.pdf`. Fifteen pre-specified tests, Holm-corrected; all new blocks.

- **Seeds (E1).** Over 20 seeds PC-MLP + feedback is below its paired LS DFE by -0.00261
  [-0.00350, -0.00171]; 17 seeds resolved lower, 2 unresolved (66, 209), 1 resolved higher (154).
  The earlier sentence "one of [three networks] is no better than the LS DFE" compared one network
  with the LS DFE's three-seed mean; paired by seed all three are better. It is replaced.
- **Equivalence (E2, E3; TOST, delta = 5e-4).** Analytic and fixed DFE: equivalent. PC-MLP +
  feedback and the exact-tap nonlinear DFE: not shown, because the 20-seed learned receiver is lower
  by 0.00043 [-0.00060, -0.00026]; the paper no longer says "matches" or "level with".
- **Ablation.** Phase compensation gives 92% of the MLP-IQ -> PC-MLP gain; the symbol target with
  differential decoding and the removal of the biases raise the BER slightly.
- **Tail (S1-S4).** At A = 0.45 and fixed effective SNR the retrained MLP has the lower mean,
  CVaR10 and outage, while the nonlinear DFE is lower in 843 of 1000 blocks; the mean advantage is
  smaller than on the first 200 blocks.
- **Unseen families (G1-G4).** No detector is robust; orderings reverse in G2 (negative tap) and,
  for the fixed DFE against MLP-IQ, in G4 (A = 0.8).

Text fixes: abstract adapted from the reviewer's draft, five index terms, $u_k$ as the full
amplifier input and $P_A=\mathbb E g_A(u_k)^2$, Proposition 1's assumptions stated, Corollary 1
(Walsh-Hadamard expansion; the cubic coefficient for four taps is computed in
`make_review2_assets.py`), LS fitted by least squares rather than Adam, previously used versus new
blocks, "= MLSE" removed from Fig. 5, absolute BERs in Table VIII, the equal-SNR exception, the
outlook and the data-availability commits. The novelty check of Proposition 1 was a literature
search that found no statement of it; the paper says so without claiming priority for the
expansion itself.

## Second merge with `chatgpt/ieee-saturation-revision` (2026-12-18)

The other branch kept revising after the first merge (`6a51148b`) and produced the focused 14-page
manuscript with the 200-run Study D2 follow-ups (`8fbdef00` to `13b0bb41`). Merge `c3c259e5` takes
that branch's text, supplement and corrected `review_checks_2.py` (exact tie in block 267 at
A = 0.45: MLP lower in 156 blocks, 1 tie; S2 uses 843 of 999). The first merge's text, Corollary 1
included, is superseded. Every headline number of the new text was checked against the committed
CSVs before merging (Viterbi 35.8% and its interval, 0.24 dB [0.209, 0.265], 22.89% x 0.3645,
191/200, the genie bound, 22.73%). Follow-up commit, after an internal review of that version:

- Table X gains PC-MLP, PC-MLP + feedback and Study D2's four-state nonlinear Viterbi (11 real
  multiplications per symbol: one projection, eight squared residuals against branch amplitudes set
  once per block, one differential product; counted from `transfer200/nonlinear_viterbi.cpp`), and
  the "Trellis arithmetic" paragraph compares it with the learned DFE (171) and reports the CPU
  medians (21.3 against 216.8 ns per symbol; tracking Viterbi against the adaptive I/Q receiver,
  2.2 times slower at nine taps). The thesis's coded-study crossover (eq. 13, 6.70 taps) moved to
  Supplementary Section S4.
- Exploratory labels where `transfer200/README.md` already says so: the required-SNR
  interpolation, the extended sweep, Section VII-F (cascades, Viterbi, imperfect CSI) and the
  eight-profile mobility; two words in the abstract.
- Data availability lists the commits of every follow-up and says they hold scripts and results
  together. The unpublished manuscript reference (`ZukermanDFE2026`) is no longer cited.
- The 20 dB seven-digit estimates moved to Supplementary Section S12; `dB` and `Studies` no longer
  hyphenate; "damped" became "fixed" in Table VII; "compresses" became "shrinks"; Study D2's network
  is named as the learned DFE.
- Figures: DejaVu Sans throughout (Figs. 3 and 6 and the supplement's DFE-study figures were
  serif), the shared mapping blue = learned, orange = family-based, gray = exact-channel references
  in Fig. 4, and an amber RS2 in Fig. 11. All CSV and TeX outputs of the regenerated scripts were
  byte-identical; `provenance_audit.py` records each reviewed pair.
- Figs. 4 and 11 were first regenerated in Inter, the container's Matplotlib default, embedded as
  OpenType CFF; some PDF viewers garble that text (`pdffonts` reports "Mismatch between font type
  and embedded font file"). `secondary.py` and `mobile_report.py` now pin DejaVu Sans; no figure in
  either PDF uses Inter, and `pdffonts` reports no mismatch.
- `provenance_audit.py` has REGISTRY rows for every `transfer200` script and `transfer/heldout.py`;
  `check_numbers.py` reads the `transfer200` rows and CSVs.

Not done (author decisions): the framing of the Viterbi result in the introduction and
contributions, a citation and licence check for the IIoT measurement data, moving Section VII-G to
the supplement, and a responsibility sentence in the AI disclosure.

## Third merge with `chatgpt/ieee-saturation-revision` and the streaming trials (2026-12-19)

Merge `c24c566a` brings in the author's refocused IEEE OJ article (R1 `ca42e5e0`, R2 `00431e08`,
"Compact Neural Equalization and Decoding in Nonlinear Two-Hop Links") as the base, as in
`c3c259e5`: its `main.tex`, `supplementary.tex`, `secondary.py` and `relay_comparison.pdf`; both
sides' `refs.bib` entries; this branch's DejaVu Sans pin of the mobility figure. Build with
`bash build_R2.sh` (pdflatex, three rounds, both documents).

The streaming trials of `supplementary/dfe_study/streaming/` (record: `VERIFY.md`) are then added as
another set of trials: main Section X-B "Streaming trials with counted operations" with Table 14
(eight tuned receivers at 14 dB), one sentence in the conclusion, the AI disclosure and data
availability; Supplementary Section S25 with Tables S40 (counted-operation processor speed) and S41
(paired differences against DFE-22) and Fig. S22 (tuned SNR sweep). Every number of the new text is
a macro of `figures/stream_values.tex`, which `supplementary/dfe_study/streaming/paper_assets.py`
writes from the committed CSVs together with the table rows and the figure. R2's own streaming
paragraph and Table S37 (one host run) are kept; the new section qualifies them with ten repeated
runs on a second host and counted operations. The abstract is unchanged. 17 + 34 pages (R2: 16 + 32).
`check_numbers.py` predates R2 and does not read the R1/R2 data, so it lists most R2 numbers as
unmatched.

## Research web page (2026-12-19)

`docs/index.html` is a static page for this article, for GitHub Pages with the source set to the
`docs/` folder. It is generated: edit `site/template.html` and run
`python paper/ieee/site/build_site.py`, which copies the abstract and keywords from `main.tex`, the
streaming numbers from `figures/stream_values.tex` and the rows of Table 14 from
`figures/stream_table.tex`, renders five figures to PNG and copies `main.pdf` and
`supplementary.pdf` to `docs/paper/`. The build fails if the page text quotes a number that
`main.tex`, `supplementary.tex` or the two generated files do not contain. After rebuilding the
paper, rebuild the page in the same commit; `python paper/ieee/site/build_site.py --check` exits 1
when `docs/` lags the paper, its figures or the template. Links to repository files and the clone
command point at `REPO` and `REF` in `build_site.py` (relaynet2-paper, `main`).

## R3 for IEEE TMLCN (2026-12-19)

Four changes, made in relaynet2-paper:

- **Format.** Both documents move from IEEEoj.cls to IEEEtran.cls (journal option), the IEEE
  Transactions article template that the TMLCN author guidelines point to through the IEEE Template
  Selector. The guidelines state no page limit. The title block uses `\thanks` for the affiliation;
  the custom R2 footer is replaced by the running header (`\markboth`), which names this edition.
  IEEEtran ends run-in headings with a colon, so the six question headings end in `\qheadend`,
  defined in each preamble, which keeps only the question mark. `IEEEoj.cls` and the named R1/R2
  PDFs are removed here; they stay in relaynet2. `build_R2.sh` is now `build.sh` (same steps).
  15 + 31 pages before the scope paragraph (R2: 17 + 34), no undefined references, no overfull boxes.
- **IIoT test dropped.** The static replay of six measured industrial CIRs used public measurement
  data that the paper linked but never cited, and whose licence was never checked. It is removed
  rather than cited: the main-text sentence on the six recordings and the "earlier industrial
  snapshots" sentence; in the supplement the "measured-channel replay" part of the section title,
  the lower panel of Table S18 (six rows), the "Measurement-based check" paragraph and the paragraph
  on the six measured responses. The CPU sentence of that paragraph, which does not depend on the
  measured data, moves to "Checks and processing time". `transfer200/replay.py`, `replay.npz`,
  `replay_summary.csv`, the replay block of `mobile_report.py` and the instructions in `FIELD.md`,
  `transfer200/README.md` and `REPRODUCE.md` go with it. No other number changes.
- **AI disclosure.** One sentence added: the author reviewed, edited and verified all AI-generated
  text and code and takes full responsibility for the article and its supplement.
- **Code and data.** Data and Code Availability now cites this repository (`relaynet2paperrepo`)
  for the code, archived counts and sources; relaynet2 (`relaynet2repo`) stays cited for the full
  history, the thesis sources and the protocol commits of the streaming trials. The supplement's
  repository paragraph adds one sentence citing it. BibTeX was rerun and both `.bbl` files are now
  tracked (a nested `.gitignore` had kept them out of the first commit).
- **Problem, scope and contributions** (after the author read the opening: "I am missing the scope of
  the paper, what problem it tries to solve and what are the solutions"). The abstract now opens with
  the problem and the three criteria and closes with the conclusion's own recommendation, in place of
  the sentence on skipping; the results and numbers are unchanged (246 words, counting `~` as a
  space). The introduction gains a "Problem and scope" paragraph and a numbered contributions list
  with one answer each, built from numbers already in the text. The closing line avoids "classical
  always wins": the equal-cost NN2-22 beats the tuned DFE at 5 Hz by 0.08 points. 16 + 31 pages.
- **Abstract in the author's voice, and acronyms.** The author found the abstract machine-like and
  compared it with highly cited abstracts (O'Shea and Hoydis; Ye, Li and Juang; ViterbiNet; Farsad and
  Goldsmith; DeepRx), which carry 0 to 3 numerals against 18 here. The abstract is rewritten as a
  motivated argument with one numeral (2 dB) and no mathematical symbol, 249 words; every claim is
  in the body. At the author's request, acronyms are spelled out once and then used throughout: BER,
  DFE, LS and SNR in the abstract; in the body ISI, CPU, MLP, LMS, MAP, OFDM, MIMO, LMMSE, BPSK, ML,
  EPA, EVA, ETU, TDL, FER, NR, FR1/FR2 and LSTM gain a definition at first use, and the later full
  forms of ISI, MLSE, MAP, ETU and NR become the acronym. DBPSK, used once, is now BPSK.
- **Order of the impairments** (after the author asked whether classical nonlinear equalizers can
  learn, and noted that a transmitter's amplifier comes before the channel). The abstract's first
  sentence no longer says that classical designs ignore the nonlinearity: it now says the networks
  "learn a nonlinearity from data without modeling it". The composite model (filter, amplifier,
  phase, noise) is now read, at the author's suggestion, as a transmitter whose band-limiting filter
  causes the ISI before its amplifier saturates, followed by a flat channel and receiver noise. A
  first version (38516fe) had called it a stylized benchmark with "multipath followed by amplifier
  saturation"; that wording implied the less physical order and is reverted. The paragraph states
  the order's effect (61% of the amplitude kept when the contributions of the three taps add, 99%
  when they cancel; ISI only in propagation would leave binary symbols merely scaled, gain 0.768) and
  the stylized parts: a symbol-rate filter as strong as a first-order low-pass with a 3-dB bandwidth
  of 0.11 times the symbol rate, with taps redrawn every block, and a low-cost source without
  predistortion. Inverting the amplifier before a conventional DFE gives the coefficients
  (0.374, 0.247), 0.88 and 0.83 of the linear ones, against 0.57 and 0.58 for Proposition 1, which
  holds because the receiver noise follows the amplifier. The discussion states that predistortion
  and a fitted Volterra or Bayesian DFE are not compared. One reference added (Saleh and Salz 1983,
  amplifier linearization), "compression" becomes "saturation" in three places, and the new values
  are closed-form macros written by `make_review_assets.py`, which asserts that its Proposition 1
  reproduces the coefficients of `review_checks.py`. No simulated number changes. Abstract 248
  words; 16 + 31 pages.
- **Related work (Section II), read with the author.** The introduction said the reviewed learned
  detectors are evaluated on a single link, which held only because no learned-relay work was cited.
  New paragraph "Learning in relay links": Bergel's relays-as-neurons papers (nonlinear AF relays tuned
  with deep-learning tools; analog gains, not symbol decisions) and Akdemir et al. (learned relay
  selection), both already in refs.bib and in the thesis's literature review, plus Jin and Kim 2019
  (learned near-ML detectors at the destination of MIMO DF relay channels). The introduction now says
  "most" learned detectors and names what relay work has done. Channel decoding adds neural decoders
  (Nachmani et al. 2016, Gruber et al. 2017, Kim et al. 2018); a new "Selective adaptation" paragraph
  cites set-membership NLMS (Gollamudi et al. 1998) and data-selective filtering (Diniz 2018) and says
  that our classical skipping rule belongs to that family; the nonlinear-equalization paragraph adds
  classical equalizers fitted to data (Falconer 1978, Volterra model; Biglieri et al. 1984,
  decision-aided cancellation). The learned DFE is described as keeping the DFE structure and learning
  only the decision function (it was said to "belong to" the model-based family and to be
  "conventional" in the same section). Learned branch metrics (ViterbiNet) get a reason as the next
  comparison. Contribution 1 now claims the closed form of the Bayesian DFE decision rather than "a
  threshold". Every new reference was checked against bibliographic records before adding. ML is
  defined at its new first use and RLS is spelled out. No number changes; 16 + 31 pages.
- **Contributions rewritten** (author: clarify the contribution first; keep numbers out of the list
  and refer to the sections, "in more general terms, about 6%"). The list now opens by saying the paper
  proposes no new receiver architecture: its contribution is a matched assessment, made at the
  destination, of where a compact network pays off, with an analysis of the one place where it helps.
  Four claims, without the earlier numbers: evaluation at the destination with matched baselines;
  why learning helps on a saturated channel (Bayesian DFE closed form, damped feedback, inversion does
  not provide it); how much it helps and what helps more (learned DFE beats LS, the trellis that knows
  the amplifier beats both; a learned decoder readout costs SNR); where the network is worth its cost
  (classical skipping cheaper wherever both meet the targets; linear DFE leads streaming at the highest
  Doppler; the network's best role is step control under strong saturation, about 6% more arithmetic:
  213.7 vs 201.4 units). Main text 17 pages (three references spill onto the last page).
- **Section III (System Model) checked against the code and rewritten.** The model matched the code
  (noise variance, tap ranges, 20,000-bit blocks, per-symbol Rayleigh hop 2, hard forwarding). Fixed:
  Fig. 1 labelled the hops $h_1,h_2$, which are also the postcursor taps; hop 2 now has its own
  coefficient $c_k$ and equation (2), and the figure shows $\mathbf h, g_A, \phi$ and $c_k$. III-A is now
  the whole link (bits $b_k$, symbols $s_k$, relay decisions $\hat b_k$, SNR, linear relay transmitter,
  scored bits: 19,790 per block, skipping the first 205 and the last 5), III-B the first hop only;
  the duplicated second-hop and cascade sentences are gone. Added: Rapp smoothness $p=1$, input
  backoff 1.6 dB, the constant block phase as a third stylized element. Removed: 'the relay has no
  access to the second-hop noise'. $\sigma^2$ is now the real-projection variance $1/(2\gamma)$, as
  Section IV already used it.
- **Effective SNR is now the exact family average.** The paper defined $P_A$ as a family average but
  quoted the 50-block sweep's measured values (1.09, 3.96, 6.71, 8.83 dB). The exact values,
  computed in `make_review_assets.py` and asserted within 1% of the $P_A$ sampled by
  `review_checks.py`, are 1.15, 4.01, 6.75 and 8.85 dB (macros `\rvEffSnrA`..`D`). They replace the
  sweep values in Section VII-A, the supplement's power-loss section and the 'Eff.' column of its
  saturation table. The sweep table keeps its measured values, now labelled as measured on its 50
  blocks. No simulation was rerun and no BER changed. 17 + 31 pages.
- **Section IV (Analytical Insights) checked and revised.** Re-derived: Propositions 1 and 2, the
  longer-channel expansion (cubic coefficients 0.0040, 4.1%, 0.0151) and the penalty bound. Added:
  Proposition 1's coefficients are the correlations $c_\ell=\mathbb E[z_ks_{k-\ell}]$, the gains of the
  channel's Bussgang decomposition (Bussgang 1952; Demir & Björnson 2021, both checked): the ML decision
  is the conventional DFE run with the effective taps, and a one-sample LS DFE with correct past symbols
  converges to it. `make_review_assets.py` asserts the identity exactly. Relative to the cursor gain
  $c_0=0.616$ the ML postcursors are 0.79/0.80 of the physical ratios and inversion's 1.21/1.14
  (inversion cancels more than ML). The ML decision is now said to use the current sample only, with no
  decision delay (also in Section II). 'Accounts for most of the empirical damping' corrected: the
  proposition damps more than the fitted (0.3, 0.2) rule. The penalty bound moved to the supplement
  (new section 'Penalty for ignoring saturation'): at A = 1.2 and 10 dB it equals 1.13 for
  $v=h_1+h_2$. Contribution 2 is now 'Why fitting the receiver to data helps on a saturated channel';
  the intro question no longer promises the bound. 17 + 31 pages; references [41]-[51] now spill onto
  page 17 (was [47]-[49]).
- **Section V (Receivers and experimental design) checked against the code.** Matched: blind phase
  from Q = 20 samples, 13 LS coefficients, NLMS cold/warm starts, network sizes and parameter counts
  (169, 168, 168), 160,000 training examples from 12 blocks at 5/10/15 dB, Adam 0.003, 30 epochs,
  batch 1,024, true phases and past symbols in training, four-state Viterbi with traceback at k+5.
  Fixed: Table I gains an 'Ahead' column (future samples per decision: 5 for both networks and both
  trained DFEs, 0 for the fixed, analytic and exact-tap DFEs, a delay of 5 for the nominal Viterbi,
  the whole block for MLSE/BCJR); $\bar h_0=1/\|(1,0.3,0.2)\|$ (0.941, not the family's mean cursor
  0.85) is now defined; the never-reported 'first-order DFE' is no longer defined; 'runs' -> 'run';
  heading 'Phase estimate and classical DFEs'. 17 + 31 pages.
- **Section VI (What changes when the decision rule changes?) checked against the data.** Every
  number matched the Study D, transfer200, gain-decomposition, SNR-savings, bounds and cascade CSVs.
  Fixed: 'learned feedback'/'LS feedback' -> 'the learned DFE'/'the LS DFE' (both have the same
  inputs, so 'feedback' named the wrong difference); the negative-postcursor row now says which value
  is which (learned 0.14647, LS 0.12838). New: `supplementary/dfe_study/ls_feedback.py` retrains the
  LS DFE of the three Study D seeds (no test data) and writes its 13 coefficients to `ls_feedback.csv`.
  Its feedback, as thresholds on $z_k$, is 0.24-0.28 and 0.14-0.16 (`\rvLsFb` macros): damped like
  Proposition 1 (0.242, 0.172), far from the physical taps (0.427, 0.299). The text now says the
  learned DFE's further gain is not damping but its nonlinear decision function, and that which part
  of the window it uses was not isolated. Section VI-A now says the analytic DFE (0.03817) trails the
  LS DFE (0.03738), which sees five future samples; the exact-tap nonlinear DFE (0.03445) decides from
  the current sample alone and lands close to the learned DFE (0.03474); the 0.10193 of the
  linear-channel rule with exact taps is over-cancellation. Study D2 no longer repeats the phase,
  feedback and scoring details of Section V. `check_numbers.py` now runs in this repository: it reads
  the thesis chapters from the relaynet2 clone named by `THESIS_REPO` (default `../relaynet2`);
  against `c0294832` the counts are unchanged (main.tex: 340 numbers, 108 not verbatim). 17 + 31
  pages; references [35]-[51] now spill onto page 17 (was [41]-[51]).
- **Section VII (Limits of the comparison) checked against the data.** Matched: Part T of
  `review_checks_2` (raw-input network retrained at A = 0.45, -0.00083, 843 of 1,000 blocks),
  `partial_csi.csv` (tap NMSE and pilot estimates; the pilot estimate is a grid search over the
  family), `stress_summary.csv` (prior weights, blind tracking trellis), `mobile_summary.csv` (profile
  averages; 4 of 120 cells, 2 with intervals including zero), `small_summary.csv` (widths) and the
  adaptive network's initialization in `adapt.cpp`. Fixed: 'The six industrial recordings...' was left
  over from the removed IIoT test and now describes the CA02 replay (200 snapshots of one robot trip,
  static responses, simulated data and noise); the 300 Hz ranking names differential detection
  (0.16620) between the slicer and the adaptive network; the 0 dB reversal says which value is which;
  the strong-saturation sentence states its conditions (fixed 10 dB effective SNR, A = 0.45, 1,000
  fresh blocks, true A and midpoint taps) and that the nonlinear DFE has the lower mean at A = 1.2, 2.4
  and without saturation; the 1/8 prior weight is the best of four tried and gives about the nominal
  taps' 0.01404. 17 + 31 pages; references [30]-[51] now spill onto page 17.
- **Section VIII (Service targets for adaptive equalization and decoding) checked against the data.**
  Matched: acquisition, teacher, coded, service, fixed-hop, factory, CA02, reset and goodput numbers
  against their summary CSVs, and all 24 entries of Table VII recomputed from the block counts in
  `experiments_teaching.zip` (`codedgrid_slow.npz`, `codedgrid_ETU.npz`). Fixed: the factory window test
  now states its answer from `width_factory_summary.csv` (same 200 fresh trials, paired): at 14 dB the
  shorter window lowers mean BER in both halls at every Doppler, NN2 + soft Viterbi from 18-33 to
  0.12-13.6 and the DFE from 0.71-18.9 to 0.24-8.6 (x 10^-3), all paired intervals below zero
  (`check_numbers.py` lists 13.6, 18.9 and 8.6: one-decimal values of that CSV x 10^3); both receivers
  of the coded chain see the same 129 samples, 112 ahead, and 100 decisions (the text had credited
  the look-ahead to NN2 alone); 'gradual Echo64' is defined (70 Hz maximum Doppler on both hops);
  sensor and gateway links are hop 1 and hop 2; the short adaptive DFE is the 11-sample, two-decision
  shape of Section V. `provenance_audit.py` gains 15 Section VIII rows (47 outputs, all ok; they
  had been committed with their scripts but never registered). 17 + 31 pages; references [29]-[51]
  now spill onto page 17.
- **Section IX (Processing cost and receiver choice) checked against the data.** Matched: 16 and 171
  multiplications (`small_summary.csv`), the 0.24 dB saving at BER 0.05 (`snr_savings.csv`), Table XI
  (`adapt_summary.csv`, median timings of `adapt_time.csv`; 2.2x and 2.46x), Table XII
  (`timing_medians.csv`; 1.57x) and the quantized BERs (`svc_summary.csv`; 0.01677 from
  `wide_TDL-C.npz`, written by `wider.py`). Fixed: the 8-bit Echo64 BER is now given against its
  floating-point baseline (0.000579 -> 0.000689); the wider range that rescues TDL-C (0.01677) is now
  also reported to raise Echo64's BER to 0.000722, which is what makes range selection material;
  Table XI's caption says its timings are medians over 50 blocks and its BERs cover 200.
  `provenance_audit.py` gains rows for `timing.py` and `wider.py`. 17 + 31 pages; references
  [27]-[51] now spill onto page 17.
- **Section X (What does learning add under a common budget?) checked against the data.** Matched:
  Table XIII and its intervals (`matched_relay/factory_46.csv`, `analyze_matched.py`), the robot-route
  relay errors 3690/3155, the 1.51 ms readiness counts 25.095/19.560 (`streaming_nr/stream_results.csv`,
  120 x 60 m hall), every streaming macro and table (`streaming/paper_assets.py` reproduces them
  byte-identically), 147/264 operations plus 16 for decoding and the 1.72-1.73x ratios
  (`sim_timing.py`), 12 of 14 residual settings (`residual_pilot/summary.csv`), step control
  (`step_control/confirmation_stats.csv`), skip gating (`adaptive_qos/repeat_summary.csv`,
  `repeat_paired.csv`), policy selection (`pareto/validation.csv`, `matched_roll.csv`,
  `matched_work.csv`, `test_front.csv`) and the LDPC side studies (`nr_side/summary.csv`,
  `nr_side/early_stop/results.csv`). Fixed: the static gateway link added no errors in Table XIII, so
  destination BER equals the relay's (now said); the 70 Hz readiness counts name their hall; the
  per-symbol times are measured to the last ready frame (100 ns is the floor); 'only the two-unit
  networks exceed DFE-22' now says 'with paired intervals above zero' (the 46-input DFE also leads
  on point estimates at 5 Hz) and 'leads all eight' became 'the other seven'; the step-control result
  now also gives the classical variable-step baseline (-134, [-373, 0.4]); the skip comparison now
  says that skipping alone raised BER above updating every symbol and that the neural policy's
  difference from updating every symbol is unresolved. `provenance_audit.py` gains 17 Section X rows.
  17 + 31 pages; references [22]-[51] now spill onto page 17.
- **Section XI (Discussion and conclusion), Acknowledgment and Data and Code Availability checked.**
  Matched: the Echo64 service-target statements (Table VII: 12/12, 12/13, 14/14), the fixed-destination
  and streaming summaries, and the seven protocol commits cited (all exist in relaynet2, dated
  2026-12-18). Fixed: the untested classical alternative is now 'a Volterra DFE or the Bayesian DFE
  of Proposition 1 with estimated taps', since Section VI does evaluate that decision at fixed midpoint
  taps; the closing paragraph adds that the step controller's gain over a classical variable-step rule
  is not resolved; 'the accompanying R2 archive' (an internal name) now reads 'the same directory ...
  of Section X'. 17 + 31 pages; references [20]-[51] now spill onto page 17.
- **Submission pass.** Abstract (247 words), index terms and introduction re-read against the corrected
  sections; the bibliography has no warnings. Contribution 4 now says the step controller recovers
  the errors that classical skipping adds, for about 6% more arithmetic, and that its gain over a
  classical variable-step rule is not resolved. Study D and Study D2 (archive labels) are defined at
  their first use in Section VI. Running headers and PDF metadata no longer carry the internal 'R3'
  label: 'Manuscript submitted to IEEE Transactions on Machine Learning in Communications and
  Networking' (the supplement's PDF title now matches the paper's). The web page says 'prepared for
  submission'. Page length kept at 17 + 31: IEEE's 2026 APC list gives TMLCN (fully open access,
  $2,160) no page allowance or overlength charge.
- **Web page.** `docs/` rebuilt with `site/build_site.py`: status line and BibTeX note name R3, the
  build command is `build.sh`, and the page counts are 16 and 31. The number guard now accepts the
  two page counts, which the generator reads from the PDFs themselves (31 is in no source file).

