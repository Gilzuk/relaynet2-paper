# Compact Neural Equalization and Decoding in Nonlinear Two-Hop Links

Gil Zukerman, Iby and Aladar Fleischman Faculty of Engineering, Tel Aviv University.

This repository holds the article, its supplementary material, and the code and archived results
of every experiment the two documents report.

- **Article:** [`paper/ieee/main.pdf`](paper/ieee/main.pdf), 9 pages, IEEEtran journal format
- **Supplementary material:** [`paper/ieee/supplementary.pdf`](paper/ieee/supplementary.pdf), 52 pages
- **Web page:** [`docs/index.html`](docs/index.html), served by GitHub Pages from `/docs`

The article extends the author's M.Sc. thesis, *Deep Learning Architectures for Two-Hop Relay
Communication* (Tel Aviv University; supervisors Dr. Anatoly Khina and Prof. Raja Giryes). The
thesis experiments that the article quotes, and the full development history of the code below,
are in the study repository [Gilzuk/relaynet2](https://github.com/Gilzuk/relaynet2).

## Contents

| Path | What it is |
|---|---|
| `paper/ieee/` | LaTeX sources (`main.tex`, `supplementary.tex`, `refs.bib`), the bibliographies (`.bbl`), `build.sh` and the compiled PDFs. `REPRODUCE.md` is the replication guide. |
| `paper/ieee/figures/` | Figures and generated tables that live beside the paper. |
| `paper/letter/` | A related four-page letter on cellular IoT receivers, as PDF and web page. Its sources and experiments are on the branch `main`. |
| `paper/ieee/site/` | Generator and template of the web page. |
| `supplementary/dfe_study/` | Decision-feedback study: simulation scripts, archived counts and the generated tables in `paper/` (Section V-A, Supplementary Sections S32, S34 and S35). |
| `supplementary/dfe_study/transfer/` | 20 paired training runs with frozen transfer, memory-length and mobility grids, phase tracking and refits, with their protocols. |
| `supplementary/dfe_study/transfer200/` | Study D2 (200 paired training runs) and the experiments built on it: cascades, trellis, channel-estimate, stress, mobility, service-target, factory and robot-route studies (Sections V to VII, Supplementary Sections S34 to S37). `FIELD.md`, `FOCUSED.md` and `reproduce.sh` are the guides. Its subfolders `matched_relay`, `streaming_nr`, `nr_side`, `residual_pilot` and `step_control` hold the studies of Supplementary Section S38. |
| `supplementary/dfe_study/streaming/` | Streaming trials with counted operations (Section VI-C, Supplementary Section S38-B), with `VERIFY.md` as their record. |
| `supplementary/dfe_study/strong_relays/` | Saturated channels: ViterbiNet, a Volterra DFE, averaged trellis and relays that decode (`m2_strong_relays/`), unfamiliar channels and the second look (`m3_unfamiliar/`), up to 11 and up to 31 taps with few states (`m4_long_memory/`, `m5_very_long/`) (Sections V-B to V-E, Supplementary Sections S27, S28 and S40 to S42). |
| `supplementary/dfe_study/long_trellis/` | A few states behind the linear filter on long channels (Section VI-D, Supplementary Section S43), with its protocol. |
| `supplementary/dfe_study/width_check/` | Checks of hidden width, step size and training diversity (Supplementary Section S30), with their protocol. |
| `supplementary/dfe_study/letter_control/` | Why the online networks stay linear: output layer and amount of training (Supplementary Section S30), with their protocol. |
| `supplementary/dfe_study/more_learning/` | Second passes over doubtful frames, network over four passes, SNR sweep (Section VI-D, Supplementary Section S31), with their protocols. |
| `docs/` | The generated web page, its figures and copies of the two PDFs. |

Each experiment folder has a README with its requirements, commands and trial ranges.

## Build the documents

```bash
bash paper/ieee/build.sh
```

The build runs pdflatex three times on both documents (the article cross-references the
supplement). It needs no Python or BibTeX: figures, generated tables and bibliographies are
committed.

## Reproduce

Scripts write their results beside themselves and overwrite the archived files, so work in a copy
and compare with `git diff`. Most folders can regenerate their tables and figures from the archived
counts without rerunning the simulations; the folder READMEs and
[`paper/ieee/REPRODUCE.md`](paper/ieee/REPRODUCE.md) give the commands, and say where a full rerun
needs a compiler, a particular CPU or the original measurement file. The robot-route replay uses
derived inputs from the DICHASUS CA02 recording; see
[`FIELD.md`](supplementary/dfe_study/transfer200/FIELD.md) for its licence and provenance.

These scripts regenerate assets from the archived results:

```bash
python supplementary/dfe_study/streaming/paper_assets.py
python supplementary/dfe_study/strong_relays/paper_assets.py
python supplementary/dfe_study/strong_relays/unfamiliar_assets.py
python supplementary/dfe_study/strong_relays/m4_long_memory/analyse.py
python supplementary/dfe_study/strong_relays/m5_very_long/analyse.py
python supplementary/dfe_study/long_trellis/assets.py
python paper/ieee/site/build_site.py --check
```

The two `paper_assets.py` scripts rebuild the tables, macros and figures of the streaming trials and of
the stronger relays from the archived results.
`build_site.py` rebuilds the web page; `--check` exits with status 1 when `docs/` lags the paper.

## Where each figure and table comes from

Numbers quoted in the text come from macro files generated with the tables:
`supplementary/dfe_study/paper/values.tex` and `paper_values.tex` (`make_paper_assets.py`),
`review_values.tex` (`make_review_assets.py`), `paper/ieee/figures/secondary.tex` (`secondary.py`),
`stream_values.tex` (`streaming/paper_assets.py`), `strong_values.tex` (`strong_relays/paper_assets.py`), `unfamiliar_values.tex` (`strong_relays/unfamiliar_assets.py`) and `figure_values.tex` (`make_figures.py`).
Tables that are typeset directly in the LaTeX source quote the archived results of the folders
named in the article's *Data and Code Availability* section.

The thesis figures and `paper/ieee/make_figures.py` depend on the thesis results in relaynet2, so
they are not regenerated here.

| Document | Item | Page | File | Generated by |
|---|---|---|---|---|
| Paper | Fig. 2 | 4 | `supplementary/dfe_study/transfer200/BER_bounds.pdf` | `supplementary/dfe_study/transfer200/compare_bounds.py` |
| Paper | Table I | 4 | `paper/ieee/figures/strong_uncoded.tex` | `supplementary/dfe_study/strong_relays/paper_assets.py` |
| Paper | Fig. 3 | 5 | `paper/ieee/figures/longer.pdf` | `supplementary/dfe_study/strong_relays/m5_very_long/analyse.py` |
| Paper | Table II | 5 | `paper/ieee/figures/strong_coded.tex` | `supplementary/dfe_study/strong_relays/paper_assets.py` |
| Paper | Fig. 4 | 6 | `supplementary/dfe_study/transfer200/coded.pdf` | `supplementary/dfe_study/transfer200/coded_plot.py` |
| Paper | Table IV | 6 | `paper/ieee/figures/stream_table.tex` | `supplementary/dfe_study/streaming/paper_assets.py` |
| Supplement | Fig. S1 | 2 | `paper/ieee/figures/canonical_qpsk_rayleigh_ci.png` | thesis experiment (relaynet2) |
| Supplement | Fig. S2 | 4 | `paper/ieee/figures/e6_unknown_channel.pdf` | thesis experiment (relaynet2) |
| Supplement | Fig. S3 | 4 | `paper/ieee/figures/e6_partial_short_blocks_overhead.png` | thesis experiment (relaynet2) |
| Supplement | Fig. S4 | 5 | `paper/ieee/figures/e6_composite.pdf` | thesis experiment (relaynet2) |
| Supplement | Table S9 | 6 | `supplementary/dfe_study/paper/tab_composite_free.tex` | `supplementary/dfe_study/make_paper_assets.py` |
| Supplement | Table S9 | 6 | `supplementary/dfe_study/paper/tab_composite_pilots.tex` | `supplementary/dfe_study/make_paper_assets.py` |
| Supplement | Table S10 | 6 | `supplementary/dfe_study/paper/tab_saturation.tex` | `supplementary/dfe_study/make_paper_assets.py` |
| Supplement | Fig. S5 | 7 | `paper/ieee/figures/fig_pilot_sweep.pdf` | `paper/ieee/make_figures.py`, runs in relaynet2 |
| Supplement | Fig. S5 | 7 | `supplementary/dfe_study/paper/fig_pilots.pdf` | `supplementary/dfe_study/make_paper_assets.py` |
| Supplement | Fig. S5 | 7 | `paper/ieee/figures/e6_blind.png` | thesis experiment (relaynet2) |
| Supplement | Fig. S6 | 7 | `supplementary/dfe_study/paper/fig_sensitivity.pdf` | `supplementary/dfe_study/make_paper_assets.py` |
| Supplement | Table S11 | 8 | `supplementary/dfe_study/paper/tab_low_snr_tests.tex` | `supplementary/dfe_study/make_paper_assets.py` |
| Supplement | Fig. S7 | 8 | `paper/ieee/figures/fig_chain.pdf` | `paper/ieee/make_figures.py`, runs in relaynet2 |
| Supplement | Table S12 | 9 | `supplementary/dfe_study/transfer/memory_rows.tex` | `supplementary/dfe_study/transfer/dynamic_summary.py` |
| Supplement | Table S13 | 9 | `supplementary/dfe_study/transfer/mobility_rows.tex` | `supplementary/dfe_study/transfer/dynamic_summary.py` |
| Supplement | Fig. S8 | 10 | `supplementary/dfe_study/transfer/dynamics.pdf` | `supplementary/dfe_study/transfer/dynamic_summary.py` |
| Supplement | Fig. S9 | 11 | `supplementary/dfe_study/transfer/phase_tracking.pdf` | `supplementary/dfe_study/transfer/tracking_report.py` |
| Supplement | Table S14 | 11 | `supplementary/dfe_study/transfer/tracking_rows.tex` | `supplementary/dfe_study/transfer/tracking_report.py` |
| Supplement | Table S15 | 11 | `supplementary/dfe_study/transfer/tracking_delta.tex` | `supplementary/dfe_study/transfer/tracking_report.py` |
| Supplement | Table S18 | 12 | `paper/ieee/figures/seed_rows.tex` | `paper/ieee/secondary.py` |
| Supplement | Table S20 | 13 | `paper/ieee/figures/sat_rows.tex` | `paper/ieee/secondary.py` |
| Supplement | Fig. S10 | 13 | `supplementary/dfe_study/paper/fig_review2_seeds.pdf` | `supplementary/dfe_study/make_review2_assets.py` |
| Supplement | Table S21 | 14 | `supplementary/dfe_study/paper/tab_review2_tests.tex` | `supplementary/dfe_study/make_review2_assets.py` |
| Supplement | Table S22 | 14 | `supplementary/dfe_study/paper/tab_review2_tail.tex` | `supplementary/dfe_study/make_review2_assets.py` |
| Supplement | Table S23 | 14 | `supplementary/dfe_study/paper/tab_review2_ood.tex` | `supplementary/dfe_study/make_review2_assets.py` |
| Supplement | Table S24 | 15 | `supplementary/dfe_study/transfer200/snr_rows.tex` | `supplementary/dfe_study/transfer200/analyze.py` |
| Supplement | Fig. S11 | 16 | `supplementary/dfe_study/transfer200/viterbi.pdf` | `supplementary/dfe_study/transfer200/viterbi_report.py` |
| Supplement | Fig. S12 | 18 | `supplementary/dfe_study/transfer200/stress.pdf` | `supplementary/dfe_study/transfer200/stress_report.py` |
| Supplement | Fig. S13 | 20 | `supplementary/dfe_study/transfer200/mobile.pdf` | `supplementary/dfe_study/transfer200/mobile_report.py` |
| Supplement | Fig. S14 | 21 | `paper/ieee/figures/fig_levels.pdf` | `paper/ieee/make_figures.py`, runs in relaynet2 |
| Supplement | Table S32 | 22 | `supplementary/dfe_study/paper/tab_fixed_isi.tex` | `supplementary/dfe_study/make_paper_assets.py` |
| Supplement | Fig. S15 | 22 | `supplementary/dfe_study/paper/fig_fixed_isi.pdf` | `supplementary/dfe_study/make_paper_assets.py` |
| Supplement | Table S33 | 23 | `supplementary/dfe_study/paper/tab_review_saturation.tex` | `supplementary/dfe_study/make_review_assets.py` |
| Supplement | Fig. S16 | 24 | `paper/ieee/figures/saturation_sweep.pdf` | `paper/ieee/secondary.py` |
| Supplement | Fig. S17 | 24 | `supplementary/dfe_study/paper/fig_review2_tail.pdf` | `supplementary/dfe_study/make_review2_assets.py` |
| Supplement | Table S34 | 24 | `supplementary/dfe_study/paper/tab_complexity.tex` | `supplementary/dfe_study/make_paper_assets.py` |
| Supplement | Fig. S18 | 25 | `paper/ieee/figures/relay_comparison.pdf` | `paper/ieee/secondary.py` |
| Supplement | Fig. S19 | 26 | `supplementary/dfe_study/transfer200/cascade.pdf` | `supplementary/dfe_study/transfer200/cascade_report.py` |
| Supplement | Fig. S20 | 26 | `supplementary/dfe_study/transfer200/partial_csi.pdf` | `supplementary/dfe_study/transfer200/csi_report.py` |
| Supplement | Fig. S21 | 27 | `supplementary/dfe_study/transfer200/reference_snr.pdf` | `supplementary/dfe_study/transfer200/common_plot.py` |
| Supplement | Fig. S22 | 27 | `supplementary/dfe_study/transfer200/acquisition.pdf` | `supplementary/dfe_study/transfer200/operating.py` |
| Supplement | Fig. S23 | 30 | `supplementary/dfe_study/transfer200/service_tradeoff.pdf` | `supplementary/dfe_study/transfer200/svc_report.py` |
| Supplement | Table S43 | 32 | `paper/ieee/figures/stream_timing.tex` | `supplementary/dfe_study/streaming/paper_assets.py` |
| Supplement | Table S44 | 33 | `paper/ieee/figures/stream_tests.tex` | `supplementary/dfe_study/streaming/paper_assets.py` |
| Supplement | Fig. S24 | 33 | `paper/ieee/figures/stream_snr.pdf` | `supplementary/dfe_study/streaming/paper_assets.py` |
| Supplement | Table S45 | 34 | `paper/ieee/figures/strong_contrasts.tex` | `supplementary/dfe_study/strong_relays/paper_assets.py` |
| Supplement | Fig. S25 | 35 | `paper/ieee/figures/strong_relays.pdf` | `supplementary/dfe_study/strong_relays/paper_assets.py` |
| Supplement | Table S46 | 35 | `paper/ieee/figures/strong_families.tex` | `supplementary/dfe_study/strong_relays/paper_assets.py` |
| Supplement | Fig. S26 | 35 | `paper/ieee/figures/unfamiliar.pdf` | `supplementary/dfe_study/strong_relays/unfamiliar_assets.py` |
| Supplement | Table S47 | 36 | `paper/ieee/figures/strong_cost.tex` | `supplementary/dfe_study/strong_relays/paper_assets.py` |
| Supplement | Table S48 | 36 | `paper/ieee/figures/unfamiliar_contrasts.tex` | `supplementary/dfe_study/strong_relays/unfamiliar_assets.py` |
| Supplement | Table S49 | 37 | `paper/ieee/figures/unfamiliar_ber.tex` | `supplementary/dfe_study/strong_relays/unfamiliar_assets.py` |
| Supplement | Fig. S27 | 39 | `supplementary/dfe_study/more_learning/cheap/sweep.pdf` | `supplementary/dfe_study/more_learning/cheap/sweep_plot.py` |
| Supplement | Table S57 | 42 | `supplementary/dfe_study/paper/tab_review_composite.tex` | `supplementary/dfe_study/make_review_assets.py` |
| Supplement | Table S58 | 43 | `supplementary/dfe_study/paper/tab_review2_ablation.tex` | `supplementary/dfe_study/make_review2_assets.py` |
| Supplement | Table S59 | 43 | `supplementary/dfe_study/transfer200/transfer_rows.tex` | `supplementary/dfe_study/transfer200/analyze.py` |
| Supplement | Fig. S28 | 43 | `supplementary/dfe_study/transfer200/gain_decomposition.pdf` | `supplementary/dfe_study/transfer200/gain.py` |
| Supplement | Fig. S29 | 45 | `supplementary/dfe_study/transfer200/small.pdf` | `supplementary/dfe_study/transfer200/small_report.py` |
| Supplement | Fig. S30 | 48 | `supplementary/dfe_study/transfer200/robot_route.pdf` | `supplementary/dfe_study/transfer200/robot_route.py` |
| Supplement | Fig. S31 | 49 | `paper/ieee/figures/qos_front.pdf` | `paper/ieee/qos_fig.py` |
| Supplement | Table S66 | 51 | `paper/ieee/figures/long_rows.tex` | `supplementary/dfe_study/strong_relays/m4_long_memory/analyse.py` |
| Supplement | Table S67 | 51 | `paper/ieee/figures/verylong_rows.tex` | `supplementary/dfe_study/strong_relays/m5_very_long/analyse.py` |
| Supplement | Table S68 | 52 | `paper/ieee/figures/second_rows.tex` | `supplementary/dfe_study/strong_relays/m3_unfamiliar/scripts/second_look.py` |
| Supplement | Table S69 | 52 | `paper/ieee/figures/fewlong_rows.tex` | `supplementary/dfe_study/long_trellis/assets.py` |

## License

The code and the simulation results are under the [MIT License](LICENSE). Two parts are not covered by it:

- The manuscript (the text, figures and PDFs in `paper/` and `docs/`). All rights stay with the author.
- The robot-route data, derived from the DICHASUS CA02 recording by F. Euchner and M. Gauger
  ([DaRUS](https://doi.org/10.18419/DARUS-2507)), which is under CC BY 4.0. See
  [`FIELD.md`](supplementary/dfe_study/transfer200/FIELD.md).
