#!/usr/bin/env python3
"""Link every experiment to its script, its data, and the commit that made it.

Nothing in this repository recorded which script produced which result file,
when, or which published table rests on it. That gap is what allowed a thesis
table to be edited away from its data and stay wrong for four days, and what
later let a correction be made *towards* data that was itself older than the
script that generated it.

The ledger is generated rather than written down, because a hand-maintained
one would go stale the same way. REGISTRY below is the only hand-kept part:
it declares experiment -> script -> outputs -> published artefacts. Everything
else -- commit, author, date, staleness -- is read from git at run time.

The check that matters is STALE: an output whose producing commit is older
than the last change to the script that produces it. That is the condition
that was silently true for e6_sim_ported_results.npy for ten days.

    python provenance_audit.py            # ledger + warnings
    python provenance_audit.py --markdown # ledger for memory-bank/
"""

import io
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))

# experiment -> (script, [output files], [published tables/figures])
REGISTRY = {
    "QPSK error decomposition": (
        "qpsk_error_decomposition.py", ["results/qpsk_error_decomposition.json"],
        ["prose: QPSK SER/BER and bits-per-symbol-error"]),
    "QPSK trellis controls": (
        "qpsk_trellis_controls.py", ["results/qpsk_trellis_controls.json"],
        ["prose: three 20 dB trellis controls"]),
    "ISI slicer floor, closed form": (
        "isi_slicer_floor.py", ["results/isi_slicer_floor.json"],
        ["eq:slicer-floor", "prose: closed-form slicer BER table"]),
    "E6 unknown ISI (S1-S4)": (
        "e6_sim_ported.py", ["e6_unknown_channel_results/e6_sim_ported_results.npy"],
        ["tbl:tableE6"]),
    "E6 flat control": (
        "e6_flat_ported.py", ["e6_unknown_channel_results/e6_flat_ported_results.npy"],
        ["tbl:tableE6flat"]),
    "E6 composite cascade": (
        "e6_composite_ported.py",
        ["e6_unknown_channel_results/e6_composite_ported_results.npy"],
        ["fig:figE6composite", "prose:E6composite"]),
    "E6 pilot-budget sweep": (
        "e6_partial_ported.py",
        ["e6_unknown_channel_results/e6_partial_ported_results.npy"],
        ["fig:e6-partial", "prose:E6partial"]),
    "E6 blind / posterior-free": (
        "e6_blind_ported.py", ["e6_unknown_channel_results/e6_blind_ported_results.npy"],
        ["fig:figE6blind", "prose:E6blind"]),
    "E6 QPSK unknown channel": (
        "e6_qpsk_unknown_channel.py",
        ["e6_unknown_channel_results/e6_qpsk_unknown_channel_results.npy"],
        ["tbl:tableE6qpsk"]),
    "Minimum relay size, 9 channels": (
        "mlp_min_size_all_channels.py", ["results/mlp_min_size_all_channels.json"],
        ["tbl:table-minsize", "fig:minsize-crossover", "fig:minsize-budget"]),
    "Minimum size, window x depth": (
        "mlp_min_size_bisect.py", ["results/mlp_min_size_bisect.json"],
        ["prose: depth 1-3, window 1-7"]),
    "Coded minimum size": (
        "coded_min_size.py", ["results/coded_min_size.json"], ["prose: coded row"]),
    "Seed spread, equal budget": (
        "seed_spread_architectures.py", ["results/seed_spread_architectures.json"],
        ["tbl:seed-spread", "tbl:seed-spread-3k"]),
    "Transformer instability": (
        "transformer_instability.py", ["results/transformer_instability.json"],
        ["fig:transformer-seed-curves", "fig:transformer-loss-penalty"]),
    "MMSE complexity-matched baseline": (
        "mmse_equalizer.py",
        ["results/mmse_equalizer.json", "results/mmse_equalizer_detail.json"],
        ["tbl:mmse-baseline", "prose: MMSE monotonicity by tap count"]),
    "Sequence models on memory": (
        "seq_models_on_memory.py", ["results/seq_models_on_memory.json"],
        ["tbl:seq-on-memory"]),
    "Joint latency/memory": (
        "joint_latency_memory.py", ["results/joint_latency_memory.json"],
        ["tbl:joint-latency"]),
    "Memory sweep, precision re-run": (
        "joint_memory_precision.py", ["results/joint_memory_precision.json"],
        ["tbl:joint-memory"]),
    "MAC accounting": (
        "unified_latency_axis.py", ["results/unified_latency_axis.json"],
        ["eq:mac-crossover"]),
    "Hidden-activation ablation (post-thesis)": (
        "hidden_activation_ablation.py", ["results/hidden_activation_ablation.json"],
        ["none in the thesis; defense backup slide only"]),
    # Post-submission DFE study. None of it is in the thesis; it backs deck v24
    # and the standalone supplement. See supplementary/dfe_study/README.md.
    "DFE study: fixed ISI": (
        "supplementary/dfe_study/RelayNet_DFE_simulation.py",
        ["supplementary/dfe_study/RelayNet_DFE_results.csv",
         "supplementary/dfe_study/RelayNet_DFE_summary.csv"],
        ["deck v24 slides 22, 24", "supplement Table 1"]),
    "DFE study: composite channel": (
        "supplementary/dfe_study/RelayNet_Composite_DFE.py",
        ["supplementary/dfe_study/RelayNet_Composite_DFE_raw.csv",
         "supplementary/dfe_study/RelayNet_Composite_DFE_summary.csv"],
        ["deck v24 slides 23, 24", "supplement Table 2"]),
    "DFE study: composite paired differences": (
        "supplementary/dfe_study/composite_paired.py",
        ["supplementary/dfe_study/RelayNet_Composite_DFE_paired.csv"],
        ["supplement p. S-4 paired interval"]),
    "DFE study: no-training DFE": (
        "supplementary/dfe_study/RelayNet_DFE_NoTraining.py",
        ["supplementary/dfe_study/RelayNet_DFE_NoTraining.csv"],
        ["supplement p. S-5 nominal-ratio control"]),
    "DFE study: robustness sweep": (
        "supplementary/dfe_study/RelayNet_DFE_Robustness.py",
        ["supplementary/dfe_study/RelayNet_Robustness_raw.csv",
         "supplementary/dfe_study/RelayNet_Robustness_summary.csv",
         "supplementary/dfe_study/RelayNet_Robustness_paired.csv"],
        ["deck v24 backup slide 62", "supplement Table 3"]),
    "DFE study: nonlinear DFE control": (
        "supplementary/dfe_study/RelayNet_DFE_Nonlinear_Control.py",
        ["supplementary/dfe_study/RelayNet_Robustness_raw.csv",
         "supplementary/dfe_study/RelayNet_Robustness_summary.csv",
         "supplementary/dfe_study/RelayNet_Robustness_paired.csv"],
        ["deck v24 backup slide 62", "supplement Table 3"]),
    "DFE study: robustness figure": (
        "supplementary/dfe_study/RelayNet_Robustness_Plot.py",
        ["supplementary/dfe_study/RelayNet_Robustness_BER.png"],
        ["deck v24 backup slide 62"]),
    "DFE study: supplement figures": (
        "supplementary/dfe_study/generate_publication_figures.py",
        ["supplementary/dfe_study/publication_figures/linear_isi.pdf",
         "supplementary/dfe_study/publication_figures/pilot_sweep.pdf",
         "supplementary/dfe_study/publication_figures/sensitivity.pdf"],
        ["supplement Figures 1-3"]),
    "DFE study: deck figures (rebuilt)": (
        "supplementary/dfe_study/plot_deck_figures.py",
        ["supplementary/dfe_study/deck_slide22_fixed_isi.png",
         "supplementary/dfe_study/deck_slide23_composite.png"],
        ["deck v25 slides 22, 23"]),
    "DFE study: damped DFE fresh-draw validation": (
        "supplementary/dfe_study/validate_damped_dfe.py",
        ["supplementary/dfe_study/validation_damped_dfe_composite.csv",
         "supplementary/dfe_study/validation_damped_dfe_sweep.csv",
         "supplementary/dfe_study/validation_damped_dfe_summary.json",
         "supplementary/dfe_study/validation_damped_dfe_summary.md"],
        ["pre-registered in e1d8b40", "deck v25 backup 62 and slide 25 notes"]),
    "DFE study: validation note assets": (
        "supplementary/dfe_study/make_validation_note_assets.py",
        ["supplementary/dfe_study/validation_note/fig_blocks.pdf",
         "supplementary/dfe_study/validation_note/fig_grid.pdf",
         "supplementary/dfe_study/validation_note/fig_sweep.pdf",
         "supplementary/dfe_study/validation_note/tab_part_a.tex",
         "supplementary/dfe_study/validation_note/tab_tests.tex",
         "supplementary/dfe_study/validation_note/tab_sweep.tex",
         "supplementary/dfe_study/validation_note/values.tex"],
        ["validation note Figures 1-3", "validation note Tables 1-3 and in-text numbers"]),
    "DFE study: deck backup figure (fresh draw)": (
        "supplementary/dfe_study/plot_deck_backup_validation.py",
        ["supplementary/dfe_study/deck_backup_fresh_draw.png"],
        ["deck v26 hidden backup 63"]),
    "DFE study: low-SNR check (0 and 5 dB)": (
        "supplementary/dfe_study/dfe_low_snr.py",
        ["supplementary/dfe_study/dfe_low_snr_composite.csv",
         "supplementary/dfe_study/dfe_low_snr_isi.csv",
         "supplementary/dfe_study/dfe_low_snr_summary.json",
         "supplementary/dfe_study/dfe_low_snr_summary.md"],
        ["protocol committed in 4309725", "DFE paper low-SNR section"]),
    "DFE study: review checks (relay BER, analytic DFE, PC-MLP, oracles, fixed effective SNR)": (
        "supplementary/dfe_study/review_checks.py",
        ["supplementary/dfe_study/review_checks_part_r.csv",
         "supplementary/dfe_study/review_checks_part_s.csv",
         "supplementary/dfe_study/review_checks_summary.json",
         "supplementary/dfe_study/review_checks_summary.md"],
        ["protocol committed in 446435a", "IEEE paper Sections IV and VII"]),
    "DFE study: second-round review checks (20 seeds, TOST, ablation, saturation tail, unseen families)": (
        "supplementary/dfe_study/review_checks_2.py",
        ["supplementary/dfe_study/review_checks_2_part_e.csv",
         "supplementary/dfe_study/review_checks_2_part_t.csv",
         "supplementary/dfe_study/review_checks_2_part_g.csv",
         "supplementary/dfe_study/review_checks_2_summary.json",
         "supplementary/dfe_study/review_checks_2_summary.md"],
        ["protocol committed in 58f57a5", "IEEE paper Sections IV and VII"]),
    "DFE study: second-round review paper assets": (
        "supplementary/dfe_study/make_review2_assets.py",
        ["supplementary/dfe_study/paper/review2_values.tex",
         "supplementary/dfe_study/paper/tab_review2_tests.tex",
         "supplementary/dfe_study/paper/tab_review2_ablation.tex",
         "supplementary/dfe_study/paper/tab_review2_tail.tex",
         "supplementary/dfe_study/paper/tab_review2_ood.tex",
         "supplementary/dfe_study/paper/fig_review2_seeds.pdf",
         "supplementary/dfe_study/paper/fig_review2_tail.pdf"],
        ["IEEE paper Sections IV and VII"]),
    # Second implementation (NumPy, branch chatgpt/ieee-saturation-revision, merged 2026-12-17).
    "DFE study, second implementation: 20 paired fits and frozen transfer": (
        "supplementary/dfe_study/transfer/study.py",
        ["supplementary/dfe_study/transfer/counts.csv"] + ["supplementary/dfe_study/transfer/models/%d.npz" % s for s in range(4101, 4121)],
        ["protocol committed in b7631e1", "IEEE paper Section VII-E"]),
    "DFE study, second implementation: transfer analysis": (
        "supplementary/dfe_study/transfer/analyze.py",
        ["supplementary/dfe_study/transfer/summary.csv", "supplementary/dfe_study/transfer/seeds.csv", "supplementary/dfe_study/transfer/transfer_rows.tex",
         "supplementary/dfe_study/transfer/transfer.pdf", "supplementary/dfe_study/transfer/transfer.png"],
        ["IEEE paper Table X and Fig. 9"]),
    "DFE study, second implementation: memory-length grid": (
        "supplementary/dfe_study/transfer/memory.py",
        ["supplementary/dfe_study/transfer/memory_counts.csv.gz"],
        ["protocol committed in 3620946", "IEEE paper Section VII-F"]),
    "DFE study, second implementation: multipath Doppler grid": (
        "supplementary/dfe_study/transfer/mobility.py",
        ["supplementary/dfe_study/transfer/mobility_counts.csv.gz", "supplementary/dfe_study/transfer/correlation.csv"],
        ["protocol committed in a22f01a", "IEEE paper Section VII-F"]),
    "DFE study, second implementation: memory and mobility summary": (
        "supplementary/dfe_study/transfer/dynamic_summary.py",
        ["supplementary/dfe_study/transfer/memory_summary.csv", "supplementary/dfe_study/transfer/memory_rows.tex", "supplementary/dfe_study/transfer/mobility_summary.csv",
         "supplementary/dfe_study/transfer/mobility_rows.tex", "supplementary/dfe_study/transfer/dynamics.pdf", "supplementary/dfe_study/transfer/dynamics.png"],
        ["Supplementary Tables S12, S13 and Fig. S7"]),
    "DFE study, second implementation: continuous phase tracking": (
        "supplementary/dfe_study/transfer/tracking.py",
        ["supplementary/dfe_study/transfer/tracking_counts.csv.gz"],
        ["protocol committed in f54cd38", "IEEE paper Section VII-G"]),
    "DFE study, second implementation: refits on mobility data": (
        "supplementary/dfe_study/transfer/refit.py",
        ["supplementary/dfe_study/transfer/refit_counts.csv.gz"] + ["supplementary/dfe_study/transfer/tracked_models/%d.npz" % i for i in range(20)],
        ["protocol committed in 5a51ba7", "IEEE paper Section VII-G"]),
    "DFE study, second implementation: tracking and refit summary": (
        "supplementary/dfe_study/transfer/tracking_report.py",
        ["supplementary/dfe_study/transfer/tracking_results.csv", "supplementary/dfe_study/transfer/refit_results.csv", "supplementary/dfe_study/transfer/tracking_rows.tex",
         "supplementary/dfe_study/transfer/tracking_delta.tex", "supplementary/dfe_study/transfer/phase_tracking.pdf", "supplementary/dfe_study/transfer/phase_tracking.png"],
        ["IEEE paper Fig. 10", "Supplementary Tables S14, S15"]),
    # Study D2 follow-ups (branch chatgpt/ieee-saturation-revision, commits 8fbdef0..13b0bb4, merged
    # 2026-12-18). Each commit holds scripts and results together; see transfer200/README.md.
    "Study D2: 200 paired training runs, frozen transfer": (
        "supplementary/dfe_study/transfer200/study.py",
        ["supplementary/dfe_study/transfer200/fits.npz", "supplementary/dfe_study/transfer200/errors_0_0.npz", "supplementary/dfe_study/transfer200/errors_0_1.npz", "supplementary/dfe_study/transfer200/errors_5_0.npz", "supplementary/dfe_study/transfer200/errors_5_1.npz", "supplementary/dfe_study/transfer200/errors_10_0.npz", "supplementary/dfe_study/transfer200/errors_10_1.npz", "supplementary/dfe_study/transfer200/errors_20_0.npz", "supplementary/dfe_study/transfer200/errors_20_1.npz"],
        ["transfer200/PROTOCOL.md (8fbdef0)", "IEEE paper Section VII-E and Table VIII"]),
    "Study D2: 200-run transfer analysis": (
        "supplementary/dfe_study/transfer200/analyze.py",
        ["supplementary/dfe_study/transfer200/summary.csv", "supplementary/dfe_study/transfer200/seeds.csv", "supplementary/dfe_study/transfer200/transfer_rows.tex", "supplementary/dfe_study/transfer200/snr_rows.tex", "supplementary/dfe_study/transfer200/transfer.pdf", "supplementary/dfe_study/transfer200/transfer.png"],
        ["IEEE paper Table VIII", "Supplementary Table S24"]),
    "Study D2: reference sweep below 10 dB": (
        "supplementary/dfe_study/transfer200/bounds_sweep.py",
        ["supplementary/dfe_study/transfer200/reference_1.npz", "supplementary/dfe_study/transfer200/reference_2.npz", "supplementary/dfe_study/transfer200/reference_3.npz", "supplementary/dfe_study/transfer200/reference_4.npz", "supplementary/dfe_study/transfer200/reference_6.npz", "supplementary/dfe_study/transfer200/reference_7.npz", "supplementary/dfe_study/transfer200/reference_8.npz", "supplementary/dfe_study/transfer200/reference_9.npz"],
        ["exploratory; IEEE paper Fig. 7"]),
    "Study D2: reference sweep 12-20 dB (packed)": (
        "supplementary/dfe_study/transfer200/compare_bounds.py",
        ["supplementary/dfe_study/transfer200/extended_12.npz", "supplementary/dfe_study/transfer200/extended_14.npz", "supplementary/dfe_study/transfer200/extended_16.npz", "supplementary/dfe_study/transfer200/extended_18.npz", "supplementary/dfe_study/transfer200/extended_20.npz", "supplementary/dfe_study/transfer200/BER_bounds.csv", "supplementary/dfe_study/transfer200/BER_bounds.pdf", "supplementary/dfe_study/transfer200/BER_bounds.png"],
        ["exploratory; IEEE paper Fig. 7", "Supplementary Section S12"]),
    "Study D2: gain decomposition": (
        "supplementary/dfe_study/transfer200/gain.py",
        ["supplementary/dfe_study/transfer200/gain_decomposition.csv", "supplementary/dfe_study/transfer200/gain_decomposition.pdf", "supplementary/dfe_study/transfer200/gain_decomposition.png"],
        ["IEEE paper Proposition 2 check and Fig. 8"]),
    "Study D2: SNR savings, sensitivity and held-out summary": (
        "supplementary/dfe_study/transfer200/sensitivity.py",
        ["supplementary/dfe_study/transfer200/snr_savings.csv", "supplementary/dfe_study/transfer200/hop_sensitivity.csv", "supplementary/dfe_study/transfer/heldout_summary.csv"],
        ["exploratory; IEEE paper Sections VII-E (required SNR) and VII-G (unseen profiles)"]),
    "Study D2: held-out mobility profiles": (
        "supplementary/dfe_study/transfer/heldout.py",
        ["supplementary/dfe_study/transfer/heldout_fits.npz", "supplementary/dfe_study/transfer/heldout_counts.csv.gz"],
        ["exploratory; IEEE paper Section VII-G"]),
    "Study D2: two-hop nonlinear cascades": (
        "supplementary/dfe_study/transfer200/cascade.py",
        ["supplementary/dfe_study/transfer200/cascade_0.npz", "supplementary/dfe_study/transfer200/cascade_5.npz", "supplementary/dfe_study/transfer200/cascade_10.npz", "supplementary/dfe_study/transfer200/cascade_20.npz"],
        ["exploratory; IEEE paper Section VII-F"]),
    "Study D2: two-hop cascades, fresh 20 dB blocks": (
        "supplementary/dfe_study/transfer200/cascade_fresh.py",
        ["supplementary/dfe_study/transfer200/cascade_fresh.npz"],
        ["exploratory; Supplementary Section S13"]),
    "Study D2: cascade summary": (
        "supplementary/dfe_study/transfer200/cascade_report.py",
        ["supplementary/dfe_study/transfer200/cascade_summary.csv", "supplementary/dfe_study/transfer200/cascade.pdf", "supplementary/dfe_study/transfer200/cascade.png"],
        ["IEEE paper Fig. 9", "Supplementary Table S13"]),
    "Study D2: nonlinear Viterbi on both hops": (
        "supplementary/dfe_study/transfer200/nonlinear_viterbi.py",
        ["supplementary/dfe_study/transfer200/viterbi_0.npz", "supplementary/dfe_study/transfer200/viterbi_5.npz", "supplementary/dfe_study/transfer200/viterbi_10.npz", "supplementary/dfe_study/transfer200/viterbi_20.npz", "supplementary/dfe_study/transfer200/viterbi_fresh.npz"],
        ["exploratory; IEEE paper Table IX and abstract (35.8%)"]),
    "Study D2: nonlinear Viterbi summary": (
        "supplementary/dfe_study/transfer200/viterbi_report.py",
        ["supplementary/dfe_study/transfer200/viterbi_summary.csv", "supplementary/dfe_study/transfer200/viterbi.pdf", "supplementary/dfe_study/transfer200/viterbi.png"],
        ["IEEE paper Table IX", "Supplementary Section S14"]),
    "Study D2: imperfect channel estimates": (
        "supplementary/dfe_study/transfer200/partial_csi.py",
        ["supplementary/dfe_study/transfer200/csi_0.npz", "supplementary/dfe_study/transfer200/csi_5.npz", "supplementary/dfe_study/transfer200/csi_10.npz", "supplementary/dfe_study/transfer200/csi_20.npz", "supplementary/dfe_study/transfer200/csi_fresh.npz"],
        ["exploratory; IEEE paper Section VII-F"]),
    "Study D2: imperfect channel estimates summary": (
        "supplementary/dfe_study/transfer200/csi_report.py",
        ["supplementary/dfe_study/transfer200/partial_csi.csv", "supplementary/dfe_study/transfer200/partial_csi.pdf", "supplementary/dfe_study/transfer200/partial_csi.png"],
        ["IEEE paper Fig. 10", "Supplementary Section S15"]),
    "Study D2: stress tests": (
        "supplementary/dfe_study/transfer200/stress.py",
        ["supplementary/dfe_study/transfer200/stress_0.npz", "supplementary/dfe_study/transfer200/stress_5.npz", "supplementary/dfe_study/transfer200/stress_10.npz", "supplementary/dfe_study/transfer200/stress_20.npz"],
        ["exploratory; IEEE paper Section VII-F"]),
    "Study D2: stress-test summary": (
        "supplementary/dfe_study/transfer200/stress_report.py",
        ["supplementary/dfe_study/transfer200/stress_summary.csv", "supplementary/dfe_study/transfer200/stress.pdf", "supplementary/dfe_study/transfer200/stress.png"],
        ["Supplementary Section S16"]),
    "Study D2: CPU timing, stress receivers": (
        "supplementary/dfe_study/transfer200/stress_timing.py",
        ["supplementary/dfe_study/transfer200/stress_timing.csv"],
        ["IEEE paper Section VIII (21.3 and 216.8 ns per symbol)"]),
    "Study D2: decision-directed adaptation": (
        "supplementary/dfe_study/transfer200/adapt.py",
        ["supplementary/dfe_study/transfer200/adapt_0.npz", "supplementary/dfe_study/transfer200/adapt_5.npz", "supplementary/dfe_study/transfer200/adapt_10.npz", "supplementary/dfe_study/transfer200/adapt_20.npz"],
        ["exploratory; IEEE paper Section IX"]),
    "Study D2: decision-directed adaptation summary and timing": (
        "supplementary/dfe_study/transfer200/adapt_report.py",
        ["supplementary/dfe_study/transfer200/adapt_summary.csv", "supplementary/dfe_study/transfer200/adapt_time.csv"],
        ["IEEE paper Sections VIII and IX (2.2 times)", "Supplementary Section S17"]),
    "Study D2: eight propagation profiles on both hops (packed counts)": (
        "supplementary/dfe_study/transfer200/mobile_pack.py",
        ["supplementary/dfe_study/transfer200/mob_counts.npz", "supplementary/dfe_study/transfer200/phase_counts.npz"],
        ["exploratory; IEEE paper Section VII-G"]),
    "Study D2: mobility summary": (
        "supplementary/dfe_study/transfer200/mobile_report.py",
        ["supplementary/dfe_study/transfer200/mobile_summary.csv", "supplementary/dfe_study/transfer200/mobile_summary_paired.csv", "supplementary/dfe_study/transfer200/mobile.pdf", "supplementary/dfe_study/transfer200/mobile.png"],
        ["IEEE paper Fig. 11", "Supplementary Section S18"]),
    "Study D2: CPU timing, mobility receivers": (
        "supplementary/dfe_study/transfer200/mobile_check.py",
        ["supplementary/dfe_study/transfer200/mobile_time.csv"],
        ["Supplementary Table S18 (last row)"]),
    "Streaming relay, NR slot deadlines: batch reference counts (trials 400-599, 14 dB)": (
        "supplementary/dfe_study/streaming/compact_factory.py", ["supplementary/dfe_study/streaming/factory_46.csv"],
        ["exploratory; not in the paper or thesis"]),
    "Streaming relay, NR slot deadlines: traces, author's host": (
        "supplementary/dfe_study/streaming/run_stream.py", ["supplementary/dfe_study/streaming/stream_results.csv", "supplementary/dfe_study/streaming/stream_frames.csv"],
        ["exploratory; not in the paper or thesis"]),
    "Streaming relay, NR slot deadlines: traces, session-container rerun": (
        "supplementary/dfe_study/streaming/run_stream.py", ["supplementary/dfe_study/streaming/rerun_container/stream_results.csv", "supplementary/dfe_study/streaming/rerun_container/stream_frames.csv"],
        ["exploratory; VERIFY.md"]),
    "Streaming relay, NR slot deadlines: deadline tables, author's host": (
        "supplementary/dfe_study/streaming/nr_budget.py", ["supplementary/dfe_study/streaming/nr_summary.csv", "supplementary/dfe_study/streaming/pipeline_30.csv", "supplementary/dfe_study/streaming/pipeline_120.csv"],
        ["exploratory; author's result tables"]),
    "Streaming relay, NR slot deadlines: deadline tables, session-container rerun": (
        "supplementary/dfe_study/streaming/nr_budget.py", ["supplementary/dfe_study/streaming/rerun_container/nr_summary.csv", "supplementary/dfe_study/streaming/rerun_container/pipeline_30.csv", "supplementary/dfe_study/streaming/rerun_container/pipeline_120.csv"],
        ["exploratory; VERIFY.md"]),
    "Streaming relay: detection vs timing on two hosts": (
        "supplementary/dfe_study/streaming/decompose.py", ["supplementary/dfe_study/streaming/decompose_summary.csv", "supplementary/dfe_study/streaming/decompose_paired.csv"],
        ["exploratory; VERIFY.md"]),
    "Streaming relay: ten timing repetitions on one host": (
        "supplementary/dfe_study/streaming/repeat_timing.py",
        ["supplementary/dfe_study/streaming/repeat_timing_trials.csv.gz", "supplementary/dfe_study/streaming/repeat_timing_runs.csv", "supplementary/dfe_study/streaming/repeat_timing_summary.csv"],
        ["exploratory; VERIFY.md"]),
    "Streaming relay: new-seed replication, trials 600-2599 (protocol c1362e51)": (
        "supplementary/dfe_study/streaming/new_seeds.py",
        ["supplementary/dfe_study/streaming/new_seeds_trials.csv.gz", "supplementary/dfe_study/streaming/new_seeds_runs.csv", "supplementary/dfe_study/streaming/new_seeds_summary.csv"],
        ["exploratory; VERIFY.md"]),
    "Streaming relay: new-seed replication, post hoc BER": (
        "supplementary/dfe_study/streaming/new_seeds_posthoc.py", ["supplementary/dfe_study/streaming/new_seeds_posthoc.csv"],
        ["exploratory, post hoc; VERIFY.md"]),
    "Streaming relay: per-frame errors, trials 600-2599 (batch decoding)": (
        "supplementary/dfe_study/streaming/frame_errors.py", ["supplementary/dfe_study/streaming/frames_600_2599.npz"],
        ["exploratory; input to sim_timing.py"]),
    "Streaming relay: simulated timing (operation counts, model processor)": (
        "supplementary/dfe_study/streaming/sim_timing.py",
        ["supplementary/dfe_study/streaming/sim_timing_ops.csv", "supplementary/dfe_study/streaming/sim_timing_thresholds.csv", "supplementary/dfe_study/streaming/sim_timing_grid.csv", "supplementary/dfe_study/streaming/sim_timing_detection.csv"],
        ["exploratory; VERIFY.md"]),
    "Streaming relay: equal-cost neural receiver, 2 tanh units x 22 inputs (protocol 68cbff93)": (
        "supplementary/dfe_study/streaming/small_net.py",
        ["supplementary/dfe_study/streaming/small_net_selection.csv", "supplementary/dfe_study/streaming/small_net_frames_600_2599.npz", "supplementary/dfe_study/streaming/small_net_summary.csv", "supplementary/dfe_study/streaming/small_net_runs.csv", "supplementary/dfe_study/streaming/small_net_timing.csv"],
        ["exploratory; VERIFY.md"]),
    "Streaming relay: equal-cost neural receiver, post hoc (layout F, 22-input DFE)": (
        "supplementary/dfe_study/streaming/small_net_posthoc.py", ["supplementary/dfe_study/streaming/small_net_posthoc.csv"],
        ["exploratory, post hoc; VERIFY.md"]),
    "Streaming relay: why the DFE does better with fewer inputs, trials 2600-4599 (protocol c9638037)": (
        "supplementary/dfe_study/streaming/dfe_inputs.py",
        ["supplementary/dfe_study/streaming/dfe_inputs_frames.npz", "supplementary/dfe_study/streaming/dfe_inputs_variants.csv", "supplementary/dfe_study/streaming/dfe_inputs_tests.csv", "supplementary/dfe_study/streaming/dfe_inputs_position.csv"],
        ["exploratory; VERIFY.md"]),
    "Streaming relay: neural receivers vs the 22-input DFE, steps tuned per Doppler (protocol 30ef7c33)": (
        "supplementary/dfe_study/streaming/tuned_steps.py",
        ["supplementary/dfe_study/streaming/tuned_steps_frames.npz", "supplementary/dfe_study/streaming/tuned_steps_curves.csv", "supplementary/dfe_study/streaming/tuned_steps_choice.csv", "supplementary/dfe_study/streaming/tuned_steps_summary.csv", "supplementary/dfe_study/streaming/tuned_steps_tests.csv"],
        ["exploratory; VERIFY.md"]),
    "Streaming relay: tuned-step comparison at every SNR 0-20 dB (protocol 8eca7ce4)": (
        "supplementary/dfe_study/streaming/snr_sweep.py",
        ["supplementary/dfe_study/streaming/snr_sweep_tuning.csv", "supplementary/dfe_study/streaming/snr_sweep_test.npz", "supplementary/dfe_study/streaming/snr_sweep_summary.csv", "supplementary/dfe_study/streaming/snr_sweep_tests.csv"],
        ["exploratory; VERIFY.md"]),
    "Streaming relay: SNR sweep figure": (
        "supplementary/dfe_study/streaming/snr_sweep_plot.py", ["supplementary/dfe_study/streaming/snr_sweep.png"],
        ["exploratory; VERIFY.md"]),
    "Streaming relay: smallest transformer encoder, with and without mask": (
        "supplementary/dfe_study/streaming/tiny_transformer.py",
        ["supplementary/dfe_study/streaming/tiny_transformer_tuning.csv", "supplementary/dfe_study/streaming/tiny_transformer_frames.npz", "supplementary/dfe_study/streaming/tiny_transformer_summary.csv", "supplementary/dfe_study/streaming/tiny_transformer_tests.csv"],
        ["exploratory; VERIFY.md"]),
    "Streaming relay: smallest LSTM block, one-directional and bidirectional": (
        "supplementary/dfe_study/streaming/tiny_lstm.py",
        ["supplementary/dfe_study/streaming/tiny_lstm_tuning.csv", "supplementary/dfe_study/streaming/tiny_lstm_frames.npz", "supplementary/dfe_study/streaming/tiny_lstm_summary.csv", "supplementary/dfe_study/streaming/tiny_lstm_tests.csv"],
        ["exploratory; VERIFY.md"]),
    "Streaming relay: IEEE paper tables, macros and figure": (
        "supplementary/dfe_study/streaming/paper_assets.py",
        ["paper/ieee/figures/stream_values.tex", "paper/ieee/figures/stream_table.tex", "paper/ieee/figures/stream_tests.tex", "paper/ieee/figures/stream_timing.tex", "paper/ieee/figures/stream_snr.pdf"],
        ["IEEE paper R2: Section X-B, Table XIV; Supplementary Section S26, Tables S43-S44, Fig. S24"]),
    "Stronger relays on the saturated channel: uncoded and coded tests (protocol 68256490 in relaynet2)": (
        "supplementary/dfe_study/strong_relays/m2_strong_relays/scripts/evaluate.py",
        [*("supplementary/dfe_study/strong_relays/m2_strong_relays/counts/uncoded_test_snr%d.npz" % s for s in (5, 10, 15)),
         *("supplementary/dfe_study/strong_relays/m2_strong_relays/counts/coded_test_snr%d.npz" % s for s in (3, 4, 5, 6, 7))],
        ["IEEE paper Section VI-E, Supplementary Section S27"]),
    "Stronger relays: pooled results and paired intervals": (
        "supplementary/dfe_study/strong_relays/m2_strong_relays/scripts/analyse.py",
        ["supplementary/dfe_study/strong_relays/m2_strong_relays/results/" + f for f in ("summary.csv", "contrasts.csv", "per_family.csv")],
        ["IEEE paper Tables VII-VIII, Supplementary Tables S45-S46"]),
    "Stronger relays: stored numbers and time": (
        "supplementary/dfe_study/strong_relays/m2_strong_relays/scripts/cost.py", ["supplementary/dfe_study/strong_relays/m2_strong_relays/results/cost.csv"],
        ["IEEE paper Table VII, Supplementary Table S47"]),
    "Stronger relays: IEEE paper tables, macros and figure": (
        "supplementary/dfe_study/strong_relays/paper_assets.py",
        ["paper/ieee/figures/strong_" + f for f in ("values.tex", "uncoded.tex", "coded.tex", "families.tex", "contrasts.tex", "cost.tex", "relays.pdf")],
        ["IEEE paper Section VI-E, Tables VII-VIII; Supplementary Section S27, Tables S45-S47, Fig. S25"]),
    "Unfamiliar channels: receiver settings": (
        "supplementary/dfe_study/strong_relays/m3_unfamiliar/scripts/prepare.py", ["supplementary/dfe_study/strong_relays/m3_unfamiliar/results/preparation_snr%d.json" % s for s in (10, 15)],
        ["IEEE paper Supplementary Section S28"]),
    "Unfamiliar channels: two-hop block counts": (
        "supplementary/dfe_study/strong_relays/m3_unfamiliar/scripts/evaluate.py", ["supplementary/dfe_study/strong_relays/m3_unfamiliar/counts/test_snr%d.npz" % s for s in (10, 15)],
        ["IEEE paper Section VI-E, Supplementary Section S28"]),
    "Unfamiliar channels: pooled results and paired intervals": (
        "supplementary/dfe_study/strong_relays/m3_unfamiliar/scripts/analyse.py", ["supplementary/dfe_study/strong_relays/m3_unfamiliar/results/" + f for f in ("summary.csv", "contrasts.csv", "verdict.json")],
        ["IEEE paper Section VI-E, Supplementary Tables S48-S49"]),
    "Unfamiliar channels: IEEE paper tables, macros and figure": (
        "supplementary/dfe_study/strong_relays/unfamiliar_assets.py",
        ["paper/ieee/figures/unfamiliar" + f for f in ("_values.tex", "_contrasts.tex", "_ber.tex", ".pdf")],
        ["IEEE paper Section VI-E; Supplementary Section S28, Tables S48-S49, Fig. S26"]),
    "IEEE paper: research web page": (
        "paper/ieee/site/build_site.py",
        ["docs/index.html", "docs/figures/ber_bounds.png", "docs/figures/coded.png",
         "docs/figures/robot_route.png", "docs/figures/qos_front.png", "docs/figures/stream_snr.png",
         "docs/paper/main.pdf", "docs/paper/supplementary.pdf"],
        ["docs/ (GitHub Pages); build_site.py --check detects a page older than the paper"]),
    "DFE study: secondary analyses of the first review checks": (
        "paper/ieee/secondary.py",
        ["paper/ieee/figures/secondary.tex", "paper/ieee/figures/seed_rows.tex",
         "paper/ieee/figures/sat_rows.tex", "paper/ieee/figures/block_tail.pdf",
         "paper/ieee/figures/relay_comparison.pdf", "paper/ieee/figures/saturation_sweep.pdf",
         "paper/ieee/figures/saturation_sweep.png"],
        ["IEEE paper Fig. 7 (saturation_sweep.pdf) and the \\sec macros of Section VII"]),
    "DFE study: review-check paper assets": (
        "supplementary/dfe_study/make_review_assets.py",
        ["supplementary/dfe_study/paper/review_values.tex",
         "supplementary/dfe_study/paper/tab_review_composite.tex",
         "supplementary/dfe_study/paper/tab_review_saturation.tex",
         "supplementary/dfe_study/paper/fig_review_relay.pdf"],
        ["IEEE paper Fig. relay BER, Tables composite and saturation, \\rv macros"]),
    "DFE study: LS DFE fitted feedback (Section VI)": (
        "supplementary/dfe_study/ls_feedback.py",
        ["supplementary/dfe_study/ls_feedback.csv"],
        ["\\rvLsFb macros via make_review_assets.py (IEEE paper Section VI-B, Study D)"]),
    # Section VIII of the IEEE paper (long multipath, coded service, factories, CA02). These were
    # committed with their scripts in relaynet2-paper's first commit (9f578d8) but had no rows.
    "Section VIII: count archives of the long-multipath runs": (
        "supplementary/dfe_study/transfer200/experiments_pack.py",
        ["supplementary/dfe_study/transfer200/experiments_training.zip", "supplementary/dfe_study/transfer200/experiments_urban.zip", "supplementary/dfe_study/transfer200/experiments_teaching.zip"],
        ["count archives read by operating.py, coded_margin.py, svc_report.py and small_report.py"]),
    "Letter: linearity test, offline networks": (
        "supplementary/dfe_study/letter_control/offline.py", ["supplementary/dfe_study/letter_control/offline.csv"], ["Supplementary Section S30; supplementary/dfe_study/letter_control/README.md"]),
    "Letter: linearity test, online training on the reference channel": (
        "supplementary/dfe_study/letter_control/online.py", ["supplementary/dfe_study/letter_control/online.csv", "supplementary/dfe_study/letter_control/online_tuning.csv"], ["Supplementary Section S30; supplementary/dfe_study/letter_control/README.md"]),
    "Letter: update rule or amount of training": (
        "supplementary/dfe_study/letter_control/amount.py", ["supplementary/dfe_study/letter_control/amount_family.csv", "supplementary/dfe_study/letter_control/amount_family_tuning.csv", "supplementary/dfe_study/letter_control/amount_own.csv", "supplementary/dfe_study/letter_control/amount_own_tuning.csv"], ["Supplementary Section S30; supplementary/dfe_study/letter_control/README.md"]),
    "Letter: tanh output in the online rule": (
        "supplementary/dfe_study/letter_control/output.py", ["supplementary/dfe_study/letter_control/output_family.csv", "supplementary/dfe_study/letter_control/output_family_tuning.csv", "supplementary/dfe_study/letter_control/output_own.csv", "supplementary/dfe_study/letter_control/output_own_tuning.csv"], ["Supplementary Section S30; supplementary/dfe_study/letter_control/README.md"]),
    "Letter: second channel type": (
        "supplementary/dfe_study/letter_control/second.py", ["supplementary/dfe_study/letter_control/second_family.csv", "supplementary/dfe_study/letter_control/second_family_tuning.csv", "supplementary/dfe_study/letter_control/second_own.csv", "supplementary/dfe_study/letter_control/second_own_tuning.csv"], ["Supplementary Section S30; supplementary/dfe_study/letter_control/README.md"]),
    "Letter: tuned retest on both channel types": (
        "supplementary/dfe_study/letter_control/retest.py", ["supplementary/dfe_study/letter_control/retest_first_family.csv", "supplementary/dfe_study/letter_control/retest_first_family_tuning.csv", "supplementary/dfe_study/letter_control/retest_first_own.csv", "supplementary/dfe_study/letter_control/retest_first_own_tuning.csv", "supplementary/dfe_study/letter_control/retest_second_family.csv", "supplementary/dfe_study/letter_control/retest_second_family_tuning.csv", "supplementary/dfe_study/letter_control/retest_second_own.csv", "supplementary/dfe_study/letter_control/retest_second_own_tuning.csv"], ["Supplementary Section S30; supplementary/dfe_study/letter_control/README.md"]),
    "Letter: gain search, attempt 1": ("supplementary/dfe_study/letter_gain/explore1.py", ["supplementary/dfe_study/letter_gain/explore1.csv"], ["not in the article; supplementary/dfe_study/letter_gain/SEARCH.md"]),
    "Letter: gain search, attempt 2": ("supplementary/dfe_study/letter_gain/explore2.py", ["supplementary/dfe_study/letter_gain/explore2.csv"], ["not in the article; supplementary/dfe_study/letter_gain/SEARCH.md"]),
    "Letter: gain search, attempt 3": ("supplementary/dfe_study/letter_gain/explore3.py", ["supplementary/dfe_study/letter_gain/explore3.csv"], ["not in the article; supplementary/dfe_study/letter_gain/SEARCH.md"]),
    "Letter: gain search, attempt 4": ("supplementary/dfe_study/letter_gain/explore4.py", ["supplementary/dfe_study/letter_gain/explore4.csv"], ["not in the article; supplementary/dfe_study/letter_gain/SEARCH.md"]),
    "Letter: gain search, attempt 5": ("supplementary/dfe_study/letter_gain/explore5.py", ["supplementary/dfe_study/letter_gain/explore5.csv"], ["not in the article; supplementary/dfe_study/letter_gain/SEARCH.md"]),
    "Letter: gain with an interferer, confirmation": (
        "supplementary/dfe_study/letter_gain/explore6.py", ["supplementary/dfe_study/letter_gain/gain_dev.csv", "supplementary/dfe_study/letter_gain/gain_confirm.csv", "supplementary/dfe_study/letter_gain/gain_confirm_differences.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: gain with an interferer, SNR sweep": (
        "supplementary/dfe_study/letter_gain/sweep.py", ["supplementary/dfe_study/letter_gain/sweep.csv", "supplementary/dfe_study/letter_gain/sweep_tuning.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: two links sharing a channel": (
        "supplementary/dfe_study/letter_gain/share.py", ["supplementary/dfe_study/letter_gain/share.csv", "supplementary/dfe_study/letter_gain/share_tuning.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: gain with an interferer, 20,000 frames per SNR": (
        "supplementary/dfe_study/letter_gain/mc.py", ["supplementary/dfe_study/letter_gain/mc.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: whole-frame recurrent receiver, CPU set": (
        "supplementary/dfe_study/letter_gain/gru_eval.py", ["supplementary/dfe_study/letter_gain/gru_cpu_share.csv", "supplementary/dfe_study/letter_gain/gru_cpu_sweep.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: whole-frame recurrent receiver, T4 set": (
        "supplementary/dfe_study/letter_gain/gru_eval.py", ["supplementary/dfe_study/letter_gain/gru_t4_share.csv", "supplementary/dfe_study/letter_gain/gru_t4_sweep.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: equal arithmetic, T4 set": (
        "supplementary/dfe_study/letter_gain/fair.py", ["supplementary/dfe_study/letter_gain/fair_t4.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: smallest budget at other SNRs": (
        "supplementary/dfe_study/letter_gain/fair_snr.py", ["supplementary/dfe_study/letter_gain/fair_snr_tuning.csv", "supplementary/dfe_study/letter_gain/fair_snr.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: saturation, capacity and other channels": (
        "supplementary/dfe_study/letter_gain/fair_more.py", ["supplementary/dfe_study/letter_gain/fair_more_tuning.csv", "supplementary/dfe_study/letter_gain/fair_more.csv", "supplementary/dfe_study/letter_gain/fair_more_capacity.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: wide training": (
        "supplementary/dfe_study/letter_gain/gru_wide.py", ["supplementary/dfe_study/letter_gain/fair_more_wide.csv", "supplementary/dfe_study/letter_gain/fair_more_wide_capacity.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: equal arithmetic, CPU set": (
        "supplementary/dfe_study/letter_gain/fair.py", ["supplementary/dfe_study/letter_gain/fair_cpu.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: ten trainings at the smallest budget": (
        "supplementary/dfe_study/letter_gain/fair_seeds.py", ["supplementary/dfe_study/letter_gain/fair_seeds.csv", "supplementary/dfe_study/letter_gain/fair_seeds_each.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: online training on known packets": (
        "supplementary/dfe_study/letter_gain/online_test.py", ["supplementary/dfe_study/letter_gain/online_classical.csv", "supplementary/dfe_study/letter_gain/online_network.csv", "supplementary/dfe_study/letter_gain/online_loop.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: online training against classical": (
        "supplementary/dfe_study/letter_gain/online_report.py", ["supplementary/dfe_study/letter_gain/online.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: switching of coefficients, version 2": (
        "supplementary/dfe_study/letter_gain/online_loop2.py", ["supplementary/dfe_study/letter_gain/online_loop2.csv", "supplementary/dfe_study/letter_gain/online_loop2_events.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: trained for the site": (
        "supplementary/dfe_study/letter_gain/site_test.py", ["supplementary/dfe_study/letter_gain/site.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: saturation, classical receiver fitted": (
        "supplementary/dfe_study/letter_gain/fair_fit.py", ["supplementary/dfe_study/letter_gain/fair_fit.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: two receivers in one device": (
        "supplementary/dfe_study/letter_gain/pair.py", ["supplementary/dfe_study/letter_gain/pair.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: energy estimate of the pair": (
        "supplementary/dfe_study/letter_gain/pair_energy.py", ["supplementary/dfe_study/letter_gain/pair_energy.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: instructions on a Cortex-M4": (
        "supplementary/dfe_study/letter_gain/cortex_m4/run.py", ["supplementary/dfe_study/letter_gain/cortex_m4/cortex.csv"] + [f"supplementary/dfe_study/letter_gain/cortex_m4/cortex_{q}.csv" for q in (4, 6, 8, 10, 12)], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: instructions on RISC-V": (
        "supplementary/dfe_study/letter_gain/cortex_m4/run.py", [f"supplementary/dfe_study/letter_gain/cortex_m4/{n}{q}.csv" for n in ("riscv", "riscvsoft") for q in ("", "_4", "_6", "_8", "_10", "_12")], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: fixed-point receivers, decisions": (
        "supplementary/dfe_study/letter_gain/cortex_m4/fixed.py", [f"supplementary/dfe_study/letter_gain/cortex_m4/fixed_{q}.npz" for q in (4, 6, 8, 10, 12)], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: fixed-point receivers, comparisons": (
        "supplementary/dfe_study/letter_gain/cortex_m4/fixed_report.py", ["supplementary/dfe_study/letter_gain/cortex_m4/fixed.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: fixed-point receivers, instructions and cycles": (
        "supplementary/dfe_study/letter_gain/cortex_m4/run.py", [f"supplementary/dfe_study/letter_gain/cortex_m4/{n}{o}{q}.csv" for n in ("m4int", "rv32int", "cv32int", "cv32wait") for o in ("", "_os") for q in ("", "_4", "_6", "_8", "_10", "_12")], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: fixed-point receivers, memory": (
        "supplementary/dfe_study/letter_gain/cortex_m4/sizes.py", ["supplementary/dfe_study/letter_gain/cortex_m4/sizes.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: cycles per instruction of a Cortex-M4": (
        "supplementary/dfe_study/letter_gain/cortex_m4/embench_m4.py", ["supplementary/dfe_study/letter_gain/cortex_m4/embench_m4.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: robot channels in the bandwidth of IoT standards": (
        "supplementary/dfe_study/letter_gain/bandwidth.py", ["supplementary/dfe_study/letter_gain/bandwidth.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: robot route": (
        "supplementary/dfe_study/letter_gain/robot_test.py", ["supplementary/dfe_study/letter_gain/robot.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: one OFDM resource block": (
        "supplementary/dfe_study/letter_gain/3gpp/ofdm.py", ["supplementary/dfe_study/letter_gain/3gpp/ofdm.csv"], ["not in the article; supplementary/dfe_study/letter_gain/SEARCH.md"]),
    "Letter: NB-IoT downlink": (
        "supplementary/dfe_study/letter_gain/3gpp/nb_test.py", ["supplementary/dfe_study/letter_gain/3gpp/nb_10.csv", "supplementary/dfe_study/letter_gain/3gpp/nb_20.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: neural selector on NB-IoT": (
        "supplementary/dfe_study/letter_gain/3gpp/selector_test.py", ["supplementary/dfe_study/letter_gain/3gpp/selector.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: neural selector with a peek into the decoder": (
        "supplementary/dfe_study/letter_gain/3gpp/peek_test.py", ["supplementary/dfe_study/letter_gain/3gpp/peek.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: cycles of the selector and the NB-IoT decoder": (
        "supplementary/dfe_study/letter_gain/3gpp/chip/cost.py", ["supplementary/dfe_study/letter_gain/3gpp/chip/cost_Os.csv", "supplementary/dfe_study/letter_gain/3gpp/chip/cost_O3.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: cycles of the joint attempt": (
        "supplementary/dfe_study/letter_gain/3gpp/chip/joint_cost.py", ["supplementary/dfe_study/letter_gain/3gpp/chip/joint_cost_O3.csv", "supplementary/dfe_study/letter_gain/3gpp/chip/joint_cost_Os.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: cycles of the whole NB-IoT receiver": (
        "supplementary/dfe_study/letter_gain/3gpp/cycles.py", ["supplementary/dfe_study/letter_gain/3gpp/cycles_O3.csv", "supplementary/dfe_study/letter_gain/3gpp/cycles_Os.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: deciders on one scale": (
        "supplementary/dfe_study/letter_gain/3gpp/normalized.py", ["supplementary/dfe_study/letter_gain/3gpp/normalized_O3.csv", "supplementary/dfe_study/letter_gain/3gpp/normalized_Os.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: complete integer receiver with selector": (
        "supplementary/dfe_study/letter_gain/3gpp/chip/rx_test.py", ["supplementary/dfe_study/letter_gain/3gpp/chip/rx_test.csv", "supplementary/dfe_study/letter_gain/3gpp/chip/rx_parts-O3_network.csv", "supplementary/dfe_study/letter_gain/3gpp/chip/rx_parts-Os_network.csv", "supplementary/dfe_study/letter_gain/3gpp/chip/rx_parts-O3_linear.csv", "supplementary/dfe_study/letter_gain/3gpp/chip/rx_parts-Os_linear.csv", "supplementary/dfe_study/letter_gain/3gpp/chip/rx_chip-O3.csv", "supplementary/dfe_study/letter_gain/3gpp/chip/rx_chip-Os.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: RedCap receiver with selector": (
        "supplementary/dfe_study/letter_gain/3gpp/redcap/rc_test.py", ["supplementary/dfe_study/letter_gain/3gpp/redcap/rc_test.csv", "supplementary/dfe_study/letter_gain/3gpp/redcap/rc_chip-O3_16.csv", "supplementary/dfe_study/letter_gain/3gpp/redcap/rc_chip-Os_16.csv", "supplementary/dfe_study/letter_gain/3gpp/redcap/rc_chip-O3_0.csv", "supplementary/dfe_study/letter_gain/3gpp/redcap/rc_chip-Os_0.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: cycles of the RedCap parts": (
        "supplementary/dfe_study/letter_gain/3gpp/redcap/parts.py", ["supplementary/dfe_study/letter_gain/3gpp/redcap/parts-O3.csv", "supplementary/dfe_study/letter_gain/3gpp/redcap/parts-Os.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: NB-IoT deadline of 12 ms": (
        "supplementary/dfe_study/letter_gain/3gpp/chip/deadline_test.py", ["supplementary/dfe_study/letter_gain/3gpp/chip/deadline.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: more than one interfering cell": (
        "supplementary/dfe_study/letter_gain/3gpp/chip/crowd_test.py", ["supplementary/dfe_study/letter_gain/3gpp/chip/crowd.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: NB-IoT with slower program memory": (
        "supplementary/dfe_study/letter_gain/3gpp/chip/wait_test.py", ["supplementary/dfe_study/letter_gain/3gpp/chip/wait.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: RedCap with slower program memory, classical stopping rule": (
        "supplementary/dfe_study/letter_gain/3gpp/redcap/wait_test.py", ["supplementary/dfe_study/letter_gain/3gpp/redcap/wait.csv", "supplementary/dfe_study/letter_gain/3gpp/redcap/stopping.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: RedCap with one HARQ retransmission": (
        "supplementary/dfe_study/letter_gain/3gpp/redcap/harq_test.py", ["supplementary/dfe_study/letter_gain/3gpp/redcap/harq_test.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: cycles of the longer RedCap decoder": (
        "supplementary/dfe_study/letter_gain/3gpp/redcap/harq_parts.py", ["supplementary/dfe_study/letter_gain/3gpp/redcap/harq_parts.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: NB-IoT with one HARQ retransmission": (
        "supplementary/dfe_study/letter_gain/3gpp/chip/harq_test.py", ["supplementary/dfe_study/letter_gain/3gpp/chip/harq_test.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: cycles of the added steps of the second NB-IoT copy": (
        "supplementary/dfe_study/letter_gain/3gpp/chip/harq_parts.py", ["supplementary/dfe_study/letter_gain/3gpp/chip/harq_parts.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: NB-IoT with 1 to 2048 copies": (
        "supplementary/dfe_study/letter_gain/3gpp/chip/rep_test.py", ["supplementary/dfe_study/letter_gain/3gpp/chip/rep_test.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: cycles of the steps for repetitions": (
        "supplementary/dfe_study/letter_gain/3gpp/chip/rep_parts.py", ["supplementary/dfe_study/letter_gain/3gpp/chip/rep_parts.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter, 3GPP: saving of the selector against training steps and blocks": (
        "supplementary/dfe_study/letter_gain/3gpp/chip/learn.py", ["supplementary/dfe_study/letter_gain/3gpp/chip/learn.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter, 3GPP: cycles of the training on the CV32E40P": (
        "supplementary/dfe_study/letter_gain/3gpp/chip/learn_parts.py", ["supplementary/dfe_study/letter_gain/3gpp/chip/learn_parts.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter, 3GPP: saving after paying for the training": (
        "supplementary/dfe_study/letter_gain/3gpp/chip/learn_cost.py", ["supplementary/dfe_study/letter_gain/3gpp/chip/learn_cost.csv", "supplementary/dfe_study/letter_gain/3gpp/chip/learn_ledger.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter, exploration: selector with a memory of earlier outcomes": (
        "supplementary/dfe_study/letter_gain/3gpp/chip/history.py", ["supplementary/dfe_study/letter_gain/3gpp/chip/history.csv"], ["not in the article; supplementary/dfe_study/letter_gain/SEARCH.md"]),
    "Letter, exploration: search started from the last channels": (
        "supplementary/dfe_study/letter_gain/3gpp/chip/warm.py", ["supplementary/dfe_study/letter_gain/3gpp/chip/warm.csv"], ["not in the article; supplementary/dfe_study/letter_gain/SEARCH.md"]),
    "Letter: NB-IoT receiver with a memory of the channels": (
        "supplementary/dfe_study/letter_gain/3gpp/chip/mem_test.py", ["supplementary/dfe_study/letter_gain/3gpp/chip/mem_test.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: control, memory of another moment or device": (
        "supplementary/dfe_study/letter_gain/3gpp/chip/mem_control.py", ["supplementary/dfe_study/letter_gain/3gpp/chip/mem_control.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: cycles of the receiver with memory": (
        "supplementary/dfe_study/letter_gain/3gpp/chip/mem_full.py", ["supplementary/dfe_study/letter_gain/3gpp/chip/mem_parts-O3_linear.csv", "supplementary/dfe_study/letter_gain/3gpp/chip/mem_parts-O3_network.csv", "supplementary/dfe_study/letter_gain/3gpp/chip/mem_parts-Os_linear.csv", "supplementary/dfe_study/letter_gain/3gpp/chip/mem_parts-Os_network.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: complete chip runs with memory": (
        "supplementary/dfe_study/letter_gain/3gpp/chip/mem_chip.py", ["supplementary/dfe_study/letter_gain/3gpp/chip/mem_chip_linear.csv", "supplementary/dfe_study/letter_gain/3gpp/chip/mem_chip_network.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: NB-IoT with stored better starts": (
        "supplementary/dfe_study/letter_gain/3gpp/chip/starts_test.py", ["supplementary/dfe_study/letter_gain/3gpp/chip/starts_test.csv"], ["not in the article; paper/letter/letter.tex, supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: cycles and complete chip runs with stored starts": (
        "supplementary/dfe_study/letter_gain/3gpp/chip/starts_rx.py", ["supplementary/dfe_study/letter_gain/3gpp/chip/starts_parts-O3_linear.csv", "supplementary/dfe_study/letter_gain/3gpp/chip/starts_parts-O3_network.csv", "supplementary/dfe_study/letter_gain/3gpp/chip/starts_chip_linear.csv", "supplementary/dfe_study/letter_gain/3gpp/chip/starts_chip_network.csv"], ["not in the article; paper/letter/letter.tex, supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: eight million packets and ten retrainings on a GPU": (
        "supplementary/dfe_study/letter_gain/3gpp/gpu/big.py", ["supplementary/dfe_study/letter_gain/3gpp/gpu/big_test.csv", "supplementary/dfe_study/letter_gain/3gpp/gpu/big_bins.csv", "supplementary/dfe_study/letter_gain/3gpp/gpu/big_repeat.csv"], ["not in the article; paper/letter/letter.tex, supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: stored starts, network against linear rule at equal reliability": (
        "supplementary/dfe_study/letter_gain/3gpp/chip/starts_linear.py", ["supplementary/dfe_study/letter_gain/3gpp/chip/starts_linear.csv"], ["not in the article; paper/letter/letter.tex, supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: savings with an attempt measured on other blocks": (
        "supplementary/dfe_study/letter_gain/3gpp/chip/starts_cost.py", ["supplementary/dfe_study/letter_gain/3gpp/chip/starts_cost.csv"], ["not in the article; paper/letter/letter.tex, supplementary/dfe_study/letter_gain/README.md"]),
    "More learning: network over four linear looks, confirmation": (
        "supplementary/dfe_study/more_learning/confirm.py", ["supplementary/dfe_study/more_learning/confirm.csv"], ["Section X, Supplementary Section S31; supplementary/dfe_study/more_learning/README.md"]),
    "More learning: cheaper version, extra looks on doubtful frames": (
        "supplementary/dfe_study/more_learning/cheap/confirm.py", ["supplementary/dfe_study/more_learning/cheap/confirm.csv"], ["Section X, Supplementary Section S31; supplementary/dfe_study/more_learning/cheap/README.md"]),
    "More learning: cheaper version over both hops": (
        "supplementary/dfe_study/more_learning/cheap/hops.py", ["supplementary/dfe_study/more_learning/cheap/hops.csv"], ["Section X, Supplementary Section S31; supplementary/dfe_study/more_learning/cheap/README.md"]),
    "More learning: cheaper version, SNR sweep over both hops": (
        "supplementary/dfe_study/more_learning/cheap/sweep.py", ["supplementary/dfe_study/more_learning/cheap/sweep.csv"], ["Section X, Supplementary Section S31; supplementary/dfe_study/more_learning/cheap/README.md"]),
    "Letter: sweep over SIR, eight million packets": (
        "supplementary/dfe_study/letter_gain/3gpp/gpu/sir.py", ["supplementary/dfe_study/letter_gain/3gpp/gpu/sir.csv", "supplementary/dfe_study/letter_gain/3gpp/gpu/sir_mean.csv"], ["not in the article; paper/letter/letter.tex, supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: cells not aligned, known rules, perfect decision": (
        "supplementary/dfe_study/letter_gain/3gpp/real/confirm.py", ["supplementary/dfe_study/letter_gain/3gpp/real/confirm.csv", "supplementary/dfe_study/letter_gain/3gpp/real/sir.csv", "supplementary/dfe_study/letter_gain/3gpp/real/selectors.json", "supplementary/dfe_study/letter_gain/3gpp/real/wasted.csv"], ["not in the article; paper/letter/letter.tex, supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: sweep over the offsets between the cells": (
        "supplementary/dfe_study/letter_gain/3gpp/real/sweep.py", ["supplementary/dfe_study/letter_gain/3gpp/real/sweep.csv"], ["not in the article; paper/letter/letter.tex, supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: receivers with offset correction on the simulated processor": (
        "supplementary/dfe_study/letter_gain/3gpp/real/chip.py", ["supplementary/dfe_study/letter_gain/3gpp/real/parts_nb.csv", "supplementary/dfe_study/letter_gain/3gpp/real/parts_rc.csv", "supplementary/dfe_study/letter_gain/3gpp/real/full_nb_0.csv", "supplementary/dfe_study/letter_gain/3gpp/real/full_nb_1.csv", "supplementary/dfe_study/letter_gain/3gpp/real/full_nb_2.csv", "supplementary/dfe_study/letter_gain/3gpp/real/full_rc_0.csv", "supplementary/dfe_study/letter_gain/3gpp/real/full_rc_1.csv"], ["not in the article; paper/letter/letter.tex, supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: offsets measured by the device on the synchronization signals": (
        "supplementary/dfe_study/letter_gain/3gpp/real/confirm_sync.py", ["supplementary/dfe_study/letter_gain/3gpp/real/confirm_sync.csv", "supplementary/dfe_study/letter_gain/3gpp/real/sir_sync.csv"], ["not in the article; paper/letter/letter.tex, supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: number of synchronization bursts": (
        "supplementary/dfe_study/letter_gain/3gpp/real/sync_sweep.py", ["supplementary/dfe_study/letter_gain/3gpp/real/sync_sweep.csv"], ["not in the article; supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: illustration of the energy from published power figures": (
        "supplementary/dfe_study/letter_gain/3gpp/real/energy.py", ["supplementary/dfe_study/letter_gain/3gpp/real/energy.csv", "supplementary/dfe_study/letter_gain/3gpp/real/budget.csv"], ["not in the article; paper/letter/letter.tex, supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: real checksum, places of the decisions, information rule, faster decoders": (
        "supplementary/dfe_study/letter_gain/3gpp/real/ablate.py", ["supplementary/dfe_study/letter_gain/3gpp/real/ablation.csv", "supplementary/dfe_study/letter_gain/3gpp/real/decoder_cost.csv"], ["not in the article; paper/letter/letter.tex, supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: lost work, SIR and all prices with the real checksum": (
        "supplementary/dfe_study/letter_gain/3gpp/real/crc_more.py", ["supplementary/dfe_study/letter_gain/3gpp/real/crc_waste.csv", "supplementary/dfe_study/letter_gain/3gpp/real/crc_sir.csv", "supplementary/dfe_study/letter_gain/3gpp/real/crc_tradeoff.csv"], ["not in the article; paper/letter/letter.tex, supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: every set of decision places, thresholds alone or together, networks trained on the value of going on": (
        "supplementary/dfe_study/letter_gain/3gpp/real/policy.py", ["supplementary/dfe_study/letter_gain/3gpp/real/coordination.csv", "supplementary/dfe_study/letter_gain/3gpp/real/all_sets.csv"], ["not in the article; paper/letter/letter.tex, supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: every set of single decisions with three trainings": (
        "supplementary/dfe_study/letter_gain/3gpp/real/subset_seeds.py", ["supplementary/dfe_study/letter_gain/3gpp/real/subsets_rc_seeds.csv", "supplementary/dfe_study/letter_gain/3gpp/real/subsets_rc_matched.csv", "supplementary/dfe_study/letter_gain/3gpp/real/subsets_nb_seeds.csv", "supplementary/dfe_study/letter_gain/3gpp/real/subsets_nb_matched.csv"], ["not in the article; paper/letter/letter.tex, supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: better links, a third base station, strong interference, slowest packets": (
        "supplementary/dfe_study/letter_gain/3gpp/real/outside.py", ["supplementary/dfe_study/letter_gain/3gpp/real/outside.csv", "supplementary/dfe_study/letter_gain/3gpp/real/tail.csv"], ["not in the article; paper/letter/letter.tex, supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: one resend, trying again at once against waiting": (
        "supplementary/dfe_study/letter_gain/3gpp/real/resend_test.py", ["supplementary/dfe_study/letter_gain/3gpp/real/resend.csv"], ["not in the article; paper/letter/letter.tex, supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: clock cycles of the checksum": (
        "supplementary/dfe_study/letter_gain/3gpp/real/crc_cost.py", ["supplementary/dfe_study/letter_gain/3gpp/real/crc_cost.csv"], ["not in the article; paper/letter/letter.tex, supplementary/dfe_study/letter_gain/README.md"]),
    "Letter: work against lost packets for all prices": (
        "supplementary/dfe_study/letter_gain/3gpp/real/tradeoff.py", ["supplementary/dfe_study/letter_gain/3gpp/real/tradeoff.csv"], ["not in the article; paper/letter/letter.tex, supplementary/dfe_study/letter_gain/README.md"]),
    "Longer saturated channels and trellis with few states": (
        "supplementary/dfe_study/strong_relays/m4_long_memory/analyse.py", ["supplementary/dfe_study/strong_relays/m4_long_memory/counts/test_%s_L%d_T%d_%d.npz" % (p, L, T, s) for p in ("gentle", "slow") for L in (7, 9, 11) for T in (0, 1000, 50) for s in (10, 15)] + ["supplementary/dfe_study/strong_relays/m4_long_memory/results/summary.csv", "supplementary/dfe_study/strong_relays/m4_long_memory/results/contrasts.csv"], ["Section V-C, Supplementary Section S40"]),
    "Longer saturated channels, larger networks": (
        "supplementary/dfe_study/strong_relays/m4_long_memory/wide.py", ["supplementary/dfe_study/strong_relays/m4_long_memory/counts/wide_%s_L%d_T%d_10.npz" % (p, L, T) for p in ("gentle", "slow") for L in (9, 11) for T in (0, 1000, 50)] + ["supplementary/dfe_study/strong_relays/m4_long_memory/results/wide.csv"], ["Section V-C, Supplementary Section S40"]),
    "Saturated channels with up to 31 taps, computed branch values, predistortion": (
        "supplementary/dfe_study/strong_relays/m5_very_long/analyse.py", ["supplementary/dfe_study/strong_relays/m5_very_long/counts/test_%s_L%d_T%d_%d.npz" % (p, L, T, s) for p in ("gentle", "slow") for L in (15, 21, 31) for T in (0, 1000, 50) for s in (10, 15)] + ["supplementary/dfe_study/strong_relays/m5_very_long/counts/test_%s-pre_L15_T%d_10.npz" % (p, T) for p in ("gentle", "slow") for T in (0, 1000)] + ["supplementary/dfe_study/strong_relays/m5_very_long/results/summary.csv", "supplementary/dfe_study/strong_relays/m5_very_long/results/contrasts.csv"], ["Section V-C, Supplementary Section S41"]),
    "Second look on unfamiliar channels": (
        "supplementary/dfe_study/strong_relays/m3_unfamiliar/scripts/second_look.py", ["supplementary/dfe_study/strong_relays/m3_unfamiliar/counts/second_test_snr%d.npz" % s for s in (10, 15)] + ["supplementary/dfe_study/strong_relays/m3_unfamiliar/results/second_summary.csv", "supplementary/dfe_study/strong_relays/m3_unfamiliar/results/second_contrasts.csv"], ["Section V-E, Supplementary Section S42"]),
    "Trellis that learns without known symbols (EM)": (
        "supplementary/dfe_study/strong_relays/m6_em/analyse.py", ["supplementary/dfe_study/strong_relays/m6_em/counts/test_reference_%d.npz" % s for s in (0, 5, 10, 15, 20)] + ["supplementary/dfe_study/strong_relays/m6_em/counts/test_%s_10.npz" % c for c in ("A07", "A045", "signed", "complex", "drift", "clip", "fourth", "slow", "fast", "two")] + ["supplementary/dfe_study/strong_relays/m6_em/results/" + f for f in ("summary.csv", "contrasts.csv", "verdicts.txt")] + ["paper/ieee/figures/em" + f for f in ("_values.tex", "_snr.tex", "_channels.tex", ".pdf")], ["Section V-F, Supplementary Section S44"]),
    "A few states behind the linear filter on long channels": (
        "supplementary/dfe_study/long_trellis/lt.py", ["supplementary/dfe_study/long_trellis/test_%s_0.npz" % w for w in ("5", "20", "40", "70", "echo")] + ["supplementary/dfe_study/long_trellis/results.csv"], ["Section VI-D, Supplementary Section S43"]),
    "Width check: Section X receivers against a linear rule": (
        "supplementary/dfe_study/width_check/section_x.py", ["supplementary/dfe_study/width_check/section_x.csv"], ["Supplementary Section S30"]),
    "Width check: wider online networks": (
        "supplementary/dfe_study/width_check/width_online.py", ["supplementary/dfe_study/width_check/width_online_echo.csv", "supplementary/dfe_study/width_check/width_online_5.csv", "supplementary/dfe_study/width_check/width_online_20.csv", "supplementary/dfe_study/width_check/width_online_70.csv"], ["Supplementary Section S30"]),
    "Width check: tuned steps on Echo64": (
        "supplementary/dfe_study/width_check/tuned_echo.py", ["supplementary/dfe_study/width_check/tuned_echo.csv", "supplementary/dfe_study/width_check/tuned_echo_shift.csv"], ["Supplementary Section S30"]),
    "Width check: wider step grid at 70 Hz": (
        "supplementary/dfe_study/width_check/tuned_hall.py", ["supplementary/dfe_study/width_check/tuned_hall.csv"], ["Supplementary Section S30"]),
    "Width check: training diversity in Study D2": (
        "supplementary/dfe_study/width_check/diversity.py", ["supplementary/dfe_study/width_check/diversity.csv"], ["Supplementary Section S30"]),
    "Section VIII: NN2 against a linear rule and a tanh-free twin (exploratory, added in review)": (
        "supplementary/dfe_study/transfer200/nn2_linearity.py",
        ["supplementary/dfe_study/transfer200/nn2_linearity.csv"],
        ["tab:nn2linear", "prose: What the hidden layer does"]),
    "Section VIII: paired resampling of the 90% block criterion": (
        "supplementary/dfe_study/transfer200/coded_pass.py",
        ["supplementary/dfe_study/transfer200/coded_pass.csv"],
        ["prose: Replacing the equalizer"]),
    "Section VIII: acquisition, teacher, coded BER and service targets": (
        "supplementary/dfe_study/transfer200/operating.py",
        ["supplementary/dfe_study/transfer200/acquisition_summary.csv", "supplementary/dfe_study/transfer200/acquisition_trace.csv", "supplementary/dfe_study/transfer200/teacher_summary.csv", "supplementary/dfe_study/transfer200/teacher_trace.csv", "supplementary/dfe_study/transfer200/coded_summary.csv", "supplementary/dfe_study/transfer200/qos_curve.csv", "supplementary/dfe_study/transfer200/qos_targets.csv", "supplementary/dfe_study/transfer200/acquisition.pdf", "supplementary/dfe_study/transfer200/acquisition.png"],
        ["IEEE paper Sections VIII-A to VIII-D, Table VII"]),
    "Section VIII: coded crossing shifts": (
        "supplementary/dfe_study/transfer200/coded_margin.py",
        ["supplementary/dfe_study/transfer200/coded_margin.csv"],
        ["IEEE paper Section VIII-D (replacing the equalizer, replacing both stages)"]),
    "Section VIII: coded BER figure": (
        "supplementary/dfe_study/transfer200/coded_plot.py",
        ["supplementary/dfe_study/transfer200/coded.pdf", "supplementary/dfe_study/transfer200/coded.png"],
        ["IEEE paper Fig. 5 (fig:newcoded)"]),
    "Section VIII: coded service runs": (
        "supplementary/dfe_study/transfer200/service.py",
        ["supplementary/dfe_study/transfer200/svc_Echo64_12_4096.npz", "supplementary/dfe_study/transfer200/svc_Echo64_14_2048.npz", "supplementary/dfe_study/transfer200/svc_Echo64_14_4096.npz", "supplementary/dfe_study/transfer200/svc_Echo64_14_6144.npz", "supplementary/dfe_study/transfer200/svc_Echo64_16_4096.npz", "supplementary/dfe_study/transfer200/svc_TDL-C_14_4096.npz", "supplementary/dfe_study/transfer200/svc_TDL-C_16_4096.npz"],
        ["read by svc_report.py"]),
    "Section VIII: one frozen hop": (
        "supplementary/dfe_study/transfer200/asymmetric.py",
        ["supplementary/dfe_study/transfer200/asymmetric.npz"],
        ["read by svc_report.py"]),
    "Section VIII: pilot-burst reacquisition": (
        "supplementary/dfe_study/transfer200/recovery.py",
        ["supplementary/dfe_study/transfer200/replay_fast.npz", "supplementary/dfe_study/transfer200/replay_fixed.npz", "supplementary/dfe_study/transfer200/replay_jump.npz", "supplementary/dfe_study/transfer200/replay_slow.npz"],
        ["read by svc_report.py"]),
    "Section VIII: service, fixed-hop and reset summaries": (
        "supplementary/dfe_study/transfer200/svc_report.py",
        ["supplementary/dfe_study/transfer200/svc_summary.csv", "supplementary/dfe_study/transfer200/asym_summary.csv", "supplementary/dfe_study/transfer200/reset_summary.csv", "supplementary/dfe_study/transfer200/timing_medians.csv", "supplementary/dfe_study/transfer200/service_tradeoff.pdf", "supplementary/dfe_study/transfer200/service_tradeoff.png"],
        ["IEEE paper Sections VIII-E, VIII-G, Table X; Supplementary Section S24, Fig. S23 (fig:reacq)"]),
    "Section VIII: simulated factories, long window": (
        "supplementary/dfe_study/transfer200/factory_link.py",
        ["supplementary/dfe_study/transfer200/factory_trials.csv"],
        ["read by factory_stats.py"]),
    "Section VIII: window ablation in simulated factories": (
        "supplementary/dfe_study/transfer200/compact_factory.py",
        ["supplementary/dfe_study/transfer200/factory_358.csv", "supplementary/dfe_study/transfer200/factory_46.csv"],
        ["read by factory_stats.py"]),
    "Section VIII: CA02 subset and track": (
        "supplementary/dfe_study/transfer200/ca02_read.py",
        ["supplementary/dfe_study/transfer200/ca02_subset.npz", "supplementary/dfe_study/transfer200/ca02_track.npz"],
        ["DICHASUS CA02 derivative (FIELD.md)"]),
    "Section VIII: CA02 replay, long window": (
        "supplementary/dfe_study/transfer200/ca02_replay.py",
        ["supplementary/dfe_study/transfer200/ca02_trials.csv"],
        ["read by factory_stats.py"]),
    "Section VIII: CA02 replay, short window": (
        "supplementary/dfe_study/transfer200/ca02_short.py",
        ["supplementary/dfe_study/transfer200/ca02_short_trials.csv"],
        ["read by factory_stats.py and robot_route.py"]),
    "Section VIII: factory and CA02 summaries": (
        "supplementary/dfe_study/transfer200/factory_stats.py",
        ["supplementary/dfe_study/transfer200/factory_summary.csv", "supplementary/dfe_study/transfer200/ca02_summary.csv", "supplementary/dfe_study/transfer200/ca02_short_summary.csv", "supplementary/dfe_study/transfer200/width_factory_summary.csv", "supplementary/dfe_study/transfer200/short_comparison.csv"],
        ["IEEE paper Section VIII-F, Tables XI and XII"]),
    "Section IX: coded-chain CPU timing": (
        "supplementary/dfe_study/transfer200/timing.py",
        ["supplementary/dfe_study/transfer200/timing.csv"],
        ["read by svc_report.py for timing_medians.csv (Supplementary Table S39)"]),
    "Section IX: wider quantization range": (
        "supplementary/dfe_study/transfer200/wider.py",
        ["supplementary/dfe_study/transfer200/wide_TDL-C.npz", "supplementary/dfe_study/transfer200/wide_Echo64.npz"],
        ["Supplementary Section S24 (0.01677 on TDL-C, 0.000722 on Echo64)"]),
    "Section X: fixed classical destination": (
        "supplementary/dfe_study/transfer200/matched_relay/compact_factory.py",
        ["supplementary/dfe_study/transfer200/matched_relay/factory_46.csv"],
        ["IEEE paper Table XIII (tab:fixednew); intervals printed by matched_relay/analyze_matched.py"]),
    "Section X: streaming readiness, 70 Hz quarter-coherence limit": (
        "supplementary/dfe_study/transfer200/streaming_nr/run_stream.py",
        ["supplementary/dfe_study/transfer200/streaming_nr/stream_results.csv", "supplementary/dfe_study/transfer200/streaming_nr/stream_frames.csv"],
        ["IEEE paper Section X-A (25.095 vs 19.560 correct frames of 38, 120 x 60 m hall)"]),
    "Section X: streaming NR slot budgets": (
        "supplementary/dfe_study/transfer200/streaming_nr/nr_budget.py",
        ["supplementary/dfe_study/transfer200/streaming_nr/nr_summary.csv", "supplementary/dfe_study/transfer200/streaming_nr/pipeline_30.csv", "supplementary/dfe_study/transfer200/streaming_nr/pipeline_120.csv"],
        ["IEEE supplement, NR FR1/FR2 slot budgets"]),
    "Section X: pilot-trained neural residual (trials)": (
        "supplementary/dfe_study/transfer200/residual_pilot/run.py",
        ["supplementary/dfe_study/transfer200/residual_pilot/trials.csv"],
        ["IEEE paper Section X-C"]),
    "Section X: pilot-trained neural residual (summary)": (
        "supplementary/dfe_study/transfer200/residual_pilot/analyze.py",
        ["supplementary/dfe_study/transfer200/residual_pilot/summary.csv", "supplementary/dfe_study/transfer200/residual_pilot/contrasts.csv"],
        ["IEEE paper Section X-C (relay BER higher in 12 of 14 settings)"]),
    "Section X: neural NLMS step control (confirmation trials)": (
        "supplementary/dfe_study/transfer200/step_control/confirm.py",
        ["supplementary/dfe_study/transfer200/step_control/confirmation.csv"],
        ["IEEE paper Section X-C"]),
    "Section X: neural NLMS step control (paired statistics)": (
        "supplementary/dfe_study/transfer200/step_control/confirm_stats.py",
        ["supplementary/dfe_study/transfer200/step_control/confirmation_stats.csv"],
        ["IEEE paper Section X-C (0.005904 vs 0.006044; -140 [-376, -7]; VSS -134 [-373, 0.4])"]),
    "Section X: neural NLMS step control (cost)": (
        "supplementary/dfe_study/transfer200/step_control/report.py",
        ["supplementary/dfe_study/transfer200/step_control/confirmation_cost.csv"],
        ["IEEE supplement, step-control cost"]),
    "Section X: selective updates, strong saturation (trials)": (
        "supplementary/dfe_study/transfer200/step_control/adaptive_qos/repeat.py",
        ["supplementary/dfe_study/transfer200/step_control/adaptive_qos/repeat.csv"],
        ["IEEE paper Section X-C"]),
    "Section X: selective updates, strong saturation (summary)": (
        "supplementary/dfe_study/transfer200/step_control/adaptive_qos/analyze.py",
        ["supplementary/dfe_study/transfer200/step_control/adaptive_qos/repeat_summary.csv", "supplementary/dfe_study/transfer200/step_control/adaptive_qos/repeat_paired.csv", "supplementary/dfe_study/transfer200/step_control/adaptive_qos/summary.csv", "supplementary/dfe_study/transfer200/step_control/adaptive_qos/paired.csv"],
        ["IEEE paper Section X-C (0.005773 -> 0.005710; 201.4 -> 213.7 vs 242.8 units)"]),
    "Section X: policy selection (test trials)": (
        "supplementary/dfe_study/transfer200/step_control/adaptive_qos/pareto/run.py",
        ["supplementary/dfe_study/transfer200/step_control/adaptive_qos/pareto/test.csv"],
        ["IEEE paper Section X-D"]),
    "Section X: policy selection (fronts and picks)": (
        "supplementary/dfe_study/transfer200/step_control/adaptive_qos/pareto/pareto.py",
        ["supplementary/dfe_study/transfer200/step_control/adaptive_qos/pareto/test_front.csv", "supplementary/dfe_study/transfer200/step_control/adaptive_qos/pareto/calibration_front.csv", "supplementary/dfe_study/transfer200/step_control/adaptive_qos/pareto/picks.csv", "supplementary/dfe_study/transfer200/step_control/adaptive_qos/pareto/validation.csv", "supplementary/dfe_study/transfer200/step_control/adaptive_qos/pareto/matched_roll.csv", "supplementary/dfe_study/transfer200/step_control/adaptive_qos/pareto/matched_work.csv"],
        ["IEEE paper Section X-D (4 of 7 fronts; 19/1/15 of 35; premium 3.52-5.59%, median 4.31%)"]),
    "Section X: policy figure": (
        "paper/ieee/qos_fig.py",
        ["paper/ieee/figures/qos_front.pdf"],
        ["IEEE paper Fig. fig:policy"]),
    "Section X: OFDM/NR LDPC side study (trials)": (
        "supplementary/dfe_study/transfer200/nr_side/side.py",
        ["supplementary/dfe_study/transfer200/nr_side/nr_trials.csv"],
        ["Supplementary Section S25"]),
    "Section X: OFDM/NR LDPC side study (summary)": (
        "supplementary/dfe_study/transfer200/nr_side/summarize.py",
        ["supplementary/dfe_study/transfer200/nr_side/summary.csv"],
        ["Supplementary Section S25 (end failures differ by at most 1 of 200)"]),
    "Section X: LDPC early stopping (replay)": (
        "supplementary/dfe_study/transfer200/nr_side/early_stop/generate.py",
        ["supplementary/dfe_study/transfer200/nr_side/early_stop/part0.npz", "supplementary/dfe_study/transfer200/nr_side/early_stop/part200.npz", "supplementary/dfe_study/transfer200/nr_side/early_stop/part400.npz", "supplementary/dfe_study/transfer200/nr_side/early_stop/part600.npz", "supplementary/dfe_study/transfer200/nr_side/early_stop/part800.npz", "supplementary/dfe_study/transfer200/nr_side/early_stop/part1000.npz", "supplementary/dfe_study/transfer200/nr_side/early_stop/part1200.npz", "supplementary/dfe_study/transfer200/nr_side/early_stop/part1400.npz", "supplementary/dfe_study/transfer200/nr_side/early_stop/part1600.npz", "supplementary/dfe_study/transfer200/nr_side/early_stop/part1800.npz"],
        ["Supplementary Section S25"]),
    "Section X: LDPC early stopping (evaluation)": (
        "supplementary/dfe_study/transfer200/nr_side/early_stop/evaluate.py",
        ["supplementary/dfe_study/transfer200/nr_side/early_stop/results.csv", "supplementary/dfe_study/transfer200/nr_side/early_stop/weights.json"],
        ["Supplementary Section S25 (threshold = neural in failures, fewer units)"]),
    "Section VIII: robot route figure": (
        "supplementary/dfe_study/transfer200/robot_route.py",
        ["supplementary/dfe_study/transfer200/robot_route.pdf", "supplementary/dfe_study/transfer200/robot_route.png"],
        ["IEEE paper Fig. 6 (fig:robot)"]),
    "DFE study: deck backup figure (low SNR)": (
        "supplementary/dfe_study/plot_deck_backup_low_snr.py",
        ["supplementary/dfe_study/deck_backup_low_snr.png"],
        ["deck v27 hidden backup 64"]),
    "Seminar: pilot-sweep figure (slide 8)": (
        "supplementary/seminar/plot_seminar_pilot_sweep.py",
        ["supplementary/seminar/seminar_pilot_sweep.png"],
        ["composite-distortions seminar v2, slide 8 (data: E6 pilot-budget sweep)"]),
    "Seminar: DFE backup figure (slide 11)": (
        "supplementary/seminar/plot_seminar_dfe_backup.py",
        ["supplementary/seminar/seminar_dfe_backup.png"],
        ["composite-distortions seminar v2, hidden backup 11 (data: DFE study composite summary)"]),
    "Seminar: constellation illustration (v7 slides 10, 12)": (
        "supplementary/seminar/seminar_constellation_data.py",
        ["supplementary/seminar/seminar_constellations.json"],
        ["composite-distortions seminar v7, slides 10 and 12; defense V32 slide 6 (illustration only, not BER data)"]),
    "DFE study: standalone paper assets": (
        "supplementary/dfe_study/make_paper_assets.py",
        ["supplementary/dfe_study/paper/" + f for f in (
            "fig_fixed_isi.pdf", "fig_pilots.pdf", "fig_sensitivity.pdf", "fig_blocks.pdf", "fig_sweep.pdf",
            "tab_fixed_isi.tex", "tab_composite_free.tex", "tab_composite_pilots.tex", "tab_fresh.tex",
            "tab_tests.tex", "tab_saturation.tex", "tab_low_snr.tex", "tab_low_snr_tests.tex",
            "tab_complexity.tex", "values.tex", "paper_values.tex")],
        ["DFE paper Figures 2-6", "DFE paper Tables 2-10 and in-text numbers"]),
}


PARAM_KEYS = ("SEED", "SEEDS", "N_TRAIN", "N_TRIALS", "N_BITS", "N_FRAMES",
              "FRAME_INFO_BITS", "SNRS", "TRAIN_SNRS", "MLP_HIDDEN", "N_TRAIN_BITS",
              "MODULATION", "W", "H_ISI", "MC_TRIALS", "EPOCHS")


def params_of(script):
    """Module-level constants a rerun would need, read from the script itself.

    Extracted rather than transcribed: a hand-copied seed is one more thing
    that can silently stop matching the code it claims to describe.
    """
    try:
        src = io.open(os.path.join(ROOT, script), encoding="utf-8").read()
    except IOError:
        return {}
    out = {}
    for k in PARAM_KEYS:
        m = re.search(r"^%s\s*=\s*([^\n#]+)" % re.escape(k), src, re.M)
        if m:
            out[k] = m.group(1).strip().rstrip(",")
    return out


def last_commit(path):
    """(sha, iso-date, author, subject, epoch-timestamp) for path's last commit.

    Both a short date (for display) and a full timestamp (for the staleness
    comparison). Comparing on %cs alone made the check blind to a script edited
    later the same day as the run it describes -- which is precisely how a
    metadata fix to e6_sim_ported.py slipped past this tool while it printed
    "ok". The timestamp is %ct (unix epoch, compared as an integer): the %cI
    used previously carries the committer's local UTC offset, and comparing
    those as strings ranked a 20:41 UTC commit recorded as 23:41+03:00 *after*
    a 21:41 UTC one -- hiding a genuinely stale pair the same way.
    """
    if not os.path.exists(os.path.join(ROOT, path)):
        return None
    out = subprocess.run(
        ["git", "log", "-1", "--format=%h\t%cs\t%an\t%s\t%ct", "--", path],
        cwd=ROOT, capture_output=True, text=True).stdout.strip()
    if not out:
        return None
    parts = out.split("\t")
    # subject may itself contain tabs; timestamp is the last field
    sha, date, author, ts = parts[0], parts[1], parts[2], int(parts[-1])
    subject = "\t".join(parts[3:-1])
    return [sha, date, author, subject, ts]


# Artefacts that rest on one particular output of a multi-output experiment.
# Without this the ledger would point a reader at the wrong file.
ARTEFACT_OUTPUT = {
    "prose: MMSE monotonicity by tap count": "results/mmse_equalizer_detail.json",
    "tbl:mmse-baseline": "results/mmse_equalizer.json",
}


# (script, output) pairs where the script is newer than its data on purpose,
# with the reason. Only for changes that cannot alter a simulated value --
# persisted metadata, comments, logging. A change to the simulation itself is
# never allowlisted; it is re-run.
REVIEWED_STALE = {
    ("e6_sim_ported.py", "e6_unknown_channel_results/e6_sim_ported_results.npy"):
        "metadata-only fix (3fc7f91): single writer for the .npy plus persisted "
        "rare_event_meta; no simulated value depends on it. That run's error "
        "counts are in results/e6_sim_rerun_progress.txt. Later, the per-SNR "
        "cap split (1G at 16 dB / 10G at 18-20 dB) was unified to the adaptive "
        "rule 10x-first-error with a single 10G ceiling at every first-error "
        "SNR; the committed 16 dB run stopped at 334M bits (first error at "
        "33.4M, extended tenfold), so the old 1G ceiling never bound and the "
        "same run under the new ceiling is bit-identical.",
    ("mlp_min_size_all_channels.py", "results/mlp_min_size_all_channels.json"):
        "comment correction plus a display-name change to the isi_rayleigh "
        "comparator ('MLSE' -> 'MLSE (taps only)'). Same relay object, same "
        "numbers; only the JSON's `baseline` label would differ on a re-run.",
    ("mmse_equalizer.py", "results/mmse_equalizer.json"):
        "additive change (859027f): main() now also persists per-target "
        "penalties and attained MMSE to mmse_equalizer_detail.json, which was "
        "committed from the same run. The headline JSON is not stale -- it "
        "reproduced byte-identically on that re-run, so git recorded no change "
        "to it and its last commit predates the script edit.",
    ("seq_models_on_memory.py", "results/seq_models_on_memory.json"):
        "6048c95 touched only main()'s console reporting -- a NaN guard around "
        "min() over architectures that reached no target. Every value written "
        "to the JSON is computed before that code runs.",
}


REVIEWED_STALE.update({
    ("supplementary/dfe_study/make_paper_assets.py", "supplementary/dfe_study/paper/" + f):
        "additive change (7d58fc0): the script now also writes the two low-SNR tables and "
        "their \\pvLo... macros. Rerun after that change, this output reproduced "
        "byte-identically, so git recorded no change to it and its last commit (5b8e5a5) "
        "predates the script edit."
    for f in ("fig_fixed_isi.pdf", "fig_pilots.pdf", "fig_sensitivity.pdf", "fig_blocks.pdf",
              "fig_sweep.pdf", "tab_fixed_isi.tex", "tab_composite_free.tex", "tab_composite_pilots.tex",
              "tab_fresh.tex", "tab_tests.tex", "tab_saturation.tex", "tab_complexity.tex", "values.tex")})

REVIEWED_STALE.update({
    ("supplementary/dfe_study/make_review2_assets.py", "supplementary/dfe_study/paper/" + f):
        "layout-only change (2cd9dd8): the tail table drops its 90th-percentile column and the "
        "fixed-DFE rows. Rerun after that change, this output reproduced byte-identically, so git "
        "recorded no change to it and its last commit (856bcc5) predates the script edit."
    for f in ("review2_values.tex", "tab_review2_tests.tex", "tab_review2_ablation.tex",
              "tab_review2_ood.tex", "fig_review2_seeds.pdf", "fig_review2_tail.pdf")})


REVIEWED_STALE.update({
    ("supplementary/dfe_study/make_review_assets.py", "supplementary/dfe_study/paper/" + f):
        "additive change (a084e43): the script now also writes the second-hop error-rate "
        "macros \\rvPTwo... into review_values.tex. Rerun after that change, this output "
        "reproduced byte-identically, so git recorded no change to it and its last commit "
        "(1529ffe) predates the script edit."
    for f in ("tab_review_composite.tex", "tab_review_saturation.tex", "fig_review_relay.pdf")})


# Second merge of chatgpt/ieee-saturation-revision (2026-12-18). Each script below changed after the
# listed outputs were last committed; every one was rerun on 2026-12-18 and the listed outputs came
# out byte-identical, so git recorded no change to them. Only figures differ (colours, fonts).
_BYTE_SAME = "Rerun 2026-12-18: this output reproduced byte-identically, so git recorded no change to it."
REVIEWED_STALE.update({
    ("supplementary/dfe_study/" + "transfer/dynamic_summary.py", "supplementary/dfe_study/" + "transfer/" + f):
        "colour-only change (74d05ba) to the figure. " + _BYTE_SAME
    for f in ("memory_summary.csv", "memory_rows.tex", "mobility_summary.csv", "mobility_rows.tex")})
REVIEWED_STALE.update({
    ("supplementary/dfe_study/" + "transfer/tracking_report.py", "supplementary/dfe_study/" + "transfer/" + f):
        "colour-only change (74d05ba) to the figure. " + _BYTE_SAME
    for f in ("tracking_results.csv", "refit_results.csv", "tracking_rows.tex", "tracking_delta.tex")})
REVIEWED_STALE.update({
    ("supplementary/dfe_study/" + "review_checks_2.py", "supplementary/dfe_study/" + f):
        "summary-only change (2dc971a): summarize() compares integer error totals and so finds the "
        "exact tie in block 267 at A=0.45. The part CSVs are simulation outputs written before "
        "summarize() runs and do not depend on it; the summary JSON and Markdown were regenerated "
        "in that commit."
    for f in ("review_checks_2_part_e.csv", "review_checks_2_part_t.csv", "review_checks_2_part_g.csv")})
REVIEWED_STALE.update({
    ("paper/ieee/secondary.py", "paper/ieee/figures/" + f):
        "colour-only changes (74d05ba; Fig. 4 recoloured 2026-12-18) and the figure font pinned to "
        "DejaVu Sans (2026-12-18). " + _BYTE_SAME
    for f in ("secondary.tex", "seed_rows.tex", "sat_rows.tex")})
REVIEWED_STALE.update({
    ("paper/ieee/secondary.py", "paper/ieee/figures/" + f):
        "figure kept as rendered in 74d05ba, which already has the current colours; the only change "
        "since recolours relay_comparison.pdf and pins DejaVu Sans, which these figures already use. "
        "A rerun here differs only in glyph rasterization (Matplotlib 3.11)."
    for f in ("block_tail.pdf", "saturation_sweep.pdf", "saturation_sweep.png")})
REVIEWED_STALE.update({
    ("supplementary/dfe_study/" + "make_review2_assets.py", "supplementary/dfe_study/" + "paper/" + f):
        "figure-style changes only: colours and wording (74d05ba, whose wording change was "
        "regenerated there) and DejaVu Sans for the figures (2026-12-18). " + _BYTE_SAME
    for f in ("review2_values.tex", "tab_review2_tests.tex", "tab_review2_ablation.tex",
              "tab_review2_tail.tex", "tab_review2_ood.tex")})
REVIEWED_STALE.update({
    ("supplementary/dfe_study/" + "make_review_assets.py", "supplementary/dfe_study/" + "paper/" + f):
        "figure font and the saturation-table header ('damped' -> 'fixed', 2026-12-18). " + _BYTE_SAME
    for f in ("review_values.tex", "tab_review_composite.tex")})
REVIEWED_STALE.update({
    ("supplementary/dfe_study/" + "make_paper_assets.py", "supplementary/dfe_study/" + "paper/" + f):
        "additive change (2026-12-18): Table X gains PC-MLP, PC-MLP + feedback and Study D2's "
        "nonlinear Viterbi rows and the \\pvCxVit macros; figures switch to DejaVu Sans and the "
        "shared blue/orange. " + _BYTE_SAME
    for f in ("tab_fixed_isi.tex", "tab_composite_free.tex", "tab_composite_pilots.tex", "tab_fresh.tex",
              "tab_tests.tex", "tab_saturation.tex", "tab_low_snr.tex", "tab_low_snr_tests.tex", "values.tex")})
REVIEWED_STALE.update({
    ("supplementary/dfe_study/" + "transfer200/mobile_report.py", "supplementary/dfe_study/" + "transfer200/" + f):
        "colour-only change (RS2 amber) and the figure font pinned to DejaVu Sans (2026-12-18), "
        "rerun in a scratch copy after mobile_pack.py "
        "--restore. " + _BYTE_SAME
    for f in ("mobile_summary.csv", "mobile_summary_paired.csv")})
REVIEWED_STALE.update({
    ("supplementary/dfe_study/" + "transfer200/mobile_report.py", "supplementary/dfe_study/" + "transfer200/" + f):
        "removal of the IIoT replay block (2026-12-19), which read replay.npz and wrote "
        "replay_summary.csv only; the IIoT test was dropped from the paper because the measurement "
        "data was never cited or licence-checked. Rerun in a scratch copy after mobile_pack.py "
        "--restore with the libraries rebuilt: the two CSVs and mobile.png are byte-identical; "
        "mobile.pdf differs only in its CreationDate, with identical pdftotext and 150 dpi raster, "
        "so the committed figure is kept."
    for f in ("mobile_summary.csv", "mobile_summary_paired.csv", "mobile.pdf", "mobile.png")})
REVIEWED_STALE.update({
    ("paper/ieee/site/build_site.py", "docs/" + f):
        "link-only change (2026-12-19): the REF constant sets the branch of the page's repository "
        "links and clone command; it does not touch the figures or the copied PDFs. Later the same "
        "day the number guard was made to accept the page counts it reads from the PDFs (R3, 31 "
        "supplement pages); that change touches neither the figures nor the copies. " + _BYTE_SAME
    for f in ("figures/ber_bounds.png", "figures/coded.png", "figures/robot_route.png",
              "figures/qos_front.png", "figures/stream_snr.png", "paper/main.pdf",
              "paper/supplementary.pdf")})
REVIEWED_STALE.update({
    (_M4, out): "2026-12-28: a column header of summary.csv renamed (T to correlation_time). The counts are "
                "inputs that the script only reads; contrasts.csv came out byte-identical in the rerun."
    for _M4 in ("supplementary/dfe_study/strong_relays/m4_long_memory/analyse.py",)
    for out in REGISTRY["Longer saturated channels and trellis with few states"][1]})
REVIEWED_STALE.update({
    (_PA, out): "2026-12-28: only the row label changed (Averaged trellis). Rerun on that day: this output "
                "came out byte-identical, so git recorded no change to it."
    for _PA in ("supplementary/dfe_study/strong_relays/paper_assets.py",)
    for out in ("strong_values.tex", "strong_families.tex", "strong_contrasts.tex")
    for out in ("paper/ieee/figures/" + out,)})
# Additive change on 2026-12-19, appended to each output's earlier explanation so that none is lost.
for f in ("tab_review_composite.tex", "tab_review_saturation.tex", "fig_review_relay.pdf"):
    _key = ("supplementary/dfe_study/make_review_assets.py", "supplementary/dfe_study/paper/" + f)
    REVIEWED_STALE[_key] = (REVIEWED_STALE.get(_key, "") + " Then an additive change (2026-12-19): "
        "closed-form macros for the order of the impairments (\\rvGainBPSK, \\rvKeepAdd, \\rvKeepCancel, "
        "\\rvRcBand, \\rvCInv..., \\rvRatioInv...) and an assertion that Proposition 1 in closed form reproduces the "
        "coefficients of review_checks.py; review_values.tex was regenerated in the same commit. Rerun "
        "2026-12-19: this output reproduced byte-identically, so git recorded no change to it.").strip()
# Change on 2026-12-20: exact family effective SNR, appended in the same way.
for f in ("tab_review_composite.tex", "tab_review_saturation.tex", "fig_review_relay.pdf"):
    _key = ("supplementary/dfe_study/make_review_assets.py", "supplementary/dfe_study/paper/" + f)
    REVIEWED_STALE[_key] = (REVIEWED_STALE.get(_key, "") + " Then (2026-12-20): the effective hop-1 SNR "
        "at nominal 10 dB is computed exactly as a family average (Gauss-Legendre over the tap ranges, all 8 "
        "symbol patterns; asserted within 1% of the P_A that review_checks.py sampled) instead of copying the "
        "50-block sweep values 1.09/3.96/6.71/8.83; macros \\rvIbo, \\rvEffSnrA..D added. Rerun 2026-12-20: "
        "tab_review_saturation.tex changed only in its 'Eff.' column (now 1.15/4.01/6.75/8.85); "
        "tab_review_composite.tex and fig_review_relay.pdf reproduced byte-identically.").strip()
# Additive change later on 2026-12-20 (Section IV), appended in the same way.
for f in ("tab_review_composite.tex", "tab_review_saturation.tex", "fig_review_relay.pdf"):
    _key = ("supplementary/dfe_study/make_review_assets.py", "supplementary/dfe_study/paper/" + f)
    REVIEWED_STALE[_key] = (REVIEWED_STALE.get(_key, "") + " Then an additive change (2026-12-20, "
        "Section IV): an exact check that Proposition 1's coefficients equal the correlations E[z_k s_{k-l}] "
        "(Bussgang gains) and macros \\rvCursorGain, \\rvRatioNorm..., \\rvRatioNormInv..., \\rvBoundRef. Rerun "
        "2026-12-20: this output reproduced byte-identically, so git recorded no change to it.").strip()
# Additive change later on 2026-12-20 (Section VI), appended in the same way.
for f in ("tab_review_composite.tex", "tab_review_saturation.tex", "fig_review_relay.pdf"):
    _key = ("supplementary/dfe_study/make_review_assets.py", "supplementary/dfe_study/paper/" + f)
    REVIEWED_STALE[_key] = (REVIEWED_STALE.get(_key, "") + " Then an additive change (2026-12-20, "
        "Section VI): the script also reads ls_feedback.csv (written by ls_feedback.py) and adds the macros "
        "\\rvLsFbOneLo/Hi and \\rvLsFbTwoLo/Hi, the range over the three Study D fits of the LS DFE's "
        "feedback as thresholds on z_k. Rerun 2026-12-20: this output reproduced byte-identically, so git "
        "recorded no change to it.").strip()


# relaynet2-paper holds only the IEEE paper and the study behind it. REGISTRY is
# copied from relaynet2 unchanged; the rows whose script is not in this
# repository (the thesis experiments) are dropped here.
REGISTRY = {name: row for name, row in REGISTRY.items() if os.path.exists(os.path.join(ROOT, row[0]))}


def audit():
    rows, warn = [], []
    for name, (script, outputs, artefacts) in sorted(REGISTRY.items()):
        s = last_commit(script)
        for out in outputs:
            o = last_commit(out)
            status = "ok"
            if s is None:
                status = "SCRIPT MISSING"
            elif o is None:
                status = "DATA UNCOMMITTED"
            elif o[4] < s[4]:
                reason = REVIEWED_STALE.get((script, out))
                status = (f"stale, reviewed: {reason}" if reason
                          else "STALE (data older than script)")
            if status != "ok" and not status.startswith("stale, reviewed"):
                warn.append((name, status, script, out,
                             s[1] if s else "-", o[1] if o else "-"))
            rows.append({"experiment": name, "script": script, "output": out,
                         "script_commit": s, "data_commit": o,
                         "artefacts": artefacts, "status": status})
    return rows, warn


def main():
    rows, warn = audit()
    md = "--markdown" in sys.argv
    tables = "--tables" in sys.argv

    if tables:
        pass
    elif md:
        print("| Experiment | Script | Data | Produced by | Backs | Status |")
        print("|---|---|---|---|---|---|")
        for r in rows:
            d = r["data_commit"]
            print("| %s | `%s` | `%s` | %s | %s | %s |" % (
                r["experiment"], r["script"], os.path.basename(r["output"]),
                ("`%s` %s" % (d[0], d[1])) if d else "**uncommitted**",
                ", ".join("`%s`" % a for a in r["artefacts"]),
                "ok" if r["status"] == "ok" else "**%s**" % r["status"]))
    elif not tables:
        for r in rows:
            d, s = r["data_commit"], r["script_commit"]
            print("%-34s %-30s %s" % (r["experiment"], os.path.basename(r["output"]),
                                      r["status"]))
            print("   script %-28s %s" % (r["script"], ("%s %s" % (s[0], s[1])) if s else "-"))
            print("   data   %-28s %s" % (os.path.basename(r["output"]),
                                          ("%s %s  [%s]" % (d[0], d[1], d[2])) if d else "UNCOMMITTED"))

    if tables:
        print("# Table and figure provenance\n")
        print("Generated by `provenance_audit.py --tables`. Every published table and")
        print("figure, the experiment behind it, the exact command that reproduces it,")
        print("the parameters that run used, and the commit that produced the data it")
        print("rests on. Do not hand-edit; re-run the script.\n")
        # An experiment with several outputs produces one row per output, each
        # carrying the whole artefact list, so a plain first-wins mapping would
        # attribute every artefact to the first output. Where a specific
        # artefact rests on a specific file, ARTEFACT_OUTPUT says which.
        byart = {}
        for r in rows:
            for a in r["artefacts"]:
                want = ARTEFACT_OUTPUT.get(a)
                if want is not None and r["output"] != want:
                    continue
                byart.setdefault(a, r)
        for a in sorted(byart):
            r = byart[a]
            d = r["data_commit"]
            pr = params_of(r["script"])
            print("## `%s`\n" % a)
            print("| field | value |")
            print("|---|---|")
            print("| experiment | %s |" % r["experiment"])
            print("| reproduce | `python %s` |" % r["script"])
            print("| data file | `%s` |" % r["output"])
            print("| data commit | %s |" % (("`%s` %s (%s)" % (d[0], d[1], d[2]))
                                            if d else "**UNCOMMITTED**"))
            print("| provenance | %s |" % ("ok" if r["status"] == "ok"
                                           else "**%s**" % r["status"]))
            for k in sorted(pr):
                print("| %s | `%s` |" % (k, pr[k]))
            print()
        return 0

    if warn:
        print("\n%d PROVENANCE WARNING(S):" % len(warn))
        for name, status, script, out, sd, od in warn:
            print("  [%s] %s" % (status, name))
            print("      script %s last changed %s; data %s last committed %s"
                  % (script, sd, os.path.basename(out), od))
        return 1
    print("\nAll declared outputs are committed and no data predates its script.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
