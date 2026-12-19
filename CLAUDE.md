# Rules for this repository

This repository is the IEEE paper "Compact Neural Equalization and Decoding in Nonlinear Two-Hop
Links" and the study behind it. See README.md for the layout.

- **Results are scientific claims.** Never fabricate, adjust or silently drop trials to reach an
  expected number. If a result disagrees with the text, report the discrepancy.
- **Run `python provenance_audit.py` before changing a published number**, and add a `REGISTRY`
  row for every new experiment. Experiment scripts write their results into the repository,
  never to `/tmp`.
- **The PDFs never lag their sources.** A commit that changes what the paper renders (`*.tex`,
  `refs.bib`, a figure or generated table it includes) rebuilds both documents with
  `bash paper/ieee/build_R2.sh` and commits `main.pdf` and `supplementary.pdf` in the same commit.
  It also reruns `python paper/ieee/site/build_site.py`, so `docs/` matches; `--check` must pass.
  Report the page counts when they move.
- **Generated files are not edited by hand**: `paper/ieee/figures/stream_*` (from
  `supplementary/dfe_study/streaming/paper_assets.py`) and `docs/` (from `paper/ieee/site/`).
- SNR is per hop with γ = 10^(SNR_dB/10).
- Say "saturation" for the amplifier nonlinearity, not "compression" (the supervisor's request).
- No personal contact details (email addresses) in any file.
