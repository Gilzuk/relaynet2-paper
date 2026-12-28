# Four-page letter for IEEE Communications Letters
`letter.tex` → `letter.pdf`: small neural networks decide how much work a packet deserves when two cells share a channel; RedCap in TDD is the main case, NB-IoT the second. `bash build.sh` regenerates the numbers and the figure (`assets.py`; main table and figure from `supplementary/dfe_study/letter_gain/3gpp/real/*.csv`, other conditions from `3gpp/chip`, `3gpp/redcap` and `3gpp/gpu`) and the PDF, and writes `letter.html`, the same text as one self-contained web page (`build_html.py`; `--check` tells whether it is current).
`values.tex`, `fig_real.pdf` and `letter.html` are generated; do not edit them. Experiments, rules and every failed attempt: `supplementary/dfe_study/letter_gain/`. The earlier version (single-carrier link, neural decoder first) is in the git history.

The source code and data are public in this repository; the letter links it.

## Before submission, by the author
Rules marked * come from search results of the journal's page "Policies and Guidelines", which could not be opened from here: check them on the page.

- [ ] Read and check the whole text, the numbers and the AI disclosure. IEEE holds the author responsible for them.
- [ ] Let a supervisor or another expert read it; decide on thanks to the supervisors.
- [ ] Check every statement in `cover_letter.txt`, above all "not under review elsewhere".
- [ ] Choose "Regular" review*, not "Double Anonymous": the letter names the author's thesis and a public manuscript, and a posted preprint rules out the anonymous track*.
- [ ] Choose the EDICS code* and have an ORCID ready.
- [ ] Have the PDF of the thesis [10] ready, in case the editor asks for it.
- [ ] Upload `letter.pdf` in the journal's Manuscript Central site.

Done: two-column IEEEtran, 4 pages (free of charge*; the maximum is 5, and the fifth costs US$220*), abstract of at most 100 words (75 to 100 asked*), all fonts embedded, AI disclosure in the Acknowledgment.

`bash overleaf.sh` makes `letter-overleaf.zip` (Overleaf: New Project, Upload Project); `bash assets_zip.sh` makes `letter-assets.zip` with all files of the letter. Both are made on demand and not stored in the repository.
