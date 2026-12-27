# Four-page letter (draft)
`letter.tex` → `letter.pdf`: a small neural network decides how much work a packet on a shared NB-IoT or RedCap channel deserves. `bash build.sh` regenerates the numbers and the figure (`assets.py`; main table and figure from `supplementary/dfe_study/letter_gain/3gpp/real/*.csv`, other conditions from `3gpp/chip`, `3gpp/redcap` and `3gpp/gpu`) and the PDF, and writes `letter.html`, the same text as one self-contained web page (`build_html.py`; `--check` tells whether it is current).
`values.tex`, `fig_real.pdf` and `letter.html` are generated; do not edit them. Experiments, rules and every failed attempt: `supplementary/dfe_study/letter_gain/`. The earlier version (single-carrier link, neural decoder first) is in the git history.

The source code and data are offered upon request.

Before submission, by the author: read and check the whole text and the AI disclosure; decide on thanks to the supervisors; replace the "Draft" header; put the letter into the journal's template and check its page limit and policy on related manuscripts.
