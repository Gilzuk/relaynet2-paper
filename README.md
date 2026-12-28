# Compact Neural Equalization and Decoding in Nonlinear Two-Hop Links

Gil Zukerman, Iby and Aladar Fleischman Faculty of Engineering, Tel Aviv University.
Author manuscript R3 (December 2026), formatted for IEEE Transactions on Machine Learning in
Communications and Networking (TMLCN) with the IEEEtran journal class.

- **Paper:** [`paper/ieee/main.pdf`](paper/ieee/main.pdf), 9 pages
- **Supplement:** [`paper/ieee/supplementary.pdf`](paper/ieee/supplementary.pdf), 52 pages
- **Web page:** [`docs/index.html`](docs/index.html), for GitHub Pages (Settings → Pages → Deploy from a
  branch → `main`, folder `/docs`)

The paper extends the author's M.Sc. thesis, *Deep Learning Architectures for Two-Hop Relay
Communication* (Tel Aviv University; supervisors Dr. Anatoly Khina and Prof. Raja Giryes). This
repository holds only the paper and the study behind it.

## Contents

| Path | What it is |
|---|---|
| `paper/ieee/` | LaTeX sources (`main.tex`, `supplementary.tex`, `refs.bib`; IEEEtran from TeX Live), the committed bibliographies (`.bbl`), `figures/`, `build.sh` and the compiled PDFs. The R1 and R2 snapshots (IEEE Open Journals format) stay in relaynet2. `README.md` there is the paper's revision history; `REPRODUCE.md` and `EXPERIMENTS.md` the replication guide and experiment history. |
| `paper/ieee/site/` | Generator and template of the web page. |
| `supplementary/dfe_study/` | Code, committed results and count archives of every experiment in the paper. `transfer200/` (with `FOCUSED.md`, `FIELD.md` and the R2 archives `matched_relay`, `streaming_nr`, `nr_side`, `residual_pilot`, `step_control`) `streaming/` (record: `VERIFY.md`) and `strong_relays/` (ViterbiNet, Volterra DFE and relays that decode, and unfamiliar channels with few pilots; Section VI-E). |
| `docs/` | The generated web page, its figures and copies of the two PDFs. |
| `provenance_audit.py` | Links each experiment to its script, its committed data and the commit that produced it. |

## Build and check

```bash
bash paper/ieee/build.sh
```

pdflatex only, three rounds of both documents (the main paper cross-references the supplement).
No Python or BibTeX is needed: the figures, generated tables and bibliographies are committed.
After a change to `refs.bib` or to the citations, run `bibtex main` and `bibtex supplementary` once
after a first pdflatex round and commit the two `.bbl` files.

```bash
python supplementary/dfe_study/streaming/paper_assets.py
python supplementary/dfe_study/strong_relays/paper_assets.py
python supplementary/dfe_study/strong_relays/unfamiliar_assets.py
python supplementary/dfe_study/strong_relays/m4_long_memory/analyse.py
python paper/ieee/site/build_site.py --check
python provenance_audit.py
```

The two `paper_assets.py` scripts and `unfamiliar_assets.py` regenerate the tables, macros and figures of the streaming trials and of the stronger relays from the committed results.
`build_site.py` rebuilds the web page (`--check` exits 1 when `docs/` lags the paper); it refuses to
build if the page quotes a number the paper sources do not contain. The audit fails when an
experiment's data is uncommitted or older than its script.

## Origin

Imported on 2026-12-19 from [Gilzuk/relaynet2](https://github.com/Gilzuk/relaynet2), branch
`claude/porting-md-file-l6xzsr` at commit `6986d1b2`: `paper/ieee/`, `supplementary/dfe_study/` and the
page files of `docs/`, byte for byte, without their history. The history stays in relaynet2,
including the commits the paper names (the streaming protocol commits `c1362e51` … `d0dc6f70` and
the source commits in `paper/ieee/README.md`). The paper's *Data and Code Availability* section
links this repository, and Supplementary Section S29 also links relaynet2. `provenance_audit.py` is relaynet2's, limited to the experiments present
here.

Added on 2026-12-21: the two inputs of `paper/ieee/make_figures.py`, so it runs here and rewrites its
four outputs byte-identically: `supplementary/seminar/` (with `seminar_constellations.json`, from the
branch above at `1b7a65fb`) and `e6_unknown_channel_results/e6_partial_ported_results.npy` (the
committed data of thesis Fig. 6.5(a), the same file on relaynet2 `main`).

Not included: the thesis and its experiments, the `relaynet` simulation package, and the defense
material. The five figures copied from the thesis (`canonical_qpsk_rayleigh_ci.png`, `e6_*`) are
regenerated only in relaynet2. `paper/ieee/check_numbers.py` runs here and reads the thesis chapters from a
relaynet2 clone named by `THESIS_REPO` (default `../relaynet2`).

## License

The code and the simulation results are under the [MIT License](LICENSE). Two parts are not covered by it:

- The manuscripts (the text, figures and PDFs in `paper/` and `docs/`). All rights stay with the author.
- The robot-route data, derived from the DICHASUS CA02 recording by F. Euchner and M. Gauger
  ([DaRUS](https://doi.org/10.18419/DARUS-2507)), which is under CC BY 4.0. See
  [`FIELD.md`](supplementary/dfe_study/transfer200/FIELD.md).
