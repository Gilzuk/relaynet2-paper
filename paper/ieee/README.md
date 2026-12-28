# Article and supplementary material

`main.tex` is the article, written for IEEE Transactions on Machine Learning in Communications and
Networking with the IEEEtran journal class. `supplementary.tex` is its supplementary material.
`main.pdf` (9 pages) and `supplementary.pdf` (52 pages) are the compiled documents.

## Build

```bash
bash build.sh
```

`build.sh` runs pdflatex three times on both documents, because each cross-references the other.
The bibliographies `main.bbl` and `supplementary.bbl` are committed, so no BibTeX run is needed.
After a change to `refs.bib` or to the citations, run `bibtex main` and `bibtex supplementary`
after a first pdflatex round and commit the two `.bbl` files.

## Files

| File | Role |
|---|---|
| `refs.bib` | Bibliography of both documents. |
| `figures/` | Figures and generated tables stored beside the article. The map in the repository README names the script behind each one. |
| `secondary.py` | Secondary analyses of the first decision-feedback checks: `figures/secondary.tex`, `seed_rows.tex`, `sat_rows.tex`, `relay_comparison.pdf`, `saturation_sweep.pdf` and `block_tail.pdf`. Reads `review_checks_part_r.csv` and `review_checks_part_s.csv` in `supplementary/dfe_study`. |
| `qos_fig.py` | The policy-selection figure `figures/qos_front.pdf` (supplement), from the files in `supplementary/dfe_study/transfer200/step_control/adaptive_qos/pareto`. |
| `make_figures.py` | `fig_chain.pdf`, `fig_levels.pdf`, `fig_pilot_sweep.pdf` and `figure_values.tex`. It reads thesis results and runs in a checkout of the study repository relaynet2. |
| `site/` | Generator and template of the web page in `docs/`. |
| `REPRODUCE.md` | Replication guide for the experiments. |

Generated files are not edited by hand: rerun the script that writes them.
