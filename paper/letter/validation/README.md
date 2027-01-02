# Is This Packet Worth the Effort?

[Five-page letter](Receiver_Letter.pdf) · [Overleaf files](Receiver_Letter_Overleaf.zip) · [Validation brief](Receiver_Validation.pdf) · [Reproduction code and packet data](study/)

The test uses 48,000 fresh packets to compare when the receiver should decide whether to finish decoding. Waiting increased mean cycles by 4.93% for RedCap and reduced them by 6.96% for NB-IoT at matched delivery. Two stress profiles add 8,000 packets. The fixed-settings check uses separately trained policies. All cycle estimates are simulated.

## Build

Use main.tex with pdfLaTeX and BibTeX. The included IEEEtran class and bibliography style, two figure PDFs and values.tex are sufficient. In Overleaf, choose main.tex as the main document and pdfLaTeX as compiler. The numbered receiver diagram is generated directly with TikZ.

For a local build run these commands from this folder.

    pdflatex main
    bibtex main
    pdflatex main
    pdflatex main

## Evidence

- The original experiment is reported in Tables I and II and Fig. 2. See table_data/README.md to reproduce Table II from archived estimates.
- Section V, Table III and Fig. 3 use a separate set of fits. The primary comparison has 48,000 fresh packets on eight profiles. A further 8,000 packets test two synthetic delay profiles. See results/PLAN.md and results/ADDITION.md.
- Use python3 verify.py to compare the values with the included CSVs. Run python3 plot.py with Matplotlib, pandas and NumPy to regenerate Fig. 3. No Python installation is needed to compile the paper.
- See [study/README.md](study/README.md) for the packet-level experiment, replication commands and file descriptions. Run those commands from the study directory. The GitHub link in the manuscript identifies the original receiver project. The validation files on this branch are separate from the published four-page letter.

## Reading the files

The early, masked and informed columns refer to policies E, M and I, respectively. The main validation target is correct delivery under Full minus 0.15 percentage points for RedCap and 0.38 for NB-IoT. The randomized mixtures in the matched comparison use aggregate evaluation curves. The deployment check uses unmodified calibration settings.

In results/summary.csv the two net_benefit rows supply the simultaneous comparison reported in Table III. The table uses 97.5% pointwise intervals to account for two comparisons by Bonferroni. Matched delivery is evaluated per channel. Averaging over the four channels gives equal weight to all profiles. The W and G columns do not have a causal interpretation independent of policy changes.

In results/sweep.csv positive net_benefit favors waiting. The selection rule uses the cheapest calibration mixture at each processor cost. The eight nonunit multipliers share packets. See results/transfer.csv for means and maximum excess over the cheaper matched location. The fresh experiment uses the nominal threshold library across multipliers. The tenfold speedup result in Section IV comes from retuning in the original experiment.

In fixed_audit.csv and conservative_audit.csv, select early for RedCap and informed for NB-IoT. Average the savings against Full over the original four profiles separately for each receiver. Count empirical budget compliance across all ten profiles. The conservative rule selects one price index per receiver and policy from an older synchronization test bank. A budget met on these draws is not a statistical guarantee.

## Review status

Prepared for regular review with author identification. Check the author affiliation and status of prior works before submission. The original letter's title, correspondence address and thesis citation are retained. The final PDF includes the AI disclosure. No changes were made to the thesis, prior public letter or repository.
