# When Does Skipping a Decode Save Energy in Two-Round HARQ?

[Four-page research draft](Decoder_Retry_Energy.pdf) · [Overleaf archive](Decoder_Retry_Overleaf.zip) · [Study plan](PLAN.md) · [Results](results/results.csv) · [Paired comparisons](results/paired.csv) · [Cost intervals](results/envelope.csv)

This study examines whether deferring a first decode and skipping a last decode can reduce total receiver energy under separate limits on lost deliveries and extra transmissions. Both sides agree in advance on at most one Chase repeat. A deferred first decode triggers an explicit NACK. The terminal listens to every scheduled copy. The model assumes reliable feedback and a guaranteed repeat.

## What changes the decision?

The first gate induces an extra transmission only when the skipped first attempt would have passed CRC. On 20,000 mixed LDPC packets, the neural rule deferred 6,923 times, induced 63 extra copies and lost four baseline deliveries. The last gate cannot cause an extra copy. The paper derives a paired energy identity and constructs simultaneous lower bounds across repeat prices for a fixed menu of policies.

### Modeled receiver energy saved on the mixed profile

All percentages use immediate decoding with a repeat on CRC failure as the reference. Negative values indicate higher cost.

| Receiver | Prior fixed first gate | Tuned pilot, both gates | Neural, both gates |
|---|---:|---:|---:|
| RedCap-like LDPC | 4.08% | 10.08% | 11.62% |
| NB-IoT-like TBCC | −0.05% | 0.39% | 0.43% |

Prior adapts the earlier fixed thresholds to estimated pilot SINR. The original single-copy receiver letter studied processor cycles and included joint interference detection. The exploratory two-copy controller allowed cancellation. Neither percentage can be treated as an energy measurement for this protocol.

Across the four adverse profiles at nominal costs, the neural rule has the largest worst-profile lower bound for LDPC. A tuned pilot rule wins on TBCC. When the profile mixture can also include the reliable link, immediate decoding is the conservative choice. These are simulation results conditional on the energy assumptions. The profiles approximate link behavior and the work includes no hardware measurements or standards conformance test.

## Reproduction

Use a Linux environment with Python 3.12 (tested on 3.12.16), GCC, and a TeX installation with IEEEtran for the manuscript. Run from this directory in a clean checkout. The scripts write to the working directory and overwrite generated files. Set JOBS to change the six-worker default. No GPU or external packet downloads are required.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 simulate.py
python3 study.py test
python3 envelope.py
python3 verify.py
python3 figures.py
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
```

For the plots alone, run `python3 figures.py` with the committed CSVs. This produces both paper figures and the portrait views `Mixed_Energy.png`, `Channel_Savings.png` and `Repeat_Decisions.png`. Fixed pilot refers to the prior threshold in this experiment. It does not represent the single-copy joint detector. For the manuscript alone, extract the Overleaf archive and compile main.tex twice with pdfLaTeX. The manuscript tables use fixed values from the reported run.

### How to audit the run

- The [plan](https://github.com/Gilzuk/relaynet2-paper/commit/d3daacf68d27902a48c45727adfb83c7c719ca73) and [fixed policies](https://github.com/Gilzuk/relaynet2-paper/commit/d88109f6c0e766b70a4036600fd6c46ac7d66ee1) precede the [evaluation results](https://github.com/Gilzuk/relaynet2-paper/commit/20d87368bd3ef9917afa27de7228fc314edbb7db). The worst-profile policy selection is a subsequent analysis of the simultaneous bounds.
- The run uses 40 batches of 500 originals for each code and each of five profiles. All policies see the same potential copies. `verify.py` checks the Boolean event identity, CRC consistency, delivery, extra transmissions, energy, binomial endpoints, the five-profile choice and 20,002 cost points across the two codes.
- `results/results.csv` reports savings relative to immediate decoding. `results/paired.csv` uses each row's named comparator as the denominator for neural savings. The half-widths are pointwise 95% intervals. The simultaneous one-sided bounds cover 130 configurations and three quantities each. Service limits are 0.5% gross lost deliveries and 1% extra copies per original. They do not ensure high absolute delivery.
- `results/envelope.csv` gives the left endpoint in mJ of each winning interval over the four adverse profiles. Crossings compare lower bounds. Energy parameters are modeled from the local project inputs and the assumed controller overheads in `study.py`.
- For optional retraining in a separate checkout, run `python3 generate.py`, `python3 generate.py --confirm`, `python3 policy.py` and `python3 study.py fit` before evaluation. The second generation command supplies the reliable development profile and also recreates unused exploratory data. Only predictors 0 and 2 in the saved weights are used. Legacy cancellation settings are ignored. [cuts.json](models/cuts.json) supplies the operating thresholds, where −100 disables a gate. Use the frozen files to reproduce the reported comparison.
