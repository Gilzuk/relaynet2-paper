# Bidirectional IoT under interference

Two parallel research drafts share simulated link outcomes. The earlier skipping study is preserved for comparison. Its pre-decode NACK rule and guaranteed retry are not proposed device behavior.

- [Device recovery](device/Device_Recovery.pdf) · [Overleaf files](device/Device_Recovery_Overleaf.zip) · [Device results](device/results/device.csv)
- [Cell scheduling and coordination](network/Site_Coordination.pdf) · [Overleaf files](network/Site_Coordination_Overleaf.zip) · [Site means](network/results/fresh_means.csv) · [Matched comparisons](network/results/fresh_contrast.csv)
- [Replication archive](Bidirectional_Replication.zip) includes source, frozen packet outcomes for site replay, summary tables and figure generators. The repository provides the compiled papers separately. Each Overleaf archive is self-contained with a standard IEEEtran installation.

## Revised network paper

[HARQ retry calibration](network/retry-calibration/) adds a combining audit, bounds under selective processing deadlines, adaptive feedback controls and fresh link simulations. Use the revision for the network claim. Updating first-round ACKs alone achieved similar on-time delivery to updating both stages. The original full-availability comparison below addresses a different baseline.

## What changed

Each downlink command receives a genuine decode. After failure the device can attempt joint detection on buffered observations if the processing deadline permits. Only a passing CRC produces an ACK. The network schedules retries. The terminal transmits feedback and a status response. In the site study the uplink instead carries its own queued traffic under a shared resource budget. Do not add savings across these experiments.

For the scheduling comparison, both arms enable the same priced local processing. Only the rate table changes. At heavy load with a one-epoch delay, on-time delivery increases by 3.10 percentage points for LDPC and 1.33 for TBCC. Uplink delivery drops by 2.71 and 1.40 points. A third experiment measures the cost of increasing uplink priority. This is offline coordination in a synthetic cell. There is no field measurement, online exchange of bids or conformance test.

## Reproduction

Use Linux with GCC, G++, Python 3.12 and the pinned dependencies. Run the following commands from the root of the unpacked replication archive. No GPU is required.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd network
g++ -O3 -Wall -std=c++17 site.cpp -o site
./site > results/site.csv
./site fresh > results/fresh_site.csv
./site guard > results/guard.csv
python3 summary.py
python3 summary.py fresh
python3 guard.py
python3 plot.py
python3 mobile.py
cd ../device
python3 plot.py
```

Regenerate the link outcomes with these commands from the device directory. This overwrites the supplied outcome tables. Re-run the network commands after changing any inputs.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JOBS=6
python3 generate.py dev
python3 generate.py test
python3 device.py
python3 verify.py
python3 plot.py
```

Compile each main.tex twice with pdfLaTeX after generating the figures. Tables in the manuscripts are fixed to the reported run.

## Data and controls

- Device experiments use 6,000 development records per profile per code for fitting and a further 2,000 for site calibration. Independent testing uses 20,000 per profile per code. Every signal is generated from seeded batches of 500. The original development and test passes stored ordinary decoding outcomes first and regenerated exactly the same samples for joint detection. The distributed generator does both in one pass. The verification script checks the full first batch of every test cell, disjoint seeds and consistency of all binary tables.
- Each site lookup file is a row-major byte array with four policy rows and 8,000 or 20,000 columns. The rows are ordinary, trees, priced trees and unconditional recovery. The low three bits record first ACK, correct first decode after any local recovery, and correct combined decode. The last outcome can only be used after first failure. Ordinary detector cost inputs and decoder kernels come from the original project, with the accompanying license in device/input.
- In device.csv, q is grant probability, feedback is transmit energy per feedback occasion in mJ, lambda_mJ prices a correctly avoided repeat and scale multiplies the local recovery cost. Nominal uses q=1, feedback=0.1 and scale=1. The tree policy uses zero price. The air policy uses 0.5 mJ. Energy per valid response includes 1 mJ per transmitted report. net_uJ excludes application reports.
- Site cohorts start at seeds 71235 (exploration), 90235 (fresh comparison), and 113235 (uplink sensitivity). Each has 40 traffic seeds per setting. All reuse the same empirical links. Summary names price and priceBlind are the coordinated and unaware arms, respectively. The similarly named coordinated row in the CSV is the earlier unpriced, equal-weight control. Fresh contrasts subtract the named comparison from price. Exploratory contrasts subtract it from coordinated. Half12 adjusts one metric and comparison over 12 settings. Guard comparisons use the higher uplink weight of 1.50.
- Baselines share the same offered traffic, deadlines and slot count. State labels are delayed but otherwise exact. Profile distributions, costs, code choices, scheduling epochs, price and direction weights are modeling choices. Terminal timing, status-link errors, realistic queue information, fading during delayed retransmissions and reporting overhead require additional validation.
