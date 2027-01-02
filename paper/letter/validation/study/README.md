# Receiver stopping with measured offset estimates

Start with confirm/Receiver_Validation.pdf. This folder contains a separate simulation study for review. The five-page letter and its original results remain unchanged.

## Design

See confirm/PLAN.md for the primary test and confirm/ADDITION.md for the secondary deployment sensitivity added using the old sync bank during generation, before inspecting any fresh outcomes. These internal records and their file hashes support reproducibility. They do not constitute external preregistration. The prior pilot is documented in START_HERE.md and Original_Crossover.md.

All three arms decide whether to enter joint detection. A decides before each decoding attempt. B waits to the checkpoint with decoder diagnostics masked during training and evaluation. C uses the same checkpoint with diagnostics. The receiver can finish normally before the checkpoint. A fourth, unscored reference always performs full processing. The three seeds index separate trained models. Their mean operating curve is equivalent to choosing a model uniformly at random, with one active score at a time. The masked arm was fitted previously, with other heads and unit costs retained.

Each arm's 19 price indices correspond to the frozen thresholds calibrated at nominal cost. We include Full as a twentieth option for all arms. During the processor sensitivity analysis, we change the cost of decoder work while leaving the candidate thresholds fixed. This differs from retuning thresholds at each multiplier in the previous sweep. Different combinations of these fixed settings may minimize cost for different channels or multipliers.

## Cost calculation

For a fixed receiver arm and channel, let p_i be correct delivery and let F_i and D_i be non-decoder and decoder cycles at setting i. F_i includes scores and feature extraction. Scaling the decoder by x gives F_i + x D_i. At a fixed delivery target p*, choose nonnegative mixing weights with sum 1 and weighted delivery p*. A minimum of this linear objective occurs at a vertex. There are two equality constraints, so a vertex uses at most two settings. Indeed, three positive weights would admit a nonzero perturbation preserving both constraints in both directions. The original weights would then be a midpoint.

For every pair with p_i < p* < p_j use weight (p* − p_i)/(p_j − p_i) at j and the remainder at i. Include any exact-target setting by itself. Each candidate mixture supplies one line. The cheapest cost is their pointwise minimum, a piecewise-linear function. Comparing the two locations means comparing two such functions. There need not be a unique crossing. This finite-library calculation uses standard linear optimization. Its exactness on calibration data says nothing about transfer to new channels.

The rule chooses C if the mean minimized cost of A exceeds that of C on the three calibration profiles, otherwise A. B quantifies the checkpoint contrast. It cannot change which of A and C is cheaper. We compare this rule to always using A for RedCap and C for NB-IoT and to the original single-line extrapolation based on the 1× calibration mixtures. Processor multipliers of 0.075, 0.15, 0.20, 0.35, 0.75, 1.5, 3 and 7.5 are new. The 1× point is reported separately. An excess of 1% means 1% more cycles than the cheaper of A and C on the test curve. No other location or oracle is included in this denominator.

## Interpreting matched and fixed results

1. Matched delivery is a tradeoff comparison. On each test profile we match the full receiver's correct delivery minus the specified loss allowance. Selection of mixture weights uses the aggregate test curve for every arm. This answers which location could cost less after matching.
2. The deployment audit fixes one mixture per arm from pooled calibration data. The expected delivery of this randomized mixture is evaluated without drawing extra mixture coins. The result is a channel-specific estimate. It need not hit the target.
3. The supplementary conservative audit chooses one price index per arm by minimizing mean cycles subject to the budget on each older synchronization profile. It uses no fresh outcomes to select an index. The old synchronization sample contains only 2,000 packets per profile. No confidence guarantee is attached to these empirical constraints. Budget compliance on new data is descriptive.
4. The extra profiles Bdouble and EVAdouble are artificial variants with all path delays doubled, using unchanged PDP powers. They are separate from the four primary profiles for each receiver. A new packet on the measured factory route reuses positions from the same route. This experiment provides evidence on those channels, not a population of new sites.

Packet batches use seeds in a disjoint range, with separate draws per profile and receiver. The original channel, synchronization and packet assumptions are retained. The analysis estimates modeled receiver cycles per packet only. No timing, energy, off-chip memory, radio, retransmission, synchronization or training cost is inferred. The scale x changes RedCap decoder setup and iterations or NB-IoT trellis passes. NB-IoT path closure remains unscaled. See replay.cpp for the accounting.

## Reproduce

Linux with Python 3.12, GCC and G++. Use a copy of the archive for regeneration. No network is needed after installing dependencies.

    python3 -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
    python3 -m pip install numpy==2.3.5 pandas==2.2.3 matplotlib==3.10.8 reportlab==4.4.10
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    export PYTHONPATH="$PWD/letter_gain/3gpp/real"
    g++ -std=c++17 -O3 -shared -fPIC replay.cpp -o replay.so
    sha256sum -c confirm/*.sha256
    python3 confirm_eval.py --check
    python3 confirm_eval.py
    python3 conservative.py --test
    python3 validate_fresh.py
    python3 report.py

The brief uses Open Sans Regular, Semibold and Bold in /usr/share/fonts/truetype/open-sans or OPEN_SANS_DIR. The analytical and validation scripts work without that font. The old-bank check runs a small bootstrap solely as a code test and verifies old point estimates. Only confirm/summary.csv reports the new primary estimates. To regenerate the predictions and single settings separately, run python3 predict.py and python3 conservative.py before evaluation. To regenerate all new packets from seeds, run JOBS=4 python3 fresh.py before evaluation. This builds the integer receivers from source. It can reuse any complete local 250-packet batches. The archive includes the concatenated arrays, with batch seeds, rather than duplicate batch files. Small floating-point differences between library versions can affect quantized outcomes.

## Results index

- confirm/summary.csv and replicates.npz give four-channel means and intervals. Row 0 is the point estimate, followed by 1,999 paired resamples. Columns are waiting cost, benefit from the readings, net benefit. The primary decision uses 97.5% intervals for the two net effects. Other intervals are descriptive. Resampling includes the three fitted seeds and packets within each channel. It conditions on the fitted models, calibration and channel set. Three seeds limit inference about retraining variability.
- confirm/channels.csv and seed_check.csv show per-channel results. A seed of −1 denotes a mixture across seeds. The identity hit rate concerns synchronization. Any false CRC flags even a candidate path that was never reached. As in the previous study, replay conservatively scores any such packet as incorrect for all policies.
- confirm/fixed_audit.csv and conservative_audit.csv show delivery, extra loss in percentage points and mean cycles per packet with settings chosen in advance. The files fixed_rc.csv and fixed_nb.csv have three rows A, B and C, and one column per setting ending in Full. Indexing in conservative_indices.csv starts at 0.
- confirm/predictions.csv, sweep.csv and transfer.csv contain calibration predictions, the nine multipliers for each profile and aggregated non-unit comparisons. An inside indicator of 1 denotes C. The analytical grid uses only the 1× nominal candidate library. The old cost sweep in out/ uses a different evaluation protocol and different packets.
- confirm/frozen.sha256, forecast.sha256 and addition.sha256 allow the main design files, inputs and recorded forecasts to be checked. All results of this extension live under confirm/ and data/*_fresh_*.npz.

