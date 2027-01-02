# Decoder-cost sweep for the receiver-stopping letter

## Recommendation

Keep the five-page manuscript unchanged. Neither receiver met the specified crossover criterion. Assigning the decision before decoding in RedCap and inside decoding in NB-IoT remains a useful engineering default for the tested designs. The evidence cannot prove that one placement is always optimal. This study is an independent simulation with new packets and newly fitted weights, separate from the manuscript's main results.

## Reading the chart

Both policies also decide before joint detection. The metric is 100 × (cycles before − cycles inside) / cycles before. Positive means moving the decoding decision inside reduces processing. Negative means it increases processing. Each comparison matches the correct delivery rate per channel. A multiplier of 0.1 means the decoder alone costs one tenth as many cycles. The figures use separate vertical scales.

The primary four-channel mean for RedCap at 0.1× was +1.33% [−0.90, 2.60] in the modeled-error bank and −0.66% [−2.80, 2.97] when offsets were estimated. At 1× it was −4.81% [−8.16, −2.20] and −5.05% [−12.16, 0.66]. For NB-IoT at 1× it was +5.52% [2.75, 7.03] and +2.57% [−1.34, 5.87]. Point estimates for NB-IoT favored testing inside across all seven multipliers on both banks. All pointwise intervals on the estimated-offset bank include zero. Averaging does not imply the same result in every channel. In particular TDL-B100 at 10× in the estimated-offset bank favors the inside test, unlike the other three RedCap settings at that cost.

## Forecast check

For fixed threshold mixtures, before minus inside cost is A + xD. A includes all non-decoder work and charged decisions. D is the difference in unscaled decoder work and x is the cost multiplier. At 1× we decomposed matched calibration policies and averaged these components across the three development channels per receiver. Solving A + xD = 0 gives 0.188 for RedCap and 0.128 for NB-IoT, with opposite directions. These are exploratory predictions from calibration data, not measured switching points. Retuning changes both components, so one line need not describe the optimized policies.

We checked the predicted signs on TDL-B100, EVA and the later factory segment for each receiver, excluding training profiles from this count. The predictor chose the cheaper policy in 24/28 settings with modeled errors and 20/28 with simulated synchronization. The constant receiver-specific placements scored 26/28 and 22/28. Mean excess cycles relative to picking the better of these two settings in hindsight were 0.108% and 1.481% for the forecast versus 0.117% and 1.253% for fixed placement. The 28 points reuse packets across multipliers. These are descriptive counts, not independent trials or evidence of predictive superiority.

## Design

- See PLAN.md for the primary test decided before the sweep. The forecast formula was chosen after inspecting one seed's calibration results and run before the evaluation analyses. This is exploratory work, not an external preregistration.
- There are 36,000 training and 18,000 calibration packets. The evaluation uses 40,000 new packets with modeled timing/frequency errors (test, 5,000 per channel) and 16,000 other packets with a simulated synchronization receiver (sync, 2,000 per channel). No packet is counted again just because it was replayed at another cost. All processing is simulated.
- Both links use the original integer receiver and CRC code. Training and tuning use TDL-A30, TDL-C300 and robot0 for RedCap, EPA, ETU and robot0 for NB-IoT. Evaluation replaces robot0 with robot1 and adds TDL-B100 or EVA. The factory channel responses come from the earlier project. These are simulated packet outcomes on measured channel samples. Three fresh 16-hidden-unit network sets per receiver use seeds 0, 1, 2 and the same weights across all costs and both placements. The raw original training weights and per-packet test bank were unavailable here.
- Training and tuning use the original development offset model, including up to 200 Hz inter-cell frequency offset. Evaluation allows 400 Hz. In the first bank the true offsets have additional uniform estimation errors within ±0.5 microseconds and ±50 Hz. The second uses the source's simulated 16-burst synchronization. The two evaluation banks have different packet draws. A change in sign alone cannot be attributed causally to synchronization.
- The receiver can test either before starting each decoding or after four LDPC iterations / one trellis pass if still active. Both control entry to joint detection and NB-IoT repeats. Normal early success and path closure are retained. The model scales decoder start and LDPC iterations, or NB-IoT trellis passes. Other operations retain nominal cost, including the path closure test. Both policies use the same component model. Only decisions actually reached are charged. RedCap uses 20,000 cycles per feature pass and 1,180 per score. NB-IoT uses the network column of parts_nb.csv, including the initial features, joint features/loading and 855.933 cycles per score. Full is evaluated on the same core kernels with no optional scoring. Costs exclude offline training and synchronization and do not establish device timing or energy.
- CRC results control the paths. Packets with any false pass are conservatively counted as lost under both policies, as in the original analysis. Coverage and counts are in channels_*.csv.
- At every multiplier and placement, coordinate search on the calibration bank uses 42 empirical quantile cuts plus always-continue and 19 loss prices. This is a local search. Test curves average across seeds at each price. Per channel, interpolation on the lower convex hull including Full matches a target of Full delivery minus 0.15 percentage points for RedCap and 0.38 points for NB-IoT. No extrapolation. These are retrospective cost comparisons. A live receiver would need a separate calibration to guarantee a target. At 2,000 packets the RedCap target is only three packets below Full, so individual channel estimates can be noisy.
- Pointwise 95% percentile intervals use 499 paired bootstrap resamples of packets within each channel and the same resampled network seed weights across channels, recomputing the target and cost envelope. The summary averages percentage effects equally across four channels, conditional on the fitted policies and empirical channel sets. They quantify packet and seed variation only. Calibration uncertainty and platform error are outside these intervals. No multiplicity adjustment. Individual seeds, half and twice the target loss are sensitivity checks. All main targets were covered in every draw.

## Reproduction

Linux with Python 3.12, GCC and g++. Install dependencies with the commands below in a fresh virtual environment. The included numerical packet arrays, fitted weights and threshold grids allow replay without training. No compiled executable is supplied.

    python3 -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
    python3 -m pip install numpy==2.3.5 pandas==2.2.3 matplotlib==3.10.8
    bash run.sh

For full regeneration create a second working copy excluding data/ and out/ and run bash run.sh --fresh. The simulation assumes Linux fork and uses up to four workers by default. Set JOBS for fewer workers. Fresh fits can vary with platform. audit.py compares the FFT implementation of the original interference integral to the direct kernel on 60 packets per channel. It gave identical integer receiver rows on these 480 packets. check.py verifies delivery and non-selector cycles against the original Python decision code on the calibration packets. The same check was run with the actual scores during tuning. The simulation source and measured channel subset were retrieved from Gilzuk/relaynet2-paper, revision c7f20d2d34115a7ae5bb999823cc2871066b57e8. Original project sources are under letter_gain/3gpp and transfer200. Its PROTOCOL.md pertains to the original paper only.

## Files

- out/summary_test.csv and out/summary_sync.csv give the plotted effects and intervals. out/channels_*.csv separates decoder, decision and fixed costs per packet. The unit is cycles. Full and target are fractions.
- out/paired_*.csv gives matched results by channel, loss target and seed. Seed −1 uses the mean curve. Mode 0 is before and 1 is inside. Each row represents a pair.
- out/cal_forecast.csv and out/forecast_checks.csv show predicted versus measured choices. validations.txt contains the checks across targets and training seeds.
- data/ holds compressed receiver outcome matrices for each bank and channel. out/*.npz holds neural weights and calibration grids. Source files at the archive root implement the new study.
