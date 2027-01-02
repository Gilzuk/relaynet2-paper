# When do decoder readings pay for themselves?

This exploratory analysis reuses the crossover study’s simulated packets. It does not provide an independent confirmation. The original experiment and its separate hypotheses are documented in Original_Crossover.md and PLAN.md. This analysis uses nominal processing costs only.

## Main result

The readings improve decisions at the same checkpoint in both receivers. Waiting until that checkpoint costs more in RedCap. The estimated net effect favors early decisions in RedCap and later decisions in NB-IoT. With simulated synchronization, both net intervals include zero.

| Receiver and offsets | Waiting cost | Savings from readings | Net savings [95% interval] |
|---|---:|---:|---:|
| RedCap, modeled errors | 16.60 | 11.79 | −4.81 [−8.16, −2.20] |
| RedCap, simulated synchronization | 16.19 | 11.14 | −5.05 [−12.16, 0.66] |
| NB-IoT, modeled errors | 2.68 | 8.20 | 5.52 [2.75, 7.03] |
| NB-IoT, simulated synchronization | 2.52 | 5.08 | 2.57 [−1.34, 5.87] |

Units are modeled cycles per 100 early-policy cycles at matched delivery. Values are rounded separately. The study excludes offline training and synchronization costs and does not measure board energy or deadline compliance.

## What was held constant

- A decides before decoding. B waits four LDPC iterations in RedCap or the first trellis pass in NB-IoT. Its checkpoint classifiers are retrained with failure counts or path diagnostics zeroed. C waits to the same point and uses those readings. A fourth control D delays the original early score until the checkpoint. All can decide before joint detection and all retain normal early completion. Reaching the checkpoint itself reveals that completion has not occurred.
- B retains C’s training subset, targets, 16 hidden units, quantization, optimizer schedule, seeds, and charges for feature processing and scoring. Unchanged heads are reused. Each policy has its own calibrated thresholds. B measures the effect of withholding the readings under this design. It does not simulate a cheaper reduced-input implementation.
- Each receiver uses 9,000 calibration packets. The evaluation reuses 40,000 packets with modeled offset errors and 16,000 with simulated synchronization, spread over eight receiver/channel pairs. For each channel, matched delivery is full delivery minus 0.15 percentage points for RedCap or 0.38 for NB-IoT. We interpolate on the evaluation cost curves after calibration. This estimates a tradeoff and does not certify a single fixed policy in deployment.
- For each channel, delay_cost = 100(B−A)/A, readout_benefit = 100(B−C)/A and net_benefit = 100(A−C)/A. Thus net equals savings from readings minus waiting cost by construction. The waiting contrast includes changes to the policies and which packets reach the decision. It is not a measurement of decoder operations alone. The extra columns reuse_check = 100(D−C)/A and vs_masked = 100(B−C)/B check sensitivity to the control and denominator.
- Equal-weight averages across four channels per receiver. Intervals are pointwise percentiles of 499 paired bootstrap replicates resampling packets within each channel and the three fitted seeds, conditional on the fitted policies and tested channels. One evaluation bank uses different packet draws from the other. The difference between banks cannot be attributed solely to synchronization.

## Reproduce from the archive

Run in the unzipped directory on Linux with Python 3.11 and a C++17 compiler.

    python3 -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
    python3 -m pip install numpy==2.3.5 pandas==2.2.3 matplotlib==3.10.8
    export PYTHONPATH="$PWD/letter_gain/3gpp/real"
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    g++ -std=c++17 -O3 -fPIC -shared replay.cpp -o replay.so
    python3 isolate.py
    python3 isolate_eval.py
    python3 readout_plot.py

The archive includes cached fits. To retrain the masked classifiers, use a second copy without control/mask_*.npz and run these steps. The evaluation checks that masking does not change B’s scores, verifies the original early and informed costs for all channels, and reproduces the original four aggregate net estimates and interval endpoints to numerical tolerance. See control/summary.csv for estimates and intervals and control/channels.csv for raw policy costs per packet. See Decoder_Readings.png for the figure.

