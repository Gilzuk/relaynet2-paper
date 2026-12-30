# What First-Round ACKs Reveal About HARQ Retries After Local Packet Recovery

Research revision, 30 December 2026. This is the network study. The published project drafts on receiver computation and device energy are separate.

- [Four-page manuscript](HARQ_Retry_Calibration.pdf)
- [LaTeX project](HARQ_Overleaf.zip)
- [Simulation, packet banks, trial data and analysis](HARQ_Replication.zip)
- [Follow-up chart](comparison.png)

## Main result

A receiver can get more first ACKs while leaving either easier or harder packets for a combined retry. The decisive quantity is the fraction of the timely local successes that would also succeed after combining. Even knowing the full receiver and the first ACK rate can leave this overlap unknown. Equation (4) bounds the remaining retry success rate. The empirical bands condition on the link bank. They are not confidence intervals.

The ordinary decoder always runs. Optional local joint detection reuses the same samples only before feedback is due. The HARQ buffer keeps the original observation. A repeat of the same bits adds its ordinary soft metrics before quantization. The scheduler issues grants and the receiver never requests retries on purpose. Early predictive ACK/NACK, cancellation of a committed grant and incremental redundancy are outside this simulation.

The earlier full-availability result against a fixed unaware scheduler does not measure the contribution of updating retry probabilities. With a matched first-round adaptive comparator the incremental delivery effects in the follow-up are −0.034 and −0.010 percentage points. Both 95% intervals include zero. The result concerns selection in HARQ statistics and the limits of estimation. There is no demonstrated net battery saving or universal scheduler advantage.

## Reproduction

Unpack HARQ_Replication.zip into a new directory. Run commands from the extracted directory with Linux, Python 3.12, gcc, g++ with OpenMP and the pinned packages. A TeX installation with IEEEtran is needed only for the manuscript.

    python3 -m pip install -r requirements.txt
    bash run.sh

This checks SHA-256 of all 30 frozen inputs and rebuilds the site comparisons, interval calculations and both plots. The link-level timing and combining checks are supplied as CSVs. To regenerate those and all packet banks from the physical-layer code, run the following first in a fresh copy.

    bash regenerate.sh
    bash run.sh

The extractor reads one byte per potential outcome row. From low to high the six bits are first CRC, first payload correct, local-policy first CRC, local-policy first payload correct, combined CRC and combined payload correct. Bits 6 and 7 are unused. Names rc and nb denote the LDPC and TBCC simulations. They do not certify RedCap or NB-IoT implementations. The local model is the air policy with fixed penalty 0.5 in link_source/device.py. It learns from the first 6000 development packets per profile and code. Only the last 2000 provide the scheduler's calibration. The original policy and primary banks derive from Gilzuk/relaynet2-paper commit 6901b17. See link_source/input/LICENSE. Floating-point and compiler differences may affect exact reproducibility across systems.

## Reading the files

- protocol.md records the evaluation plan and timing of changes. It is an internal record.
- results/selection.csv estimates joint masses and the sharp range over feasible selective completion laws. The independent-availability point uses theta. results/budget.csv conditions on completed local successes under caps on total recorded decoder iterations or passes. The TBCC caps are sensitivity proxies even when too short for the full ordinary decoder, which always completes by assumption. A cap only filters the extra path.
- results/combining.csv gives paired counts of payload successes. Only the status of the second decode changes in this audit. All site runs combine.
- results/trials.csv has 11,520 rows including secondary settings. results/confirmation.csv has 2,688 rows, restricted to the primary setting with new packet and site draws. Counts are policy runs. The independent units are 64 and 96 paired site trials per code, respectively. Both banks share development data.
- The means files contain Table I and Fig. 2 inputs. The effects files subtract each control from transfer. half95 is a paired t half-width. half4 applies the four-contrast Bonferroni correction to Direct 10. Secondary comparisons are exploratory. Positive delivery is favorable and negative risk is favorable. Do not infer equivalence from a confidence interval that includes zero.
- direct, strong and direct200 use 10, 50 and 200 prior observations. cold uses 10 and an ordinary prior. first changes only first ACK predictions. known still has finite table error. greedy uses immediate success. MLWDF here is an age and success weighted proportional-fair heuristic using an exponentially smoothed ACK rate. split policies alternate reserved downlink and uplink opportunities, without borrowing. The replay checks that split policies preserve the entire uplink grant sequence via a rolling checksum and identical delivery.
- Trial metrics include dl and ul percentages, edge delivery, expiry per 100 arrivals, retry100 per 100 arrivals, retry100good per 100 correct deliveries, Jain fairness over terminal delivery counts, mean delay for correct deliveries only, and risk in squared percentage points. The final estimate is logged for diagnostics even where unused. In switch and heterogeneous scenarios the theta column records the unused base draw. See Trial::avail for actual availability. Noisy scenario risk uses the nominal context reference, not the posterior given corrupted labels.
- Link-code seeds and shapes are explicit in generate.py and confirm.py. Site seeds are 320000 + 10000 × scenario index + replicate and 810000 + replicate. The same site streams are used across codes. The simulator draws independent row indices with replacement. Repetitions and deadlines follow the first-service row regardless of later channel state.

To build the paper, unpack HARQ_Overleaf.zip and run pdflatex main.tex twice. Both vector figures are included.
