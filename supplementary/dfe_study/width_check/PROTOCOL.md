# Hidden units, starting weights and training diversity: protocol

Written and committed before any run in this directory. Exploratory follow-up to a review, made
after all earlier results of the paper were known. All comparisons are paired; intervals are 95%
percentile bootstraps over blocks or trials (10,000 resamples), pointwise, without correction for
multiplicity. Every configuration run is reported, whatever its outcome.

## A. Section X receivers (`section_x.py`)
1. Fixed-destination test: trials 400-599, two halls, 5/20/70 Hz, 14 dB, relay NN2 with 46 inputs, step 0.05.
2. Streaming trials with tuned steps: trials 4600-6599, 120 x 60 m, 14 dB, NN94 and NN22 at the steps of
   `tuned_steps_choice.csv`. Relay frame errors must equal `tuned_steps_frames.npz` in every frame.
Reported: relay payload symbols on which NN2 and the linear rule with the same weights disagree, and
the correct frames of a twin without the tanh. The twin's step is tuned as for the other receivers
(trials 2600-4599, same grid, ties to the smaller step).

## B. Wider online networks (`width_online.py`)
Hidden units H = 2, 4, 8, 12, same kernel and update as NN2. Two starting points:
- `archive`: W_ji = 0.01 sin((j+1)(i+1) phi), v_j = 1/H (for H = 2 this is NN2);
- `random`: W uniform on +-1/sqrt(D), v uniform on +-1/sqrt(H), one fixed draw (seed 20261226).
The archive start gives every unit nearly the same update, so the units may stay copies of each other.
Decision-directed step from {0.0125, 0.025, 0.05, 0.1, 0.2}, chosen per receiver, start and condition on
tuning trials. The linear DFE is tuned the same way.
- Echo64, 70 Hz, 358 inputs, both nodes, soft Viterbi, 12 dB. Tuning: blocks 200-399, lowest mean BER.
  Test: blocks 400-799. Primary: BER of each network minus tuned DFE.
- Halls relay, 120 x 60 m, 14 dB, 5/20/70 Hz, 22 inputs. Tuning: fresh
  trials 10000-10999, most correct frames. Test: trials 11000-12999. Primary: correct frames of each
  network minus tuned DFE-22.
Also reported: disagreements with the linear rule sum_j v_j r_j of the same weights.
Reading: an interval that excludes zero favours one receiver; otherwise unresolved.

## C. Training diversity in Study D2 (`diversity.py`)
Same 160,000 examples and training as `transfer200/study.py`, but drawn from 12 (archived fits), 48 or
192 blocks, equally split over 5, 10 and 15 dB. Training runs 4101-4140 (40 per condition). Test: the
200 shared blocks at 10 dB. Reported: relay and destination BER of LS and the twelve-unit DFE, their
paired difference (two-way bootstrap over runs and blocks). The 12-block row must reproduce the archive.

## Amendment 1 (written after parts A and B at 5 and 20 Hz and Echo64 were seen, before `tuned_echo.py` was run)
On Echo64 every receiver, the linear DFE included, chose the largest step of the grid (0.2); the paper uses
0.05 there. At the chosen steps the loss of NN2 to the DFE at 12 dB is unresolved. Section VIII therefore
needs a comparison with tuned steps. `tuned_echo.py`:
- receivers: DFE + soft Viterbi, NN2 + soft Viterbi, NN2 + learned parity (archived readout weights);
- step grid {0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8}, tuned at 12 dB on blocks 200-399 (lowest mean BER, ties to
  the smaller step), one step per receiver for all SNRs, assuming the Doppler is known;
- test: fresh blocks 800-1199, 8 to 15 dB in 1 dB steps, at the tuned step and at 0.05.
Reported: mean BER, blocks passing 1e-3, first SNR meeting each criterion with its bootstrap shift against
the DFE, and paired differences at every SNR.

## Amendment 2 (written after part B was complete, before `tuned_hall.py` was run)
At 70 Hz in the hall every network chose the edge of the grid (0.2), as NN94, NN22 and DFE46 did in
`tuned_steps_choice.csv`. `tuned_hall.py` repeats that comparison with the grid {0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8}
for DFE22, DFE46, NN22, NN94 and a 12-unit network with 22 inputs (archive start). Tuning: trials 10000-10999.
Test: fresh trials 13000-14999, 120 x 60 m, 14 dB, 70 Hz. Primary: correct frames minus DFE22.
