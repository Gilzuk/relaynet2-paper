# Confirmation of the gain found in attempt 6

Written after SEARCH.md attempts 1 to 6, committed before the run. `python explore6.py confirm`, once, on fresh seeds (95...).

**Setting.** Saturated three-tap channel (A = 1.2), one co-channel BPSK interferer with its own three taps and phase,
frame of 13 known symbols and 64 or 256 payload symbols, relay BER. 3000 frames per condition.
**Network.** 32 tanh units, 24 inputs, trained by per-sample Adam on SNR 14 to 26 dB and SIR 4 to 14 dB, frozen: no training at
the receiver, lag of 5 symbols, 800 real multiplications and 33 tanh per symbol (the output tanh is not needed for decisions).
Five newly trained networks; their mean BER is compared.
**Classical receivers**, each with the setting that was best for that condition in `gain_dev.csv` and priors fitted to the same
kind of data: widely linear DFE and trellis with I/Q cancellation (both re-estimated on their decisions), joint trellis started from
the pilots and refined over the frame, joint trellis trained on the whole frame with 5 or 9 passes (640 or 1,152
multiplications per symbol). The latter two and all re-estimated receivers need the whole frame before their final decisions.
**Reference, expected to win:** joint trellis on the whole frame with 8 starts of 8 iterations, 65 passes, 8,320 multiplications.

**Primary test**: SNR 20 dB, SIR 8 dB, 64 payload symbols. The gain is confirmed if against *every* classical receiver
except the reference the 95% interval of the relative BER difference lies below -20%. Intervals: bootstrap over frames
and networks. The other nine conditions are secondary and all are reported, including those where the network loses.
