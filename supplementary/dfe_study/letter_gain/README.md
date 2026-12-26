# A gain over classical receivers: short frames with co-channel interference

Search log: `SEARCH.md` (six attempts, development data). Confirmation: `PROTOCOL.md`, committed in 7b870cf before the only
run on fresh seeds. Tables: `gain_confirm.csv`, `gain_confirm_differences.csv`.

**Primary test passed.** SNR 20 dB, one co-channel interferer at SIR 8 dB, 13 known symbols, 64 payload symbols. A frozen
32-unit network (800 multiplications per symbol, lag 5, no training at the receiver) has BER 0.0084:

| Receiver | BER | Network relative to it, 95% interval |
|---|---|---|
| Joint trellis from the pilots, refined over the frame | 0.0136 | -38% [-46, -30] |
| Widely linear DFE, re-estimated on its decisions | 0.0185 | -55% [-58, -51] |
| Joint trellis on the whole frame, 9 passes (1,152 mult.) | 0.0204 | -59% [-63, -54] |
| Trellis with I/Q cancellation, re-estimated | 0.0213 | -61% [-64, -58] |
| Joint trellis on the whole frame, 5 passes (640 mult.) | 0.0484 | -83% [-84, -81] |
| *Reference:* joint trellis, 65 passes (8,320 mult.), whole frame stored | 0.0018 | network has 4.8 times its BER |

All ten conditions, against the best classical receiver other than the reference:

| SNR / SIR | 64 payload symbols | 256 payload symbols |
|---|---|---|
| 20 / 6 | not resolved, +4% [-6, +16] | loses, +39% [24, 55] |
| 20 / 8 | wins, -38% [-46, -30] | wins, -22% [-31, -10] |
| 20 / 10 | wins, -45% [-54, -32] | loses, +25% [9, 46] |
| 15 / 8 | not resolved, -6% [-12, +0.4] | loses, +31% [22, 40] |
| 25 / 8 | wins, -68% [-73, -62] | wins, -59% [-66, -50] |

## What may be claimed
A compact network trained offline beats the classical receivers tested *at similar arithmetic* on short frames
with one interferer, for SIR 8 to 10 dB and SNR 20 to 25 dB. It is not the best receiver without a limit on arithmetic and memory: the joint
trellis with many starts wins everywhere, and on development data 25 passes (3,200 multiplications, 4 times the network) already
gave 0.0057. Without an interferer the trellis wins (attempt 1), as the article reports.

Limits: simulation; one static channel family; the network and the classical priors were trained on the family they are tested on;
the network's range of SIR and SNR covers the test points; relay BER, not destination; no channel code; arithmetic counts
multiplications of the detectors and leaves out the least-squares steps of the classical receivers and the network's tanh.
Shorter frames favor the network because classical receivers have little to estimate from.

## SNR sweep, 0 to 20 dB (`sweep.py`, `sweep.csv`, `sweep.png`)
SIR 8 dB, 13 known and 64 payload symbols. Network and priors trained on SNR -2 to 24 dB, classical settings tuned per SNR on separate
frames, 3000 fresh frames, five networks. Best classical receiver other than the 65-pass joint trellis:
- 0 to 8 dB: the trellis with I/Q cancellation has 2 to 5% fewer errors than the network, a small but resolved loss;
- 10 and 12 dB: the network leads by 4% [2, 5] and 4% [0.3, 8]; 14 dB: 5% [-0.2, 11], not resolved;
- 16, 18, 20 dB: it leads by 15% [8, 21], 20% [11, 27] and 29% [20, 37].
- The 65-pass joint trellis wins from 8 dB up. At 6 dB and below it loses to the network.
At 20 dB the lead is smaller than in the confirmation (38%), where the network was trained for 14 to 26 dB only.
