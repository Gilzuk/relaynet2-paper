# Positive control for the linearity test

Work toward a separate letter; not part of the article. `PROTOCOL.md` was committed (076e5b6) before the runs.

    python offline.py WORKDIR   # part A, about 3.5 minutes on 4 cores
    python online.py WORKDIR    # part B, about 20 seconds

WORKDIR is a built copy of `../transfer200` that also holds the unpacked `small_13_*.npz` of `experiments_training.zip`.

## Outcome against the protocol
- Kernel: equal to the archive in all 2000 checked cells at every width.
- Negative control, passed: one unit never differs from the small-signal rule.
- Positive control, passed: at 10 dB the 12-unit offline network differs from the closest linear rule on 0.303% of
  symbols [0.281, 0.327] (threshold 0.2%), with relay BER 0.01032 against 0.01323 (difference -0.00291
  [-0.00319, -0.00265]). Against the small-signal rule it differs on 3.4%.
- Part B, reading B1: on the same channel, 12 units trained online from scratch differ on at most 0.0044% of symbols
  and do not beat the linear DFE (0.01049 archive start, 0.01091 random start, 0.01049 linear). Started from the
  offline weights they differ on 1.8% and reach 0.00871, a difference of -0.00178 [-0.00192, -0.00165].

## Limits
- "Online from scratch" means one pass over 4096 pilots with this update rule. The offline network saw 160,000 examples
  for 30 epochs with Adam. Whether the rule or the amount of training keeps the online networks linear is not separated.
- The network started from offline weights, and the linear DFE started from the LS weights, chose the smallest nonzero pilot step (0.01);
  a finer grid could lower their BER further.
- The gain over a linear rule depends on SNR. At 15 dB the offline network still beats the LS-DFE, but the closest
  linear rule does as well as the network (difference 1.8e-5 [-0.03e-5, 3.8e-5]). There the gain over LS does not
  need a nonlinear decision.
- One channel family, relay BER, static channel within a block.
