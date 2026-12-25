# Positive control for the linearity test

Work toward a separate letter; not part of the article. `PROTOCOL.md` was committed before the runs
(parts A and B in 076e5b6, part C in 0280570).

    python offline.py WORKDIR   # part A, about 3.5 minutes on 4 cores
    python online.py WORKDIR    # part B, about 20 seconds
    python amount.py WORKDIR own      # part C2, about 3 minutes
    python amount.py WORKDIR family   # part C1, about 15 minutes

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
- "Online from scratch" here means one pass over 4096 pilots. Part C varies the rule and the amount.
- The network started from offline weights, and the linear DFE started from the LS weights, chose the smallest nonzero pilot step (0.01);
  a finer grid could lower their BER further.
- The gain over a linear rule depends on SNR. At 15 dB the offline network still beats the LS-DFE, but the closest
  linear rule does as well as the network (difference 1.8e-5 [-0.03e-5, 3.8e-5]). There the gain over LS does not
  need a nonlinear decision.
- One channel family, relay BER, static channel within a block.

## Part C: update rule or amount of training
Differences are BER of the network minus BER of the closest linear rule, at 10 dB.

| Same 160,000 examples of many channels | Differs from closest rule | Difference in BER |
|---|---|---|
| Adam, tanh output, 30 passes (the archived training) | 0.326% | -0.00320 [-0.00359, -0.00282] |
| Adam, linear output, 30 passes | 0.069% | -0.00070 [-0.00085, -0.00057] |
| Adam, tanh output, 1 pass | 0.047% | +0.00019 [0.00015, 0.00024] |
| online rule, 30 passes, archive / random start | 0.033% / 0.033% | +0.00006 / +0.00006 |
| online rule, 300 passes, archive start | 0.034% | +0.00004 [-0.00001, 0.00008] |
| online rule, 300 passes, random start | 0.069% | -0.00078 [-0.00090, -0.00066] |

A fitted linear classifier of an exactly linear network differs by about 0.03% (part A, one unit), so 0.03% means none.

- Reading "the rule" holds by the criterion fixed in advance: on the same data and passes Adam is nonlinear and the
  online rule is not, also not with 300 passes. It is not the whole story. After 300 passes from the random start the
  online rule has a small resolved gain, below the 0.2% threshold, and Adam loses most of its gain when its output is
  linear, as it is in the online rule. The output and loss therefore matter, and so does the number of passes.
- Reading "the pilots" holds: on 4096 pilots of one channel Adam does not become nonlinear with a lower BER either.
  With more epochs it departs from the small-signal rule but its BER rises in tuning.
- On its own channel the online rule stays linear with 1,048,576 known pilots (0.00985 and 0.00989, against 0.00991
  for least squares on the same pilots). Adam on 65,536 pilots gains 0.00019 over its closest rule [0.00008, 0.00032]
  and equals least squares (0.00993 for both).
- A better nonlinear receiver exists for these channels: in part B the network started from the offline weights had
  0.00871 (other blocks, so not a paired comparison with part C).

Limits: the online rule was not tested with a tanh output; many-channel and single-channel training also differ in the
number of steps, so the value of channel diversity is not isolated; several online settings chose the smallest step of
the grid (0.003).
