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

## Part D: a tanh output in the online rule
Protocol committed in 4774ef0. Same random start, true symbols as targets, 10 dB, fresh blocks. Differences are BER of
the network minus BER of the closest linear rule.

| Family data (160,000 examples) | 1 pass | 30 passes | 300 passes |
|---|---|---|---|
| linear output | 0.01428, linear | 0.01395, linear | 0.01312, below threshold (0.073%, -0.00068) |
| tanh output, squared error | 0.01429, linear | 0.00960, nonlinear (0.42%, -0.00424) | 0.00887, nonlinear |
| tanh output, logistic loss | 0.01428, linear | 0.00966, nonlinear (0.39%, -0.00401) | 0.00890, nonlinear |
| Adam per sample, tanh output | 0.01474, linear | 0.00936, nonlinear (0.41%, -0.00436) | 0.00874, nonlinear |

| Own channel, one pass | 4096 pilots | 65,536 pilots | 1,048,576 pilots |
|---|---|---|---|
| linear output | 0.01107 | 0.00966 | 0.00944, linear |
| tanh output, squared error | 0.01097 | 0.00974 | 0.00862, below threshold (0.144%, -0.00131) |
| tanh output, logistic loss | 0.01108 | 0.00981 | 0.00761, nonlinear (0.22%, -0.00230) |
| Adam per sample, tanh output | 0.01188 | 0.00993 | 0.00693, nonlinear (0.34%, -0.00318) |
| least squares | 0.00961 | | 0.00946 |
| offline network adapted on 4096 pilots | 0.00819, nonlinear (0.21%, -0.00197) | | |

- Reading "partial fix" holds: a tanh output makes the online rule nonlinear, but on its own channel only with
  1,048,576 pilots.
- The output layer is a cause of the linearity of the online rule: with the same data, start and gradient step,
  30 passes suffice behind a tanh output and 300 do not behind a linear one. Adam is not needed.
- The amount of training is a second cause: after one pass, or up to 65,536 pilots, no rule is nonlinear.
- On its own channel the best step at 1,048,576 pilots is the largest of the grid (.3) for `tanh` and `logistic`.
- The offline network adapted on 4096 pilots beats least squares on 1,048,576 pilots by 0.00127 [0.00104, 0.00150].

## Part E: a second channel type
Protocol committed in df1f656. Linear three-tap channel with its strongest tap in the middle, no amplifier, 10 dB.

| Prediction | Outcome |
|---|---|
| P1 control: the frozen offline network is nonlinear on family data | **Not confirmed**: 0.116% [0.105, 0.129] of decisions differ, below the 0.2% threshold |
| P2 the linear-output rule is never nonlinear | Confirmed |
| P3 a tanh output is nonlinear with 30 passes and with 1,048,576 pilots | **Not confirmed**: 0.154% and 0.165% on family data; 0.025% and 0.026% on the own channel |
| P4 nothing from scratch is nonlinear up to 65,536 pilots | Confirmed |
| P5 offline network adapted on 4096 pilots beats least squares on the same pilots | **Not confirmed, reversed**: 0.00241 against 0.00221, +0.00020 [0.00008, 0.00032] |

By the protocol, failure of P1 means that this channel neither supports nor refutes the other predictions about linearity.
P5 compares error rates directly and does not depend on the threshold: the advice "train offline, then adapt" does
not carry over to this channel with the settings used.

Exploratory, not fixed in advance: the threshold is an absolute share of decisions, and the error rate here is about a
third to a quarter of that on the first channel, so it is harder to reach. The gain over the closest linear rule is resolved in the
same cases on family data as on the first channel:

| Family data | BER | Network minus closest linear rule | Minus least squares (0.00313) |
|---|---|---|---|
| linear output, 30 passes | 0.00355 | +0.00007 [0.00004, 0.00010] | +0.00042 [0.00025, 0.00060] |
| tanh output, squared error, 30 passes | 0.00277 | -0.00069 [-0.00082, -0.00056] | -0.00036 [-0.00054, -0.00017] |
| tanh output, logistic loss, 30 passes | 0.00260 | -0.00084 [-0.00098, -0.00070] | -0.00053 [-0.00073, -0.00031] |
| Adam per sample, tanh output, 30 passes | 0.00239 | -0.00090 [-0.00101, -0.00079] | -0.00073 [-0.00089, -0.00058] |
| offline network, frozen | 0.00289 | -0.00048 [-0.00061, -0.00035] | -0.00024 [-0.00043, -0.00004] |

On the own channel no rule is more than 0.0001 better than least squares with 1,048,576 pilots.

Limits: the offline step (.003) and the adaptation step (.01) were carried over from the first channel and not tuned here,
while the online rules were tuned; Adam per sample reaches a lower BER than the offline network, so that network can
probably be improved. The best step of `tanh` and `logistic` at 30 passes is the largest of the grid (.3).

## Part F: tuned retest on both channel types
Protocol committed in e585f10. New training runs, tuning blocks and test blocks; relative criterion. "Gain" is the BER of
the network relative to its closest linear rule, with its 95% interval.

| Prediction | First channel (saturated) | Second channel (linear, strongest tap in the middle) |
|---|---|---|
| Q1 frozen offline network nonlinear, family data | Confirmed, -29% [-31, -28] | Confirmed, -29% [-33, -25] |
| Q2 linear output never nonlinear | Confirmed, at most -0.6% | Confirmed, at most -1.9% |
| Q3 tanh output nonlinear, family data, 30 passes | Confirmed, -31% (both losses) | Confirmed, -17% and -21% |
| Q4 nothing from scratch nonlinear up to 65,536 pilots | Confirmed | Confirmed |
| Q5 offline network adapted on 4096 pilots: nonlinear, beats least squares | Confirmed, 0.00757 against 0.01104 (-0.00348 [-0.00385, -0.00311]) | Confirmed, 0.00204 against 0.00228 (-0.00024 [-0.00035, -0.00014]) |
| Q6 it beats the linear DFE with the same head start | Confirmed, 0.01124 (-0.00367 [-0.00405, -0.00331]) | Confirmed, 0.00241 (-0.00037 [-0.00046, -0.00028]) |

- By the consequence fixed in advance, the linearity claim covers both channel types and "train offline, then adapt"
  may be called a general remedy, within the limits below. This replaces the failed P5 of part E, whose steps were not tuned.
- With 1,048,576 pilots from scratch, `tanh`, `logistic` and `adam` are nonlinear on the first channel (0.0075 to 0.0076
  against 0.0110 for least squares on the same pilots). On the second only `adam` is (-8% [-10, -6]), and it is not better than
  least squares.
- The output layer also matters during adaptation (tuning blocks only, not a prediction): on the second channel the
  `linear` rule makes the offline network worse at every step above .001 (from 0.0025 to 0.0052 at .1), while `tanh` improves
  it to 0.0020.
- The step of the adaptation on the second channel is the largest of its grid (.3).

Limits: two channel types with three taps, static channel, 10 dB, true symbols as adaptation targets, relay BER only. The offline
data come from the same channel family as the test. No trellis receiver is compared here.
