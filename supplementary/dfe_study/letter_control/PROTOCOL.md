# Positive control for the linearity test

Written and committed before any run. Internal protocol, not an external registration.

## Question
Networks trained online on long channels make almost the same decisions as a linear rule (`../width_check`, at most
1.9e-4 of relay symbols differ). Is the test able to see a nonlinear network, and is it the online training that
keeps the networks linear?

## Common setting
Single hop (the relay), reference three-tap channel of `transfer200`, A = 1.2, 13 real inputs (11 phase-corrected
samples, 2 past decisions), blocks of 20,000 symbols, differential decoding. BER is the relay BER.
Two linear rules are compared with the network at every scored symbol, on the network's own inputs and feedback:
- small-signal rule: sum_j v_j r_j with r_j = w_j'x, the rule used so far;
- closest linear rule: logistic regression of the network's own decisions on x (ridge 1e-6 per sample), fitted on
  separate blocks at the same SNR. A network can be far from the small-signal rule and still linear in its
  decisions, so this rule is the stricter test. It is fitted for frozen networks only.

## Part A: networks trained offline (`offline.py`)
200 archived training runs, H = 1, 2, 4, 8, 12, weights frozen. Closest rule fitted on 20 blocks (31000000+b, 2000
symbols each), tested on 200 fresh blocks (31100000+b), symbols 205-19994. 10 dB is primary; 5, 15 and 20 dB for
H = 12 are secondary. The closest rule is also run on its own feedback, to compare its BER with that of the network.
The kernel must reproduce the archived error counts of every width in blocks 0-9 at 10 dB.

Decision at 10 dB:
- negative control: H = 1 must show 0 disagreements with the small-signal rule;
- positive control passes if H = 12 disagrees with the closest linear rule on more than 0.2% of symbols (ten times the
  largest online value) and its BER is below that of the closest linear rule with a 95% interval below zero.
  Otherwise it fails and the test cannot support the claim.

## Part B: online training on the same channel (`online.py`)
4096 pilots, then own decisions. The sign left by the blind phase estimate is resolved with the pilots.
Update rule of the paper (normalized gradient step). Receivers:
linear DFE from zero, linear DFE from the LS weights, 12 tanh units from the archive start, from a random start and
from the offline weights (run b mod 200, output rescaled on the pilots), the same three without tanh, and the
LS-DFE and offline network with frozen weights.
Pilot step from {.01, .03, .1, .3, .5}, decision-directed step from {0, .003, .01, .03, .1}, both tuned per receiver
on 200 blocks (31200000+b) for the lowest BER at 10 dB. Test: 1000 fresh blocks (31300000+b), symbols 4096-19994.
Disagreement uses the small-signal rule with the current weights.

Reading fixed in advance:
- B1: networks trained online from scratch disagree on less than 0.1% and the network started from the offline
  weights on more than 0.2%: the online training, not the channel or the architecture, keeps the networks linear.
- B2: networks from scratch disagree on more than 0.2%: the claim is limited to the long channels tested before.
- anything else is reported as unresolved.

Intervals are 95% bootstraps with 10,000 replicates: training runs and blocks resampled independently in part A,
blocks in part B. Every configuration run is reported.

# Part C: update rule or amount of training (`amount.py`)

Written after parts A and B were known, committed before any run of part C.

Twelve tanh units, 10 dB, weights frozen after training, channel and test as in part A. "Online rule" is the per-sample
normalized gradient step with a linear output used in part B, here always with the true symbols as targets. "Adam" is the
training of the offline network (mean squared error, tanh output). Starts of the online rule: archive and random, as in
part B. Adam uses its own random start.

**C1, family data.** The 160,000 examples of a training run (4101-4140), shuffled in every pass, tested on 200 blocks
(31500000+b), closest linear rule fitted on 20 blocks (31400000+b).
- online rule, 1, 30 and 300 passes; step from {.003, .01, .03, .1, .3}, tuned per start and number of passes on runs
  4141-4150 and 40 blocks (31800000+b);
- Adam, 30 passes (archived weights), 1 pass, and 30 passes with a linear output.

**C2, own channel.** The network is trained on the pilots of the channel on which it is tested: 200 channels
(31700000+b), 50,000 test symbols each, closest linear rule fitted on 20,000 other symbols of the same channel.
- online rule: 4096 pilots with 1, 30 and 300 passes, 65,536 and 1,048,576 pilots with 1 pass; same step grid, tuned on
  40 channels (31600000+b);
- Adam: 4096 pilots, batch 256, epochs from {30, 300, 1000}, rate from {.001, .003, .01}, tuned on the same 40 channels;
  65,536 pilots, 30 epochs, batch 1024, rate .003;
- least squares on the same pilots, for reference.

A trained network counts as **nonlinear** if it differs from the closest linear rule on more than 0.2% of symbols and its
BER is below that of the rule with a 95% interval below zero.

Reading fixed in advance:
- *the rule*: with the same data and 30 passes, Adam is nonlinear and the online rule is not from either start, also not
  with 300 passes;
- *the amount*: the online rule becomes nonlinear with more passes or more pilots;
- *the pilots*: Adam on 4096 pilots is not nonlinear, so 4096 symbols of one channel do not suffice for either method.
The last can hold together with one of the first two. If the two starts disagree, or C1 and C2 disagree, that is reported
as such. The tuning tables, with the disagreement at every step size, are published.

# Part D: a tanh output in the online rule (`output.py`)

Written after parts A to C, committed before any run of part D. Fresh tuning and test blocks throughout.
12 units, random start of part B, 10 dB, true symbols as targets, weights frozen after training. q is the linear output,
p = tanh(q), G the squared norm of the gradient of q (plus .01) and y the target. Per-sample rules:
- `linear`: mu (y - q) dq / G, the rule of parts B and C;
- `tanh`: mu (y - p)(1 - p^2) dq / G, squared error behind a tanh output, as in the offline training;
- `logistic`: mu (y - p) dq / G, the logistic loss behind a tanh output;
- `adam`: Adam applied sample by sample to the squared error behind a tanh output, moments .9 and .999.
Step from {.0003, .001, .003, .01, .03, .1, .3} for the first three and {.00001, .00003, .0001, .0003, .001, .003, .01}
for Adam, tuned per rule and amount of data for the lowest BER.

**D1, family data** as in C1: 1, 30 and 300 passes; tuning on runs 4141-4145 with blocks 32800000+b (40); test on runs
4101-4140 with blocks 32500000+b (200); closest linear rule fitted on 32400000+b (20).
**D2, own channel** as in C2: one pass over 4096, 65,536 and 1,048,576 pilots; tuning on 40 channels (32600000+b), test on
200 (32700000+b). On the same channels: least squares on 4096 and 1,048,576 pilots, the frozen offline network, and
the offline network adapted on 4096 pilots with the `linear` rule at the step of part B (.01, output rescaled first).

"Nonlinear" is defined as in part C. Reading fixed in advance:
- *practical fix*: a rule with a tanh output is nonlinear on its own channel with at most 65,536 pilots;
- *partial fix*: it is nonlinear only with 1,048,576 pilots or only on family data;
- *no fix*: neither.
If `tanh` or `logistic` is nonlinear in D1 at an amount of data where `linear` is not, the output layer is a cause of the
linearity of the online rule. If only `adam` is, the cause is the plain gradient step.

# Part E: a second channel type (`second.py`)

Written after parts A to C, the single-channel half of part D and the tuning of its family half were known; committed
before any run of part E. No network result on this channel was looked at when it was chosen.

**Channel.** Linear, no amplifier: taps (u0, 1, u2) with u0 and u2 uniform on [.3, .6], normalized to unit energy,
unknown constant phase, white noise. The strongest tap is in the middle, so the channel has a precursor and is not
minimum phase for part of the draws. In the first channel type the amplifier distorts the signal; here any gain
of a nonlinear receiver comes from intersymbol interference alone. Inputs, network, training SNRs (5, 10, 15 dB), test SNR
(10 dB), rules, step grids and the definition of "nonlinear" are those of part D.

- Offline: Adam, tanh output, 30 passes over 160,000 examples of 12 channels, training runs 5101-5140.
- E1, family data: `linear`, `tanh`, `logistic`, `adam` with 1 and 30 passes; tuning on runs 5141-5145 and 40 blocks
  (33800000+b); test on 200 blocks (33500000+b); closest rule fitted on 33400000+b (20). 300 passes are left out for time.
- E2, own channel: the same rules on 4096, 65,536 and 1,048,576 pilots; tuning on 40 channels (33600000+b), test on 200
  (33700000+b); least squares on 4096 and 1,048,576 pilots; offline network (run 5101 + b mod 40) frozen, and adapted on
  4096 pilots with the `linear` rule, step .01, output rescaled first.

Predictions, each reported as confirmed or not:
- P1 (control) the frozen offline network is nonlinear in E1. If not, the second channel says nothing about the others.
- P2 `linear` is not nonlinear in E1 or E2 at any amount of data.
- P3 `tanh` or `logistic` is nonlinear with 30 passes in E1 and with 1,048,576 pilots in E2.
- P4 no rule started from scratch is nonlinear with 4096 or 65,536 pilots.
- P5 the offline network adapted on 4096 pilots is nonlinear and has a lower BER than least squares on the same pilots,
  with the 95% interval of the difference below zero.

# Part F: tuned retest on both channel types (`retest.py`)

Written after part E was known, committed before any run of part F. It repeats the comparison with the two weaknesses of
part E removed, and runs the same script on both channel types ("first": saturated, parts A to D; "second": part E).
All training runs, tuning blocks and test blocks are new. 12 units, 10 dB.

- Offline network: Adam, tanh output, 30 passes over the family data, batch {64, 256, 1024} and step {.0003, .001, .003, .01} tuned.
- Online rules of part D from the random start; step grid {.001, .003, .01, .03, .1, .3, 1}, for `adam` as in part D.
- F1, family data: 30 passes. Training runs 6101-6140, tuning on runs 6141-6145 and 40 blocks, test on 200 blocks.
- F2, own channel: 4096, 65,536 and 1,048,576 pilots. Tuning on 40 channels, test on 200. The offline network (run 6101 +
  b mod 40) is used frozen and adapted on 4096 pilots with rule {`linear` after rescaling, `tanh`, `logistic`} and step
  {.0003, .001, .003, .01, .03, .1, .3} tuned; the pair with the lowest tuning BER is the one tested.
- New control: a linear DFE with the same head start, fitted by least squares to the family data and adapted on the same
  4096 pilots by NLMS, step tuned on the same grid. It separates a gain of the nonlinearity from a gain of the head start.

**Criterion, relative.** The absolute 0.2% of decisions is replaced by the gain. A network is *nonlinear* if the whole 95%
interval of (BER of network - BER of closest linear rule) / BER of closest linear rule lies below -5%. The known results were
used to set it: on the first channel it gives the same verdicts as the old criterion in part D, except that `tanh`
with 1,048,576 pilots passes; on the second
channel these results of part E would pass: the frozen and the adapted offline network, and `tanh`, `logistic` and `adam`
with 30 passes on family data.
Part F is thus a confirmation on new data, not a blind first look.

Predictions, for each channel type:
- Q1 (control) the frozen offline network is nonlinear in F1; Q2 `linear` is never nonlinear;
- Q3 `tanh` or `logistic` is nonlinear in F1; Q4 nothing from scratch is nonlinear in F2 up to 65,536 pilots;
- Q5 the adapted offline network is nonlinear and beats least squares on the same 4096 pilots;
- Q6 it also beats the adapted linear DFE. (Q5, Q6: 95% interval of the BER difference below zero.)

Consequence for the letter, fixed now: Q1 to Q4 on both channels: the linearity claim covers both types. Q5 and Q6 on
both: "train offline, then adapt" may be called a general remedy; on the first only: it is stated for saturated
channels only. No further tuning on the second channel after this part.
