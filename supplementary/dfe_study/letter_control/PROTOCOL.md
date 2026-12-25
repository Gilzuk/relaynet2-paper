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
