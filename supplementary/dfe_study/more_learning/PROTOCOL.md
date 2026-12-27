# A nonlinear classifier that learns more: confirmation protocol

Written after explorations 1-6 (development trials only), committed before `confirm.py` is run.

**Frozen.** `explore6.pt`, "network 24" (24 tanh units, one set of weights for all conditions), and "linear fusion"
trained on the same bits. Training: trials 100000-100479. Nothing is retrained or tuned.
**Receivers**, all with soft Viterbi, relay decoding, same linear first look and the same steps per Doppler: the rule of the paper
(product of adjacent scores), four single looks with the min rule, the look with the smallest error, linear fusion, network 24.
**Trials**, never used before: 300000+b. Hall 120 x 60 m, 14 dB, at 5, 20, 40 and 70 Hz (40 Hz was not trained), 3000 each;
Echo64, 11 dB, 70 Hz, 900.
**Measure.** Relay frames with an error, paired difference per trial, 95% normal interval over trials.
**Predictions** (difference network 24 minus rival, whole interval below zero):
- C1 against the rule of the paper, in each of the five conditions;
- C2 against linear fusion, pooled over the four hall conditions;
- C3 against the smallest-error rule, pooled over the four hall conditions.
On Echo64 no gain over the smallest-error rule or the 64-symbol look is expected. All results are reported.
