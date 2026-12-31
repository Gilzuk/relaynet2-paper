# M6: a trellis that learns from the received signal itself (EM). Protocol

Committed before any test block was generated.

## Question
The fitted trellis of M2 needs training examples, and the pilot-free receivers of Study T were weak: a constant-modulus equalizer (CMA) and a decision-directed trellis with one start and three rounds. Does the full expectation-maximization (EM) algorithm, which needs neither pilots nor examples, change the ranking? EM on a trellis is known (Baum et al. 1970; for unknown linear or nonlinear channels Kaleh and Vallet 1994). Only the comparison is ours.

## Link
The reference link of the paper: three taps, amplifier A = 1.2 and an unknown phase on the first hop, a Rayleigh second hop, 20,000 symbols per block, 19,790 scored. Conditions: this channel at 0, 5, 10, 15 and 20 dB per hop, and nine changed channels at 10 dB. Six are those of `transfer/study.py` (A = 0.7, A = 0.45, hard clipping, first echo with reversed sign, complex echoes, slow phase drift). Three are new: a fourth tap that no receiver expects, and echoes that move within the family with a correlation time of 1,000 or 50 symbols. Secondary: the saturated channel on both hops with the same receiver at both nodes, 10 dB.

## Receivers
- Linear and learned DFE: the first 20 of the 200 stored training runs of `transfer200`, not refitted. The phase is estimated from the whole frame of 2,000 symbols, so that they wait as long as EM does. The published version with 20 samples is also scored.
- Nominal trellis: knows the amplifier law and the middle of the tap range, lookahead 5, same phase estimate.
- `em`: works on frames of 2,000 symbols, each on its own. It starts from the middle of the tap range without the amplifier law, at the blind phase. Ten steps estimate four free complex branch means (odd symmetry) and the noise variance. The last pass gives the decisions. Variants: frames of 200 and 20,000 symbols, three steps, hard decisions instead of probabilities.
- `blind`: the same without any knowledge of the family. 48 random starts, the likelihood picks the winner. Variants: hard decisions, one random start.
- CMA and the decision-directed trellis of Study T. The CMA update of Study T has the wrong sign in its imaginary part. We score the corrected version, and the old one for reference.
- Known channel: exact phase, branch means from the true symbols of the block.

## Test
200 new blocks per condition (seeds from 61,000,000), errors at the relay and at the destination. Intervals: 10,000 resamples of training runs and blocks, independently.

**Primary**, destination BER, 98.75% intervals each:
1. Reference, 10 dB: `em` against the learned DFE. Prediction: at least 10% fewer errors.
2. The nine changed channels, 10 dB, geometric mean of the ratios: `em` against the learned DFE. Prediction: at least 10% fewer errors.
3. Reference, 10 dB: `em` against the nominal trellis. Prediction: fewer errors.
4. Reference, 10 dB, frames of 200 symbols: `em_200` against the learned DFE. Prediction: fewer errors.

A prediction holds if the whole interval lies on the predicted side of the bound. Everything is reported, also where EM loses.

## Expected weak points
`blind` finds a wrong channel in some blocks at 0 dB and at A = 0.45. One random start mostly fails. EM needs a whole frame and more arithmetic than the DFEs.

## Known before this commit
Development blocks (seeds from 90,000,000), relay BER in %, 6 to 16 blocks per condition. Reference, 10 dB: linear DFE 1.53, learned DFE 1.08, nominal trellis 0.71, `em` 0.47, known channel 0.47. 5 dB: 12.9, 11.9, 11.1, 10.3, 10.3. 0 dB: 31.2, 30.2, 30.0, 29.1, 28.9, `blind` 31.8. Reversed echo, 10 dB: 32.7, 38.2, 39.4, 0.47, 0.47. Fourth tap: 4.15, 3.42, 2.72, 2.23, 2.00. Number of steps, starts and symbols in the search were chosen on these blocks.
