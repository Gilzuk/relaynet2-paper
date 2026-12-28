# M5: saturated channels too long for a table of averages. Protocol

Committed before any test block was generated.

## Questions
1. M4 stopped at 11 taps, where the table of averages can still be filled. Does the learned DFE win beyond that?
2. Does the ranking change if the transmitter corrects its own amplifier (predistortion)?

## Link
As in M4. Families: two profiles (first echo 0.5, each next one 0.72 or 0.87 times the last; every tap drawn within 40% of its mean), 15, 21 and 31 taps, static or correlation time 1000 or 50: 18 families, 10 and 15 dB per hop. For question 2, four more families with 15 taps and an ideal predistorter (linear up to the saturation level A = 1.2, then clipping), 10 dB only.

## Receivers
- L, V: linear and Volterra DFE. N: learned DFE, best of eight options (24 or 96 units, two training sets, output layer or all layers adapting during the frame).
- C1, C4, C16, C64: trellis with 1 to 64 states whose branch values are not stored but computed: a weighted sum of the last L symbols passed through one odd curve (33 points). Weights and curve are fitted to the same training frames without the amplifier law; the weights adapt during the frame. This is a Wiener model in a delayed decision-feedback sequence estimator; both parts are known.
- A16: the table trellis of M4 on the newest 11 symbols, blind to older echoes.
- Data, step selection (120 validation frames per family) as in M4. The curve trellis has two more step sizes (0.16, 0.32), because its step is normalized differently.

## Test
300 new blocks per family and SNR, BER at the destination, 10,000 paired resamples of blocks within families.

**Primary**, pooled over the 18 families at 10 dB, 97.5% intervals: (1) C4 minus N, (2) C16 minus N. **Prediction:** both below zero.
Secondary: the same at 15 dB; the four predistorted families. Everything is reported.

## Known before this commit
Two fits at 10 dB, kept. First-hop validation BER, gentle, 31 taps, T=1000: L .0281, V .0250, N .0241, A16 .0169, C1 .0299, C4 .0164, C16 .0143, C64 .0144. Slow, 15 taps, T=1000: L .0863, V .0793, N .0765, A16 .0814, C1 .0935, C4 .0622, C16 .0563, C64 .0547.
