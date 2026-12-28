# M4: longer memory on the saturated channel. Protocol

Committed before any test block was generated.

## Question
In M2 the averaged trellis beats every other receiver for up to seven taps, but its cost doubles with every tap. Does it still win at 9 and 11 taps, and does it need all its states? If a trellis with few states does as well, long memory is no reason to use a network on these channels.

## Link
As in `../m2_strong_relays`: two saturated hops (Rapp, A = 1.2), 200 pilots, 2,000 scored bits, 5-symbol look-ahead, the same receiver at both nodes, hard decisions forwarded. Families: two profiles (`gentle` continues the taps of M2 with a small tail, `slow` decays slowly; values in `run.py`), 7, 9 and 11 taps, static or correlation time 1000 or 50. 18 families, at 10 and 15 dB per hop.

## Receivers
- L, V: linear and Volterra DFE. N: learned DFE, best of eight fits (12 or 24 units, two training sets, two starts). T: averaged trellis with all 2^(L-1) states.
- R4, R16, R64: the same table of averages, but only 4, 16 or 64 states. The symbols older than the state are taken from the history of each survivor (delayed decision-feedback sequence estimation, a known method).
- Training data (162,000 symbols per set), step grid and selection as in M2, with 120 validation frames per family. The selection favours N.

## Test
300 new blocks per family and SNR. BER at the destination. Intervals: 10,000 paired resamples of blocks within families, conditional on the fitted receivers.

**Primary**, pooled over the 12 families with 9 or 11 taps at 10 dB, 97.5% intervals: (1) R16 minus N, (2) R4 minus N.
**Prediction:** both are below zero, and R16 makes at most 5% more errors than T.
Everything else is exploratory. All families and receivers are reported.

## Known before this commit
Two families were fitted (slow and gentle profile with 11 taps, 10 dB). Validation BER of the first hop: slow, T=50: L .0906, V .0805, N .0754, T .0629, R4 .0718, R16 .0650, R64 .0639; gentle, static: L .0240, V .0212, N .0195, T .0151, R4 .0169, R16 .0151, R64 .0151. These two fits are kept.

## Added after the test (exploratory)
31 of the 36 selected learned DFEs have 24 units, the largest size allowed. `wide.py` therefore fits 48 and 96 units on the 12 primary families at 10 dB and scores them on the same test blocks. The trellises are unchanged. The result is reported whatever it is.
