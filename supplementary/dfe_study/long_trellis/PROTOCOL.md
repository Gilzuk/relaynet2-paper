# A few states behind the linear filter, long channels. Protocol

Committed before any trial numbered 700000 or higher was generated.

**Question.** The article recommends the linear DFE on long channels. Does a trellis help there too? A full trellis is impossible (100 symbols of memory). Here the adaptive feedforward filter stays, and only the feedback follows 4 or 16 survivors instead of one path (delayed decision-feedback sequence estimation, known). One state is the linear DFE; this is checked in the code.

**Link.** Channels, code, noise and frames of `../more_learning/cheap/hops.py`: hall at 14 dB with 5, 20, 40, 70 Hz, Echo64 at 11 dB with 70 Hz, both hops, the relay decodes, the same receiver at both nodes. Score per bit: the minimum rule.

**Receivers.** 1, 4 and 16 states, and the article's second look (12+64 later symbols, frozen) on the same trials. Steps chosen per receiver on 300 (Echo64 150) relay trials 257000+ (`tuning.txt`): hall 5/20/40/70 Hz: 1 state .025/.05/.1/.1, 4 states .05/.025/.1/.1, 16 states .05/.05/.1/.1; Echo64 .2 for all; second hop of the hall .025 for all.

**Trials.** 3,000 per speed, 900 on Echo64, wrong frames at the destination, paired differences with 95% normal intervals over trials.

**Predictions.** T1: 4 states minus 1 state is below zero, four speeds pooled. T2: the same for 16 states. On Echo64 the tuning showed no gain in frames with 4 states: no prediction. Second look against 4 states: no prediction. Everything is reported.
