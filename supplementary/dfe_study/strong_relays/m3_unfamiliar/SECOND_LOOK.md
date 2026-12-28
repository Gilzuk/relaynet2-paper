# Second look on unfamiliar channels. Protocol

Committed before the new test blocks were generated. Follows `PROTOCOL.md`, which found room that a neural channel estimate did not use.

**Idea.** The first detection yields about 2,000 decisions. They tell more about the channel than 10 or 25 pilots. So the receiver detects the frame, re-estimates its branch table from all decisions of that frame, and detects the frame again with that table. No amplifier law and no network is needed. This is decision-directed iterative estimation, a known principle. It costs the delay of one frame and one more detection per pass.

**Receivers.** The three estimators of the main test (`lmmse`, `rapp`, `neural`) with their published settings, followed by 0, 1 or 3 repeated passes; `genie` knows the table. The one new setting, a noise factor, was chosen on the 300 broad validation frames.

**Test.** 2,000 new blocks per cell and pilot length (10, 25), 10 dB and 15 dB, same receiver at both nodes. Measure and intervals as in `PROTOCOL.md`.

**Primary**, 10 dB, unfamiliar cells, 97.5% intervals, reference `rapp` as in the main test:
1. `rapp` with three passes against `rapp`: predicted at least 5% fewer errors, the bar that the network missed.
2. `rapp` with three passes against `genie`: how much room is left. No prediction beyond "less than half of the room without the passes".

Exploratory: one pass, the other starts, `neural` against `rapp` after three passes, 15 dB, single cells.

**Known before.** A development run (200 blocks per condition) and 50 blocks per condition of the published test, used to check that the published counts are reproduced exactly. Both showed gains in every condition, for example with the other amplifier law and 10 pilots .0223 to .0144 (genie .0096).
