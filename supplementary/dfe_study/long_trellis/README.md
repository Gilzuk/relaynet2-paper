# A few states behind the linear filter, long channels

Does a trellis help on channels far too long for one? The adaptive filter stays; its feedback follows 4 or 16 competing paths. Rules: [PROTOCOL.md](PROTOCOL.md) (`9d742e4`, before the test). Article Section VI-D, Supplementary Section S43.

**Answer.** In the halls yes: fewer wrong frames at every speed, also fewer than with the second look. On Echo64 hardly: there the second look is better. Numbers: `results.csv`.

`python lt.py WORKDIR tune|test|collect` (WORKDIR: a built copy of `../transfer200`), `python assets.py` writes the article's macros and table. `tuning.txt`: step choice. About 6 minutes on four cores.
