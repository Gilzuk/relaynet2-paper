# Longer saturated channels, trellis with few states

Is the learned DFE the right choice once a saturated channel is too long for a full trellis? Rules: [PROTOCOL.md](PROTOCOL.md), committed (`0d05076`) before any test block. Article Section V-C, Supplementary Section S40.

**Answer: no, for up to 11 taps.** A trellis that keeps 4 or 16 states and reads the older symbols from each survivor makes fewer errors than the learned DFE. Numbers: `results/contrasts.csv` (pooled, with intervals) and `results/summary.csv` (every family).

- `run.py`: channels, fits and tests. `reduced.cpp`: the trellis with few states. `analyse.py`: tables, intervals, and the figure and macros of the article.
- `run_all.sh`: everything, about 20 minutes on four cores. `counts/`: errors of every block (block, node, receiver).
- The fitted receivers (`checkpoints/`) are not stored; `run.py train` rebuilds them from the seeds.
- `wide.py`: larger networks (48 and 96 units), added after the test; they lower the errors of the learned DFE by at most 0.3%.
