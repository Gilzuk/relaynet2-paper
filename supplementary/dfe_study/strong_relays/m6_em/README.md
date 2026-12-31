# A trellis that learns without known symbols (EM)

The fitted trellis of [M2](../m2_strong_relays/README.md) learns from examples. Here it learns from the received signal alone, with the expectation-maximization algorithm (Baum et al. 1970, Kaleh and Vallet 1994). Rules: [PROTOCOL.md](PROTOCOL.md) (`6ad9e5e`, before the test). Article Section V-F, Supplementary Section S44.

**Answer.** All four predictions hold. At 10 dB EM makes 18.0% fewer errors at the destination than the learned DFE and 8.0% fewer than a trellis that knows the amplifier law. On nine changed channels it makes 10% to 93% fewer than the learned DFE. At the relay it comes within 1.1% of a known channel. Without any idea of the channel it needs many starts, and at 0 dB it then misses in 60 of 200 blocks. Numbers: `results/summary.csv`, `results/contrasts.csv`, `results/verdicts.txt`.

![Relay BER at 10 dB on ten channels](results/em.png)

`bash build.sh` compiles the detectors (needs AVX-512), `python run.py check` tests them against stored counts and exact sums, `bash run_all.sh` repeats the test (about 20 minutes on four cores), and `python analyse.py` writes the tables, macros and the figure. The 20 training runs of the DFEs come from `../../transfer200/fits.npz`.

`cma` in `em.cpp` also contains the update of the thesis code, whose imaginary part has the wrong sign (`cma_T` in the counts). The effect on the results is small.
