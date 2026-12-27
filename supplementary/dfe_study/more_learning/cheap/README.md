# Cheaper version

WORKDIR as in `../README.md`. `explore3.py gen` writes training frames to a scratch path (edit it), `explore4.py` fits `cheap.pt`; `confirm.py WORKDIR 5|20|40|70|echo`, then `collect`. Protocol committed in 2c9ce24.

**Explorations.** 1: a small correction of existing scores instead of a second filter gains nothing; updating the second filter every 2nd to 8th symbol is harmful at 70 Hz and on Echo64. 2: *doubt*, the share of the scores that contradicts the re-encoded decoded frame, finds 95-99% of the wrong hall frames among the 2-5% most doubtful (Echo64: 69% at 5%, 85% at 10%). 3, 4: second looks on doubtful frames only, from stored filter weights; the 8- and 24-unit networks are not better than fixed weights. `check_first.py`: the first look equals the earlier receiver.

**Confirmation** (`confirm.csv`, 12,900 new trials): K1-K4 confirmed. Bad relay frames in %; products relative to the linear DFE.

| | Halls pooled | products | Echo64 | products |
|---|---|---|---|---|
| Paper's linear receiver (product rule) | 1.419 | 1 | 0.792 | 1 |
| First look, min rule | 1.162 | 1 | 0.512 | 1 |
| Cheap, looks 3+12 | 1.046 | 1.23 | 0.365 | 1.58 |
| Cheap, looks 12+64 (main candidate) | 1.038 | 1.59 | 0.322 | 1.83 |
| Expensive network 24 | 1.004 | 27.8 | 0.044 | 8.3 |

- Main candidate minus paper: halls -0.381 [-0.424, -0.338], Echo64 -0.471 [-0.585, -0.356]. It keeps 92% of the gain of the expensive receiver in the halls and 63% on Echo64; looks 3+12 keep 90% and 57%.
- 8-unit network minus fixed weights: +0.004 [-0.003, 0.011] in the halls, +0.018 [-0.007, 0.042] on Echo64: the network adds nothing here.

**Limits.** Products are counted, not measured, and are averages: one doubtful hall frame costs about 22 times a normal one (looks 12+64) and arrives later. Received samples and one set of filter weights per frame must be stored. Relay only, simulated channels, one SNR per channel type, step tuned per speed.

## Both hops (`hops.py`, `PROTOCOL_HOPS.md` committed in 3bbdaf6, `hops.csv`, 12,900 new trials): H1-H3 confirmed
Wrong frames at the destination in %, same kind of receiver at both nodes:

| | Paper (product rule) | First look, min rule | Cheap 3+12 | Cheap 12+64 | Network 24 (expensive) |
|---|---|---|---|---|---|
| Hall 5 Hz | 1.283 | 1.037 | 0.940 | 0.939 | 0.859 |
| Hall 20 Hz | 1.515 | 1.246 | 1.114 | 1.099 | 1.026 |
| Hall 40 Hz | 1.807 | 1.525 | 1.337 | 1.301 | 1.254 |
| Hall 70 Hz | 2.222 | 1.867 | 1.679 | 1.682 | 1.704 |
| Halls pooled | 1.707 | 1.419 | 1.268 | 1.255 | 1.211 |
| Echo64 | 1.819 | 1.357 | 0.971 | 0.801 | 0.225 |

- Minus the paper's rule: halls -0.439 [-0.484, -0.394] (3+12) and -0.452 [-0.499, -0.405] (12+64); Echo64 -0.848 [-0.995, -0.701] and -1.018 [-1.179, -0.856].
- Share of the gain of network 24: halls 89% and 91%, Echo64 53% and 64%.
- In the halls the second hop added no wrong frame in any trial at 14 dB, so the table equals the relay's. That hop is static, line of sight and equally strong; the test says little about a weak second hop.
- BER in the halls falls by 16-17%, wrong frames by 26%: the frames that are saved had few wrong bits.

**Noise length.** The script first copied the noise of `../../transfer200/factory_link.py`, 5 samples shorter than the signal, so the last 5 received samples of the second hop were read past the end of the array. They lie 547 symbols after the last payload symbol. The noise is now padded in the halls; all 12,000 hall trials were rerun and are identical. Echo64 had the same tail; now padded too, its 900 trials and the 11 dB point of the sweep were rerun and are identical.

## Sweep over SNR, both hops (`sweep.py`, `sweep.csv`, `sweep_plot.py`; descriptive, no predictions)
0 to 20 dB per hop, the same trials (600000+) at every SNR: halls 4 speeds x 300, Echo64 300. Everything frozen; steps were tuned at 14 dB (halls) and 11 dB (Echo64) only. 11 of the 25 points were also computed on Colab (`colab_sweep.py`): equal in every count.

| SNR needed for | Paper | First look | Cheap 3+12 | Cheap 12+64 | Network 24 |
|---|---|---|---|---|---|
| halls, 2% wrong frames | 0 | -0.48 dB | -0.68 dB | -0.71 dB | -0.83 dB |
| Echo64, 1% wrong frames | 0 | -0.18 dB | -0.39 dB | -0.51 dB | -1.17 dB |

(relative to the paper's receiver, interpolated between points)
- Below about 4 dB (halls) and 6 dB (Echo64) nearly every frame is lost with every receiver. From 16 dB on Echo64 no receiver lost a frame in 11,400.
- The products of the cheap version depend on the SNR, because more frames are doubtful: 12+64 in the halls 1.04x at 20 dB, 1.37x at 14 dB, 3.0x at 10 dB, 21.7x at 4 dB; on Echo64 1.0x from 14 dB, 1.9x at 11 dB, 4.2x at 10 dB, 9.5x at 8 dB, more than the network (8.3x). It is cheap only where most frames are decoded; a limit on the number of repeated frames is not tested.
