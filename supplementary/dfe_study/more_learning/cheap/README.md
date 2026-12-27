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
