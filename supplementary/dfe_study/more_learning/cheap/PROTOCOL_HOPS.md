# Both hops: confirmation protocol

Written after `hops.py tune` and `hops.py dev` (trials 255000+ and 256000+), committed before the confirmation runs.

The relay decodes, re-encodes and forwards all frames, right or wrong; the destination uses the same kind of receiver. Receivers, weights and alarm level are those of `PROTOCOL.md`; nothing is retrained.
Halls: moving first hop, static line-of-sight second hop, step .025 there for all receivers (tuned with the first look on 1500 trials at 12 dB). Echo64: both hops 70 Hz, step .2.
Same SNR per hop: 14 dB in the halls, 11 dB on Echo64.
**Trials**, new: 500000+b; halls 5, 20, 40, 70 Hz, 3000 each; Echo64 900. **Measure**: wrong frames at the destination, paired, 95% normal intervals over trials. Also reported: BER and blocks with BER at most 1e-3.
**Predictions**
- H1 each cheap version beats the rule of the paper at the destination in each of the five conditions;
- H2 each cheap version beats the first look alone at the destination in the pooled halls and on Echo64;
- H3 in the pooled halls each cheap version keeps at least 75% of the gain of network 24 over the rule of the paper.
