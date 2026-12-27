# Cheaper version: confirmation protocol

Written after explorations 1-4 of this directory, committed before `confirm.py` is run.

**Frozen** (`cheap.pt`): first look with the min rule and Viterbi for every frame; frames with doubt >= .009 get second looks with 12 and 64 later symbols,
two passes each, one frame of warm-up from the stored weights, fused by fixed weights ("linear 12+64", main candidate). Also run: "linear 3+12", and "8 12+64" (8 tanh units).
**Rivals on the same trials**: rule of the paper (product), first look alone, and the expensive "network 24" of `../explore6.pt`.
**Trials**, new: 400000+b. Halls 5, 20, 40 (not trained), 70 Hz, 14 dB, 3000 each; Echo64, 11 dB, 900. Paired differences of bad relay frames, 95% normal intervals over trials.
**Predictions**
- K1 the main candidate beats the rule of the paper in each of the five conditions;
- K2 it beats the first look alone in the pooled halls and on Echo64;
- K3 in the pooled halls it keeps at least 75% of the gain of network 24 over the rule of the paper;
- K4 its main products per symbol, with the measured share of doubtful frames, are at most twice those of the linear DFE in every condition.
Network against linear fusion in the cheap version: no prediction, reported.
**Cost per symbol**, D inputs (22 or 358): linear DFE 3D. A second look with G later symbols costs 3(D+G) per pass, over two frames per doubtful frame. Viterbi, doubt and fusion are not counted (for all receivers alike, or below 40 products per symbol of a doubtful frame).
