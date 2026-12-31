# Stronger relays on the saturated channel

The comparison of Section V-B and V-D and the matching supplementary section: the compact learned DFE against a Volterra DFE,
ViterbiNet with online training, a trellis with a learned table of branch means, and coded relays with soft decoding.

- `m2_strong_relays/`: protocol, code, error counts per block and results, with a README. Copied from
  [Gilzuk/relaynet2](https://github.com/Gilzuk/relaynet2), `experiments/m2_strong_relays` at commit `7b533a61`. The protocol
  was committed there in `68256490`, before any test block was scored.
- `m1_pilot_selector/`: only the four shared files that `m2_strong_relays` imports (channel generator, pilots, trellis and
  neural DFE). The rest of that experiment is not used in the article.
- `m3_unfamiliar/`: the test on unfamiliar channels with few pilots (Supplementary Section S28), with a README. Copied from
  `experiments/m3_unfamiliar` of the same repository; protocol `75c36831`, results `1fc3268b`.
- `m4_long_memory/`: channels with up to 11 taps and a trellis with few states (Article Section V-C, Supplementary Section S40).
- `m5_very_long/`: up to 31 taps, computed branch values, predistortion (Article Section V-C, Supplementary Section S41).
- `m6_em/`: a trellis that learns from the received signal alone (Article Section V-F, Supplementary Section S44).
- `unfamiliar_assets.py`: the same as `paper_assets.py`, for that test.
- `paper_assets.py`: writes the article's tables, numbers and figure from the committed results. It simulates nothing.

The fitted receivers (`checkpoints/`, 30 MB) are not copied. `m2_strong_relays/scripts/run_all.sh` rebuilds them and repeats
the whole study in about 45 minutes on four cores.
