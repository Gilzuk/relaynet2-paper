# A nonlinear classifier that learns more

Question: can a network with a nonlinear output and more training beat the linear receiver on the long channels of the paper? Relay decoding, soft Viterbi; hall 14 dB, Echo64 11 dB.
WORKDIR is a built copy of `../transfer200`. `python confirm.py WORKDIR 5|20|40|70|echo`, then `collect`. `PROTOCOL.md` was committed (321eae2) before the confirmation.

## Explorations (development trials)
1. `explore1.py`, **no**: tanh or logistic output, 10 extra passes over the pilots, or replay of 4 past symbols per symbol, trained online. Hall at 70 Hz (100 trials), best bad frames: linear DFE 2.9% without extra learning, 3.5-3.6% with; 12-unit network 5.0% linear output, 7.1% tanh. Echo64: the same order (4 trials only). At most 0.12% of decisions differ from a linear rule.
2. `explore2.py`: classifier trained offline on the scores of the linear DFE. The network gains 12-28% of the bad frames over the product rule of the paper, but the min rule or the exact formula gains nearly as much. Linear classifier: none.
3. `explore3.py`: a second linear look with soft tentative decisions of later symbols (classical). Large gain; the best number of later symbols depends on speed and channel.
4. `explore4.py`, `explore6.py`: network that weighs four looks per bit; `explore6.pt` holds the frozen weights.
5. `explore5.py`, reinforcement learning (policy search) of the adaptation step, speed unknown to the agent. First run diverged (learning step too large, `logs/explore5_first.txt`). Second run: 0.702% bad frames against 0.713% for the best single step (-0.011 +- 0.036) and +0.042 +- 0.047 against the step tuned per speed: **no resolved gain**. Even the best fixed step chosen per trial in hindsight gives 0.57%. One policy form, one training run.

## Confirmation (`confirm.csv`, 12,900 new trials): C1, C2, C3 confirmed
Bad relay frames in %:

| | linear receiver of the paper, tuned step | smallest-error rule | linear fusion | network 24 |
|---|---|---|---|---|
| Hall 5 Hz | 0.941 | 0.695 | 0.656 | 0.634 |
| Hall 20 Hz | 1.125 | 0.854 | 0.806 | 0.802 |
| Hall 40 Hz (not trained) | 1.371 | 1.058 | 1.002 | 0.976 |
| Hall 70 Hz | 1.811 | 1.404 | 1.425 | 1.343 |
| Echo64 | 0.968 | 0.099 | 0.146 | 0.096 |

Halls pooled, network minus rival: -0.373 [-0.422, -0.325] (paper), -0.064 [-0.079, -0.049] (smallest error), -0.033 [-0.044, -0.023] (linear fusion).

**Reading.** Most of the gain is classical: the min rule and the second look. The nonlinearity itself adds 3% (against linear fusion) to 6% (against the smallest-error rule) in the halls and nothing resolved over the best rule on Echo64.

**Cost, counted, not measured.** Main products per symbol: hall 66 for the linear DFE, 936 for all looks, about 900 more for the network: about 28 times. Echo64: 1074 against about 8900, 8 times. A single second look with 3 later symbols costs about 3 times in both and takes the halls from 1.312 to 1.002.

Limits: simulated channels, one SNR each, relay decoding only (no second hop), adaptation step tuned per speed for all receivers, delay of the second looks not charged.
