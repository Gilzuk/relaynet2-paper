# Search for conditions where the pretrained network beats a trellis

The author asked to keep trying until there is a real gain. A search over many conditions finds lucky winners, so:
- exploration uses development seeds only (81..., 82...) and every attempt is listed here, including those that fail;
- a gain counts only against the best trellis tried, which gets the same pilots, the same lookahead of five symbols and
  the same offline family data (as a prior for its branch values), with its settings tuned like those of the network;
- a condition that looks good is tested once on fresh seeds, with a protocol committed first.

## Attempt 1 (`explore1.py`): long memory, few pilots, co-channel interference
Result: no gain on clean channels. The best trellis beats the network at 3, 7 and 11 taps with 64, 256 and 4096 pilots
(4 states and a feedback tail suffice). With an interferer at 6 dB the network leads at 64 pilots (0.168 against 0.178 for the
linear DFE and 0.181 for the best trellis), but at an error rate that is of no use, and at 4096 pilots the trellis leads.

## Attempt 2 (`explore2.py`): interference and impulsive noise at usable error rates
The trellis gets two upgrades: a clipped branch metric min(e^2, c) and an offline prior for its noise predictor. Three taps.
Result: with impulses the clipped trellis wins from 64 pilots on (32 pilots: network 0.0161, trellis 0.0175). At SIR 14 the
trellis wins. At SIR 10 the network wins with few pilots: at SNR 20 and 64 pilots 0.0039 against 0.0070 (linear DFE) and 0.0075
(trellis); from 4096 pilots the trellis leads again.

## Attempt 3 (`explore3.py`): the same interferer against the strongest classical answers, in short frames
Two objections to attempt 2: a receiver may re-estimate from its own decisions during the payload, and a joint trellis can
model the interferer. All receivers now may re-estimate; the joint trellis identifies the interferer blindly by
Viterbi training on the pilot residual; a genie version knows its taps. Also three weaker interferers with the same total power.
Result: the gain of attempt 2 does not survive. With one interferer the blind joint trellis reaches 0.0005 to 0.0001 at 64 pilots
against 0.0020 for the network, and at SIR 8 it wins everywhere. With three interferers the self-refining trellis leads. The
only near-tie is 32 pilots with 256 payload symbols at SIR 10 (network 0.0022, joint 0.0021).
Flaw found: every receiver used only the in-phase part, although the quadrature part carries the interferer.

## Attempt 4 (`explore4.py`): both signal parts, very short frames
All receivers may use I and Q (linear DFE and network: 24 inputs; trellis: linear cancellation from 11 Q samples, or none; joint
trellis: complex metric). Phase from the whole frame. 8 to 32 pilots, 64 or 256 payload symbols, one or three interferers.
Result: with one interferer at SIR 8 and 8 pilots the 32-unit network leads clearly: 0.0078 against 0.0190 (64 payload symbols)
and 0.0077 against 0.0135 (256). From 16 pilots the joint trellis wins. With three interferers the trellis and the network are
close: no resolved gain at SIR 8, a gain at SIR 4 only at error rates above 0.13.

## Attempt 5 (`explore5.py`): the joint trellis learns from the whole frame
In attempt 4 the joint trellis got its start values from the pilots alone. Here Viterbi training runs over pilots and payload from
several random starts, and the start with the best likelihood is kept. Real multiplications per payload symbol are counted:
128 per pass of the joint trellis (64 branches, complex residual), against 800 for a 32-unit forward pass plus training.
Result: no unconditional gain. Trained on the whole frame from 8 or 16 random starts, the joint trellis reaches 0.0018 to 0.0009
at SIR 8 against 0.0078 for the network. It needs the whole frame in memory and 8,000 to 25,000 multiplications per symbol. With
at most 9 passes (1,152 multiplications) it has 0.0212. At SIR 12 cheap joint trellises are about as good as the network.
A 64-unit network is not better than a 32-unit one.

## Attempt 6 (`explore6.py`): one frozen network for a range of conditions, against classical receivers of similar cost
The network is trained once over SNR 14 to 26 dB and SIR 4 to 14 dB and not adapted (800 multiplications per symbol, lag 5).
The classical priors come from the same data. New hybrid: joint trellis started from the pilots and refined over the frame
up to 7 times. Classical receivers may re-estimate over the whole frame, and get their best setting per condition.
Result: with 64 payload symbols the frozen 32-unit network has the lowest BER of all receivers except the 8 x 8 joint trellis in all
five conditions, by 51% at SNR 20 and SIR 8 but only 4% at SIR 6. With 256 symbols it leads at SIR 8 for SNR 20 and 25 only.
Taken to confirmation: PROTOCOL.md.

Audit note: `provenance_audit.py` reports attempt 5 as stale because an import guard was added to `explore5.py` after its run. Attempts
1 and 5 were rerun with the current code; both tables are byte-identical to the committed ones.

## Improved network, development (`gru.py`)
A bidirectional recurrent network that reads the whole frame, 32 units per direction, 6,976 multiplications per symbol. One
CPU training of 2.3 million frames (seed 900, SNR 14 to 26 dB): at SNR 20 dB, packets without error 0.81, 0.91 and 0.99 at SIR 4, 8 and 12 dB.
The training range was then widened to SNR 0 to 26 dB; seed 900 is not used further.

## Online training (`online.py`)
Site with strong echoes, SNR 20 dB, SIR 8 dB, one network per start, 3000 validation frames, packets without error; best of two learning rates:
before 0.078; after 64 known packets 0.406 from the trained network, 0.485 from the widely trained one (0.402 before), 0.177 from random weights (0 before). With 256 and 1024 packets, 600 steps each
(these runs ended after the protocol was committed): 0.469 and 0.451 from the trained network, 0.562 and 0.562 from the widely trained one, 0.210 and 0.205 from random weights; the rate 5e-3 was
better than 1e-3 throughout. 4096 packets were not reached (time limit). A smoke test of 40 frames showed that the classical receiver also gains much from the same packets.

# Two receivers in one device (exploration on the frames of `fair_trellis.npz`, already used)
Requested by the author. The 10-unit network (860) decodes every packet; the 6,976 trellis search repeats only those that fail. Error-free packets at SIR 4/6/8/10/12 dB, with an ideal packet check:
0.902/0.944/0.984/0.997/0.999 at 2304/2105/1627/1130/926 multiplications on average, against 0.887/0.935/0.978/0.993/0.998 for the 6,976 trellis alone. A trellis pair (860, then 6,976) gives
0.888/0.936/0.978/0.995/0.998 at 2996/2153/1711/1358/1044. Without a packet check, the network's own confidence can select the packets (threshold 0.1 on its expected number of bit errors: 0.893 at 2690 at SIR 4 dB).

# Robot route (exploration on points 0 to 99 of 200, trained on 0 to 69, checked on 70 to 99)
Echoes there are weak (main tap 93% of the energy in the median; relative size of the next two 0.17 and 0.12) with arbitrary phases. Error-free packets at SIR 4/8/12 dB, SNR 20 dB: networks as published 0.24/0.49/0.72 and 0.23/0.46/0.70;
after 1500 further steps of 256 packets 0.57/0.80/0.91 (both); from random weights 0.16/0.73/0.87. Classical, cell values fitted and search tuned on the same points: 860 search 0.72 at SIR 4 dB, 0.89 at 8 dB; 6,976 search 0.83 at 4 dB
(0.39, 0.43 and 0.69 with the old cell values). So the fitted 860 search is ahead of the briefly trained network.

# 3GPP standards (exploration, `3gpp/`)
- **One resource block, uncoded** (`ofdm.py`, `ofdm.csv`): both signals have one factor each. A classical joint receiver with 118 multiplications per element is within 1 point of one that knows both channels (4 dB SIR: 68.7 against 69.5% blocks without error). Nothing for a network to save.
- **EC-GSM-IoT** (`gsm.py`, `classic.py`, `net.py`; dropped at the author's request): GMSK bursts, typical urban, 20 dB SNR, 0 dB SIR: bit errors ignoring the interferer 21.6%, linear canceller 12.3%, joint trellis of 64 states with known training sequences 0.45%, two more passes 0.21%,
  told the channel 0.08%. Networks after short training (10 units, 400 steps of 512; 24 units, 600 of 128): 20.9%, as if the interferer were ignored. Longer training was not tried.
- **NB-IoT with code, CRC and fading** (`nb.py`, `nb_explore.py`), 20 dB SNR, SIR 0/5/10 dB, correct blocks: simple 0.484/0.703/0.886; networks of 10 and 24 units (900 and 450 steps) 0.487/0.707/0.888 and 0.487/0.706/0.886; joint with 2 starts 0.931/0.940/0.955, 4 starts 0.948/0.950/0.961, 8 starts 0.960/0.962/0.967.

# Trellis with table metrics (`cortex_m4/rx_q.c`, `-DTABLE`; targets `*_table`)
|z-u-v|^2 needs 22 instead of 128 real multiplications per sample and pass; the other operations are additions. **The comparisons "at equal multiplications" in this folder therefore charge the classical receiver about five times too much in multiplications.**
Clock cycles on the CV32E40P hardly change, because additions, memory and comparisons dominate: 6,976 search 5.72/5.51/4.73/4.73/5.31 million (`-O3`, before 6.04/5.80/5.03/5.03/5.55), with `-Os` 7.25/6.93/6.09/6.09/6.61 million (before 6.96/6.66/5.84/5.84/6.35), so slightly more.
Decisions agree with the first version on the packets tested (one of 40 differs for the small search at 4 dB). At `-O3` the network (0.50 million) and the small search (0.56 to 0.69) cost about the same number of cycles.

# Neural selector (exploration, `3gpp/selector.py`)
At the author's request the network now decides which receiver runs. First look on flat Rayleigh blocks (42,000 for training, 14,000 for the check, SNR 5 to 25 dB, SIR -3 to 15 dB), area under the ROC curve, best single threshold / linear rule / network with 8 hidden units:
simple receiver succeeds 0.854/0.981/0.989; block can be rescued at all 0.923/0.952/0.976; a joint attempt succeeded, seen before decoding 0.936/0.961/0.980; further attempts help 0.879/0.888/0.913.
From here on everything uses the channel models of the standard (EPA, ETU) and the measured robot route (`link.py`). Correct blocks at 20 dB SNR, SIR 0/5/10 dB, 1,000 blocks each: simple 0.45/0.70/0.87 (EPA), 0.39/0.67/0.86 (ETU), 0.43/0.69/0.87 (robot, first half);
joint, 4 starts 0.88/0.92/0.94, 0.72/0.83/0.89, 0.87/0.92/0.95; told both channels 0.98 to 1.00. With a slope but no curvature in the channel model ETU gave 0.68/0.78/0.86.

# Peeks (exploration, `3gpp/peek_data.py`, `peek.py`, `logs/peek_*.txt`; idea of the author)
36,000 blocks for training, 12,000 for the check (EPA, ETU, robot first half). Two more classifiers: after the short searches of a joint attempt, and after the first of three rounds of the channel decoder. The second one is almost certain (AUC 0.998); the first adds nearly nothing.
Work in units of a joint attempt, a decoding costing D; correct blocks at most 0.3 points below no selector. The numbers are in the logs. Not confirmed on new blocks yet.

# Network as quick decoder (exploration, `3gpp/quick.py`)
One look at the block gives both channels, then 1 or 2 refinement steps. 2,500 steps of 255 blocks. Mean share of correct blocks over EPA, ETU, robot (first half) and SIR 0, 5, 10 dB at 20 dB SNR, multiplications per block in thousands: networks 0.793 (117), 0.799 (239), 0.807 (254); simple 0.668;
search with 1, 2, 4 starts 0.762 (41), 0.856 (59), 0.873 (82). **The search is better with a quarter of the work.** Joint search with hard instead of soft decisions (cheaper on a chip): 1 to 4 points worse at the same number of starts.
- A smaller quick decoder (12 units, 3,500 steps): 0.785 with 50 thousand multiplications, between the searches with 1 start (0.762, 41) and 2 starts (0.856, 59). The quick decoder is given up.

# Integer receiver with selector (exploration, `3gpp/chip/rx.h`, `rx.py`, `rx_sel.py`)
Integers against floating point, 1,000 blocks each, any of five tries correct: EPA 0.857/0.841, ETU 0.804/0.800, robot first half 0.856/0.839; no overflow. Decisions on the chip identical on 12 blocks.
Thresholds by the coordinate search of the earlier tests gave jumpy curves (linear rule 0.72 of the work at 0.21 points lost, 0.63 at 0.28). **With a smoother search (price per lost block) and the 36,000 training blocks the network and the linear rule are about equal** (0.64 at 0.17 points): part of the network's earlier advantage came from badly tuned thresholds of the rule.
With 300,000 training blocks (both) and thresholds from 60,000 others, on the 48,000 blocks of before: 0.62 (16 units) against 0.67 (linear) at 0.16 points lost, 0.57 against 0.61 at 0.28, 0.54 against 0.58 at 0.41. 32 units are not better than 16.

# RedCap (exploration, `3gpp/redcap/`)
LDPC table (base graph 2, set 4) and TDL tables from the published Sionna package 0.19.2; every encoded word fulfils all parity checks. 150 packets per point, simple / joint: 0.52/0.98 (TDL-A30), 0.56/0.99 (TDL-C300), 0.53/0.99 (robot) at SNR 20, SIR 0.
SNR 0 to 20, SIR -3 to 15 dB, correct after 0, 1, 2, 3, 4 joint attempts: 0.638, 0.779, 0.783, 0.785, 0.786 (TDL-A30), million cycles 5.4, 10.6, 14.5, 18.3, 22.1: attempts after the first are not worth it, so the reference has one.
Development packets (30,000), work relative to no selector: linear rule 0.458 at 0.12 points lost, networks 0.403 at 0.10 to 0.11. Without a selector but with fewer iterations: 0.84 at 1.0 points (14), 0.73 at 2.5 (10).
Complete receiver on the chip, 12 packets, four builds: decisions and results identical, cycles within 2.3% of the sum of the parts.

### Deadline of NB-IoT, 12 ms (threshold blocks, `3gpp/chip/deadline.py`)
Correct blocks (million cycles used), mean of EPA, ETU and half 0 of the route; thresholds for the clock chosen on one half of the blocks, read on the other:
| clock | simple stage first | joint attempt at once | network, old thresholds | linear, thresholds for the clock | network, thresholds for the clock |
|---|---|---|---|---|---|
| 100 MHz | 63.9% (0.41) | none in time | 63.9% (0.33) | 64.1% (0.35) | 64.1% (0.34) |
| 125 MHz | 63.9% (0.41) | 78.6% (1.44) | 71.7% (0.50) | 78.9% (0.87) | 78.9% (0.84) |
| 140 MHz | 63.9% (0.41) | 78.6% (1.44) | 75.4% (0.63) | 79.2% (0.80) | 79.3% (0.77) |
| 160 MHz | 79.9% (0.92) | 78.6% (1.44) | 79.8% (0.74) | 80.1% (0.79) | 80.1% (0.73) |
| 240 MHz | 79.9% (0.92) | 79.9% (1.74) | 80.3% (0.78) | 80.6% (0.82) | 80.7% (0.78) |
| 400 MHz | 81.6% (1.48) | 80.7% (2.03) | 81.5% (0.95) | 81.7% (0.97) | 81.7% (0.91) |

The average time says little about a deadline: a joint attempt with its decoding takes 1.43 million cycles and needs about 120 MHz on its own.

### More than one interfering cell (`3gpp/chip/crowd.py`, `crowd3.py`)
Receiver and selector as published in the final NB-IoT test, 2,000 blocks per case. Correct blocks simple / no selector / network, and a receiver told the strongest cell's channel / told all (up to three):
- EPA, same total interference: 1 cell 64/85/85, told 88; 2 equal 62/68/68, told 72/82; 3 equal 61/64/64, told 68/75; 4 equal 59/62/62; 8 equal 59/61/61. Second cell 6 dB weaker 64/73/72, 10 dB weaker 65/78/77. ETU is worse: 2 equal 59/63/63.
- Each cell as strong as the single one: EPA 2 cells 49/55/55, told 62/79; 3 cells 41/45/45; 4 cells 31/33/33.
- The selector still saves 31 to 46% of the cycles and loses at most 0.3 points, without new training.
- A joint attempt for two unknown cells (64 states, floating point, 8 starts, two attempts, 500 blocks): EPA 60 -> 70% (receiver for one cell in the same prototype 67%), ETU 65%, two cells of full strength 48 -> 61%; told all channels 77 to 84%. 24 starts instead of 8: 71 against 69% on 250 blocks. At least four times the states and larger equations for 2 to 6 points; not followed further. What is missing is knowledge of the channels: 8 known symbols for three unknown channels.

### One HARQ retransmission for RedCap (`3gpp/redcap/harq.py`, `harq_test.py explore`)
Threshold packets, 10,000 per channel and case (TDL-A30, TDL-C300, first half of the route; second channel static or new):
- Delivered after both transmissions, simple / full: static 75 to 80 / 87 to 90%, new channel 83 to 87 / 92 to 95%.
- **First try, reliabilities only**: the network saves 52 to 63% of the cycles of both transmissions but loses 0.7 to 1.1 points, more than the linear rule (0.4 to 0.8). A selector on the first transmission only loses the same: a skipped joint attempt leaves poorer reliabilities for the second transmission.
- **Second try, samples kept** (*late*): a skipped joint attempt is made up when the second transmission needs one. Network 50 to 60% saved, 0.03 to 0.34 points lost; linear rule 47 to 54%, 0.03 to 0.27 points.
- Simple stage alone on the first transmission and everything on the second (*wait*): 4 to 6 points fewer packets than full and hardly less work (6 to 12%).

### One HARQ retransmission for NB-IoT (`3gpp/chip/harq.py`, `harq_test.py explore`)
- Weighting of the two copies, 2,000 blocks in four cases: none, noise from the known elements, from the data, from both. Differences up to one point, no consistent winner; the known elements were taken, as for RedCap.
- Threshold blocks, 20,000 per channel and case. Delivered after both copies, simple / full: static 72 to 74 / 86 to 92%, new channel 84 to 86 / 95 to 97%.
- Network: reliabilities only 38 to 49% saved, 0.0 to 0.6 points lost; *late* 37 to 47% saved, -0.02 to 0.26 points. Linear rule, late: 35 to 45%, 0.12 to 0.35 points.
- Cycles + price x lost blocks against the linear rule (late): 0.982 to 0.996; one upper bound above 1 (route, new channel: 1.008). Nothing was changed because of it.
- Simple stage alone on the first copy, everything on the second (*wait*): 34 to 52% saved, but 2 to 3 points fewer blocks and 15 to 20 more transmissions per 100.

### Repetitions (`3gpp/chip/rep.py`, `rep_test.py explore`)
- First version averaged the known elements as well: the search fell from 85 to 75% correct blocks at 2 and 4 copies (EPA, weak, other cell repeats), because the other cell's symbols there differ from copy to copy. With the first copy alone on these eight elements: 86 and 83%. Kept.
- One copy: output identical to the receiver of the letter, number by number (500 blocks).
- 12,000 threshold blocks per case (fewer above 64 copies). *Weak, same*: simple / full 74.6 / 84.5% at 8 copies, 84.6 / 86.9% at 32, 86.8 / 87.1% at 128, equal from 512 on. *Random*: the search adds 1 point at 2 copies, 0.1 to 0.3 from 4 on. *Strong*: simple 100% from 1024 copies on.
- Selectors: at most 0.1 points lost from 8 copies on; saved 21 to 72% (weak), -0.2 to 29% (strong). Letter's selectors on 2 and 4 copies without training: 12 to 48% saved, up to 0.15 points lost. Network against linear: better up to about 64 copies, equal beyond.

### Memory of earlier blocks (`3gpp/chip/history.py`, `warm.py`)
Suggested by the author ("momentum"). Exploration, NB-IoT, sequences of 40 blocks per device, fixed SNR and SIR, EPA and ETU with 1 or 5 Hz Doppler, 10 to 160 ms between blocks (assumed). No protocol, not a final test.
- **Outcomes remembered by the selector** (did the simple stage and the search deliver, last value and running average; three trainings, 57,600 blocks): no gain. All cases together the network saves 40.7% without and 39.8% with memory, 0.20 and 0.16 points lost; cycles + price x lost blocks equal (12.117 and 12.112 million). Failures do come in runs (EPA 1 Hz, 10 ms: 90% after a failure, 5% after a success), but the measurements of the present block already show it. Judgement with memory assumed 40% dearer.
- Limit for any selector (knows all outcomes in advance): 68% saved.
- **Search started from the channels found last** (`warm.py`, no selector, 134,400 blocks, 3,360 devices; phase of the other cell random in every block): first attempt right in 52 instead of 49%, 83.0 instead of 81.3% delivered, 0.90 instead of 0.96 attempts per block. Channel hardly changed (1 Hz, 10 ms): ETU 80.8 instead of 76.8% delivered and 14% fewer attempts, EPA 86.4 instead of 84.5% and 9% fewer. At 5 Hz and 160 ms the first attempt gets worse (46 instead of 52%, 30 instead of 39%).
- Control with the memory of another device: +0.5 points delivered (another starting point helps a little by itself), but slightly more attempts. The memory itself is worth 1.2 +- 0.1 points over all cases, up to 3.8.
- A first run with 19,200 blocks and without the control gave the same picture.
- Not done: with the selector, cycles on the chip, RedCap, measured route, a rule for when the memory is too old.

### Receiver with memory (`3gpp/chip/mem.py`, `mem_test.py explore`)
- Development blocks (60,000): full 80.7% delivered, full + memory 82.0%; network without memory 80.4% and 43 to 44% saved, with memory 81.6% and 45%; linear with memory 81.7% and 38%.
- The control in `warm.py` had suggested that the memory itself is worth more (1.2 of 1.7 points); there the own phase was kept from block to block and a third of the cases had 10 ms between blocks, which the timing of NB-IoT does not allow. See `mem_control.py` for the final conditions.
- The cost of a judgement was first measured with random weights (200 cycles, they saturate); measured again with trained ones (909) and thresholds tuned again before the test. The thresholds did not change.

## Better starts (`3gpp/chip/starts.py`, `3gpp/redcap/starts_rc.py`)
- Only the shape of the other cell stored, own channel as in the letter: 82.7 -> 83.1 to 83.3% delivered after four attempts. Random realistic shapes that are not selected: no gain (82.7).
- Ceiling: one attempt from the true channels of both cells delivers 86.7 (EPA), 83.9 (ETU), 85.9 (route) against 84.4, 77.6, 83.9.
- Also stored: how far the own channel is moved from the estimate on the known elements. Four independent searches: 84.1 to 84.3%. The gain is in the later attempts (one attempt: 80.2 -> 80.7), which now look elsewhere instead of repeating the first. A first version of this comparison showed 2.6 points; a wrong shift had made the reference worse (81.5). `starts.py check` now compares the reference with the letter's receiver bit by bit.
- The cycles of one attempt depend on the block: 1.02 to 1.11 million between sets of 24 blocks. A first comparison on different sets made the new starts look 9% more expensive; on the same blocks it is 0.2 to 0.5%.
- **RedCap: nothing found.** Four searches, about 50 candidates each: 78.6% for all of them and for the letter's starts. It makes a single attempt, and the first attempt gained little for NB-IoT too.
