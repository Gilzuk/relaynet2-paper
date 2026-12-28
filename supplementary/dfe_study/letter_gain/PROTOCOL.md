# Confirmation of the gain found in attempt 6

Written after SEARCH.md attempts 1 to 6, committed before the run. `python explore6.py confirm`, once, on fresh seeds (95...).

**Setting.** Saturated three-tap channel (A = 1.2), one co-channel BPSK interferer with its own three taps and phase,
frame of 13 known symbols and 64 or 256 payload symbols, relay BER. 3000 frames per condition.
**Network.** 32 tanh units, 24 inputs, trained by per-sample Adam on SNR 14 to 26 dB and SIR 4 to 14 dB, frozen: no training at
the receiver, lag of 5 symbols, 800 real multiplications and 33 tanh per symbol (the output tanh is not needed for decisions).
Five newly trained networks; their mean BER is compared.
**Classical receivers**, each with the setting that was best for that condition in `gain_dev.csv` and priors fitted to the same
kind of data: widely linear DFE and trellis with I/Q cancellation (both re-estimated on their decisions), joint trellis started from
the pilots and refined over the frame, joint trellis trained on the whole frame with 5 or 9 passes (640 or 1,152
multiplications per symbol). The latter two and all re-estimated receivers need the whole frame before their final decisions.
**Reference, expected to win:** joint trellis on the whole frame with 8 starts of 8 iterations, 65 passes, 8,320 multiplications.

**Primary test**: SNR 20 dB, SIR 8 dB, 64 payload symbols. The gain is confirmed if against *every* classical receiver
except the reference the 95% interval of the relative BER difference lies below -20%. Intervals: bootstrap over frames
and networks. The other nine conditions are secondary and all are reported, including those where the network loses.

# Industrial IoT: does sharing the channel deliver more packets? (`share.py`)

Committed before its run. Two short-packet links, each with its own receiver, use one channel. *Taking turns*: one link per slot, no
interference. *Sharing*: both transmit in every slot, symbol-synchronous, and each receiver sees the other link SIR dB below its own signal.
SNR 20 dB, 13 known and 64 payload symbols, SIR 4, 6, 8, 10, 12, 16 and 20 dB, same at both receivers.
Correct packets per slot: 2 (1 - PER) when sharing, 1 - PER without interference when taking turns. PER counts packets with
more than t bit errors: t = 0 (uncoded) and t = 3 (an idealized code correcting three errors, about rate 0.7, same for all).
Network and classical priors: SNR 14 to 26 dB, SIR 2 to 22 dB. Taking turns uses the best classical receiver, with priors fitted
to interference-free data. Classical settings are tuned for the most correct packets on 600 frames per SIR; test on 3000 fresh
frames; five networks; bootstrap over frames and networks.

Questions, all SIR values reported: (1) from which SIR does sharing with the network beat taking turns, by the 95% interval;
(2) does the network deliver more packets when sharing than every classical receiver except the 65-pass joint trellis.
The claim "more capacity than taking turns" needs (1); "because of the network" needs (2) at the same SIR.

# Improved network: whole-frame recurrent receiver (`gru.py`, `gru_eval.py`)

Committed after one development training (SEARCH.md), before the networks below are trained or tested.
**Networks.** 32 units per direction, 6,976 real multiplications per symbol, against 8,320 for the 65-pass joint trellis. It needs the
whole frame before deciding, like the classical receivers that re-estimate over the frame. Not adapted at the receiver.
(a) *CPU set*: seeds 901 to 903, 8000 steps of 256 frames. (b) *T4 set*: seeds 1 to 3, 60,000 steps of 1024 frames, trained by the author
in Colab with the same script; also one of 64 units. The two sets are reported separately and neither is selected by test results.
**Test 1, sharing** as above: SNR 20 dB, SIR 4 to 16 dB, 3000 new frames per SIR, classical settings of `share_tuning.csv`.
*Passed* if at SIR 4, 6, 8 and 10 dB the network delivers more correct packets per slot than every classical receiver except the 65-pass
joint trellis, uncoded and with three errors corrected (8 comparisons with the best receiver, each 95% interval above zero).
**Test 2, BER over SNR**: the 20,000 frames per SNR of `mc.py` part 0, so all receivers see the same frames. The results of
the other receivers on them are known; the new networks have not seen them.
The comparison with the 65-pass joint trellis is reported in both tests, whatever its sign.

# Equal arithmetic (`fair.py`)

Requested by the author; committed before the trellis is tuned and before networks of 10 and 24 units are trained. A smoke test of 60 frames
at one setting suggested that the new trellis search is much stronger than those used above.
**Budgets**, real multiplications per received symbol: 860, 4,080 and 6,976, the costs of recurrent networks of 10, 24 and 32 units.
Counted for the trellis: 128 per pass and symbol, and 464 for each solution of its 11 x 11 system. Not counted: the network's 6 activations
per unit and symbol; the trellis's additions, comparisons and matrix sums. Both read the whole frame before deciding.
**Trellis.** Any search of the form: P random starts, K passes on the pilots, best S kept, R passes over the frame, best likelihood
decided with full traceback; also without the pilot stage. Up to 60 searches costing 80 to 100% of the budget are tuned per budget and SIR on separate
frames (150 frames, then the ten best with two prior weights on 1000), separately for BER and for packets.
**Networks.** One training recipe, no tuning: three seeds per width. CPU set (8000 steps of 256) and T4 set (60,000 steps of 1024) are reported separately.
**Test.** SNR 20 dB, SIR 4, 6, 8, 10, 12 dB, 5000 new frames per SIR, same frames for both. Measures: BER, packets without error, packets with at
most three errors. For each of the 45 cells the 95% interval decides: network, trellis or not resolved. All are reported.
The letter may claim an advantage *at equal arithmetic* only for budgets and SIRs where the network wins here.

# Smallest budget at other SNRs (`fair_snr.py`)

Written after the T4 result at SNR 20 dB and committed before the run (a smoke test of 8 frames only checked that the code runs).
**Question.** Does the advantage of the 10-unit T4 networks (860 multiplications per symbol) hold at SNR 8, 12, 16 and 24 dB, SIR 4, 8 and 12 dB?
**Classical side.** At each SNR, SIR and measure: the receiver and setting that tune best on 1000 separate frames, among the trellis searches within the budget with
three prior weights, the linear DFE, the plain trellis and the one-start joint trellis. The last three were strongest at low SNR in earlier sweeps; they are
admitted whatever their cost. The networks are the three trained ones, unchanged and with one setting for all SNRs.
**Test.** 5000 new frames per point, same frames for both; BER, packets without error, packets with at most three errors; 95% intervals; all 36 cells reported.
**Expected.** An advantage at 16 and 24 dB; none, or the opposite, at 8 dB. The letter may claim an advantage only at the SNRs where the network wins most cells and loses none.

# Saturation, capacity and other channels (`fair_more.py`)

Requested by the author; committed before the run (a smoke test of 8 frames only checked that the code runs). Smallest budget (860), SNR 20 dB, the three 10-unit T4 networks unchanged.
Classical side as in the previous part: the receiver and setting that tune best on 1000 separate frames *of each point*, so it is tuned to every changed channel; the networks are not.
5000 new frames per point, same frames for both, same three measures, 95% intervals, every point reported.
**1. Amplifier saturation**: level A = 0.6, 0.8, 1.0, 1.6 and no saturation, SIR 4 and 8 dB. The networks were trained at A = 1.2 only. The amplifier output is scaled to
the same average power for every A, so SNR and SIR keep their meaning. *Robust* at a level if the network wins most of its 6 cells and loses none.
**2. Interference and capacity**: A = 1.2, SIR 0, 2, 4, 6, 8, 10, 12, 16, 20 dB and no interferer (SIR 99). Correct packets per slot when two links share, 2 x P(correct), assuming
both receivers see the same SIR, divided by the same for taking turns: one packet per slot without an interferer, with the better of the two receivers. *Sharing pays* where the interval is above 1.
This counts packets; it is not the information-theoretic capacity.
**3. Other channels**, SIR 8 dB: weak echoes (taps 1, U(0,.3), U(0,.2)), strong echoes (1, U(.7,1), U(.5,.9)), and two interferers with the same total power.
**Expected.** The network keeps its advantage near A = 1.2 and loses some or all of it at A = 0.6 and without saturation; sharing pays for both receivers from about SIR 2 dB; no expectation for part 3.

# Wide training (`gru_wide.py`)

Committed before the results of the previous part were computed and before these networks were trained.
Three 10-unit networks, same recipe and budget (860), seeds 11 to 13, trained on a T4 over a range of channels: saturation level 0.5 to 4 or none,
second tap U(0,1), third U(0,.9), one or two interferers. Trained once; no choice among versions.
**Test.** The frames and classical results of `fair_more.py` (all three parts), which these networks have not seen, by the same rules. Reported next to the networks trained at A = 1.2.
**Question.** Does wide training keep an advantage where the first networks lose it, and what does it cost at A = 1.2? The conditions of parts 1 and 3 lie inside this training range,
so this shows what one network can cover, not generalization to unknown channels.

# Ten trainings at the smallest budget

Committed before the networks are trained. The main result (budget 860, SNR 20 dB) rests on three trained networks. Seven more are trained with the same recipe on a T4, seeds 4 to 10;
none is left out. The test of `fair.py` at budget 860 is repeated with these seven alone, on the same 5000 frames per SIR and against the same trellis results.
*Confirmed* if the seven win most of the 15 cells and lose none. The result with all ten is then the one to quote, with the spread over the trainings.

# Online training (`online.py`, `online_test.py`)

Requested by the author; committed before the run, after the exploration in SEARCH.md.
**Scheme.** The receiver counts packets that pass the check sum (assumed perfect). When fewer than 70% of the last 100 are correct it asks for known packets, 77 known symbols each, one packet
in four, and goes on receiving with its present coefficients. A copy of the network is trained in the background on the known packets only (Adam, 5e-3, batch 64; 600, 1000, 2000 steps for 64, 256, 1024
packets; one in five held out to choose the step). Between two packets the receiver switches to the copy if it is better on the held-out packets. Earlier sets of coefficients are kept and tried first.
**Test 1.** Site with strong echoes (a new channel in every packet), SNR 20 dB, SIR 8 and 12 dB; three T4 networks, three sets of known packets, 5000 new frames.
Classical receiver, budget 860: with its old cell values and with cell values fitted to *the same known packets*; its search is tuned again in each case on 1000 separate frames.
*Repaired*: the network after training delivers at least twice the error-free packets of before. *Better than classical*: higher than the classical receiver with the same known packets, 95% interval above zero.
Also: the same training from random weights.
**Test 2.** The whole scheme over 1000 packets of the original channel, 3000 of the new site, 1500 of the original one; 256 known packets; training time set to 500 packets (an assumption).
**Expected.** Repaired: yes. Better than the classical receiver with the same packets: no.

# Trained for the site (`gru_site.py`)

Committed before the networks are trained. Of the results of "Online training" only the classical receiver at SIR 12 dB with 1024 packets had been seen (0.850 without error). The letter would say that the advantage holds for networks trained offline for their own
type of channel; so far this rests on one type. Three 10-unit networks, same recipe and budget, seeds 21 to 23, are trained offline for the strong-echo channel only.
**Test.** The strong-echo frames of `online_test.py`, SIR 8 and 12 dB, against the classical receiver whose cell values are fitted to 1024 known packets of that channel and whose search is tuned there. Same
measures and intervals. *Supported* if the networks win most of the 6 cells and lose none. If not, the letter limits the claim to the first type of channel.

**Test 2, version 2** (`online_loop2.py`). Written after version 1 ran: there a fixed threshold of 70% kept asking for pilots on the new site, where even the new coefficients deliver about 50%, and
delayed the return to the old ones. Version 2 compares the last 200 packets with the level measured for the same coefficients after they came into use, and triggers at a drop of 12 points. After 64 known
packets every stored set is checked against its own level (tolerance 20 points): one that fits is used at once, otherwise 256 packets are collected and a copy is trained. New packet streams, 90 runs, and a
second visit to the new site. Both versions are reported.

# Saturation again, classical receiver fitted (`fair_fit.py`)

In "Saturation, capacity and other channels" the search of the classical receiver was tuned at every point, but its cell values were those of the original channel (A = 1.2). The part on online training
showed that fitting them matters on a changed channel. Correction, committed before the run: at the 10 saturation points, weak echoes and two interferers the cell values are fitted to 256 known packets of the
point, the search is tuned again on 1000 separate frames, and the test is repeated on the same 5000 frames. The networks stay as they are, trained at A = 1.2 and without any known packets. The verdict
on robustness is replaced by this one: *robust* at a level if the network wins most of its 6 cells and loses none.

# Two receivers in one device (`pair.py`)

Requested by the author; written after an exploration on used frames (`SEARCH.md`) and committed before the run. SNR 20 dB, SIR 4 to 12 dB, 5000 new frames per SIR, all ten 10-unit T4 networks.
- **Pair**: the network (860) decodes every packet. If the packet check fails, the 6,976 trellis search (setting tuned for error-free packets, `fair_tuning.csv`) decodes it again. The check is ideal: undetected
  errors, about 1 in 65,000 failed packets for 16 check bits, are neglected, and so is the share of the payload that the check takes.
- **Pair without a check**: the search runs if the network's expected number of bit errors, the sum of log(1 + exp(-|L|)) over the payload, exceeds 0.1 (fixed from the exploration).
- **Against**: the 6,976 search on every packet; and a classical pair, the 860 search followed by the 6,976 search with new random starts, with the same ideal check.
- **Measures**: error-free packets, bit error rate, mean multiplications per symbol; 95% intervals over frames and networks.
- **Confirmed** if the pair delivers more error-free packets than the 6,976 search alone at most SIRs, fewer at none, and needs less than half its multiplications at every SIR. The network earns its place in
  the pair if the same comparison of packets with the classical pair is also won at most SIRs and lost at none, with fewer multiplications.

# Robot route (`robot.py`, `robot_test.py`)

Requested by the author; written after the exploration in `SEARCH.md`, which used only the first half of the route, and committed before the second half is used. Channels: the 200 CA02 points of the article, its projection to 10 Msymbol/s,
53 taps, unit energy per point; the wanted link and the interferer come from different points. Only the responses are measured; symbols, common phases, saturation, noise and SIR are simulated.
- **Fitting**, points 0 to 99: networks 1 to 3 trained further on them, *short* (10,000 steps of 256 packets, CPU) and *long* (60,000 of 1024, T4); classical receiver: cell values fitted to packets of these points, and per SIR and budget the best
  of 24 searches and 3 prior weights by error-free packets.
- **Test**, points 100 to 199: 50 packets per point and SIR (4, 8, 12 dB), SNR 20 dB; the same packets for all receivers. Error-free packets, BER, mean multiplications. 95% intervals resample points and networks.
- **Receivers**: network as published, short, long; 860 and 6,976 search; pair with each network; classical pair (860, then 6,976 with new starts).
- **Pair useful on the route** if it delivers at least as many error-free packets as the 6,976 search alone (won or not resolved at all three SIRs, at least one won) with less than half its multiplications.
- **The network earns its place** if the pair beats the classical pair in error-free packets at most SIRs, loses none, and needs no more multiplications. Judged separately for short and long; the long training decides, the short one is reported.
- **Expected**: the networks as published fail; the pair is useful; the classical pair is as good or better, because the 860 search needs only the eight fitted cell values. All points come from one route and are not independent sites.

# 3GPP: NB-IoT downlink (`3gpp/nb_test.py`)
Requested by the author: only NB-IoT and RedCap. Written after the exploration in `SEARCH.md` and committed before the run; fresh seeds.
- **Link**: one NPDSCH subframe, 120 data bits + CRC 24, tail-biting code, one receive antenna, one interfering cell with unknown data and channel, both Rayleigh and constant in the block. SNR 10 and 20 dB, SIR 0, 5, 10 dB, 10,000 blocks each.
- **Receivers**: simple (interferer as noise); joint with 8 starts for every block; simple first, joint (4 starts) once on failure; the same with up to 4 new attempts until the CRC passes; joint told both channels (bound). No network: it was no better than the simple receiver in the exploration.
- **Useful** if the version with repeated attempts delivers at least as many blocks as the joint receiver at all six points (95% interval not below zero) with fewer multiplications on average. The number of channel decodings is reported as well, since each attempt needs one.
- Not claimed: anything for wide RedCap allocations, LDPC codes, 16QAM, cells that are not synchronised, or several interferers.
- A check of the script used 1,000 blocks of the first choice of seeds before this commit; the seeds were then changed (780000000), so all test blocks are new.

# Selector (`3gpp/selector_test.py`)
Written after the exploration and before the test blocks existed.
- **Link**: `3gpp/link.py`, NB-IoT downlink block; SNR 5 to 25 dB and SIR -3 to 15 dB drawn per block. Channels: EPA and ETU of 3GPP, and the **second half** of the robot route, which no part of the 3GPP work has used. 16,000 new blocks per channel (seeds 800001 to 800003).
- **Trained once** on 72,000 blocks (EPA, ETU, first half of the route): network with 16 hidden units per decision, five trainings; opponents with the same decisions and inputs: linear (logistic) rule, best single threshold. Thresholds chosen on the training blocks, at most 0.2 points fewer correct blocks.
- **Work**: joint attempts + D times channel decodings, D = 0.3, 1, 3 attempts, until both are measured on the chip.
- **The network earns its place** if on all three channels and for all three D its work is below that of the linear rule (95% interval over blocks and trainings) while its correct blocks are at most 0.3 points below those of the linear rule and at most 0.5 points below the receiver without a selector.

# Selector with a peek (`3gpp/peek_test.py`)
Written after the exploration, before the test blocks existed. Trained on the 36,000 blocks of the exploration (seeds 810001 to 810003), three trainings; tested on 12,000 new blocks each of EPA, ETU and the second half of the robot route (seeds 830001 to 830003). That half was used once before, for the selector without the peek.
- Work: a joint attempt is 1, a decoding D = 0.3, 1, 3, a decoding stopped after its first of three rounds D/3.
- **The peek helps** if the work of the network with the peek is below that of the network without it (95% interval) on all channels and for all D. **The network earns its place** if it is also below the linear rule with the peek. In both cases correct blocks at most 0.5 points below no selector.

# Complete integer receiver (`3gpp/chip/rx_test.py`)
Written after the exploration (`SEARCH.md`) and before the test blocks existed. The receiver, its features and its classifiers are one integer C program (`3gpp/chip/rx.h`), the same on this computer (correct blocks) and on the simulated CV32E40P (cycles).
- **Trained** on 300,000 blocks (EPA, ETU, first half of the robot route): network of 16 units per decision, three trainings; opponent: linear rule, same inputs, same blocks. **Thresholds** on 60,000 other blocks: least mean of cycles + price x lost blocks, eleven prices, same search for both. The network was not better than the linear rule when both were trained on 36,000 blocks with this search; the size of the training set was then raised once.
- **Tested** on 40,000 new blocks per channel (seeds 895001 to 895003): EPA, ETU, second half of the robot route. That half was used in the two earlier selector tests, so the packets are new but not the places.
- **Cycles**: every part measured on the chip (24 blocks), times how often a block uses it, selector included; checked on 48 further blocks that run completely on the chip.
- **Main setting**, fixed now: price 60 million cycles per lost block, `-O3`. **The selector is useful** if its work is below no selector (95% interval over blocks and trainings) with at most 0.5 points fewer correct blocks on all channels. **The network earns its place** if on all channels its work is below that of the linear rule at the same share of correct blocks, read from the lower convex hull of the rule's eleven settings (this favours the rule), 95% interval. The other prices are reported.

# RedCap (`3gpp/redcap/rc_test.py`)
Written after the exploration (`SEARCH.md`) and before the test packets existed.
- **Link**: one PDSCH packet of 6 resource blocks (1.08 MHz, 15 kHz), 528 data bits, 5G LDPC code (base graph 2), QPSK, one antenna, one unknown aligned co-channel cell; SNR 0 to 20 dB, SIR -3 to 15 dB per packet. Receiver in integers: simple stage per resource block, up to 20 LDPC iterations; on failure one joint attempt per resource block (search of the NB-IoT receiver) and up to 20 more. Reference: this receiver without a selector. More than one attempt is not used: it adds 0.7 points and doubles the work.
- **Selector**: five decisions (start decoding, go on after four iterations, joint attempt, start decoding it, go on after four). Networks of 16 units, three trainings, against linear rules; same inputs, 135,000 training packets and 45,000 for the thresholds, eight prices, all from TDL-A30, TDL-C300 and the first half of the robot route.
- **Test**: 20,000 new packets each (seeds 940001 to 940004): TDL-A30, TDL-C300, **TDL-B100, which the selector has never seen**, and the second half of the robot route (used before for NB-IoT, not for RedCap).
- **Main setting**, fixed now: price 400 million cycles per lost packet, `-O3`. **Useful** and **the network earns its place** as in "Complete integer receiver", on all four channels.

# Deadline (`3gpp/chip/deadline_test.py`)
Requested by the author. Written after an exploration on the 60,000 threshold blocks (`SEARCH.md`) and before the test blocks existed.
- **Rule**: NB-IoT asks for the answer 12 ms after the block at the earliest (TS 36.213, 16.4.2). At a clock of f MHz a block counts only if its decoding ends within 12,000 f cycles. No receiver starts a decoding or an attempt that can no longer end in time.
- **Clocks**, fixed now: 100, 130, 165, 240, 400 MHz; each lies at least 6% above the clock at which one more step fits, because single blocks differ by up to 5% from the mean cycles used here.
- **Receivers**: *fixed*, no selector, with the better of two orders on the threshold blocks (simple stage first, or a joint attempt at once); linear rule and networks of the final test (not trained again), thresholds chosen for each clock on the 60,000 threshold blocks with the price of the main setting, 60 million cycles per lost block. The networks with their old thresholds are reported too.
- **Test**: 40,000 new blocks per channel (seeds 898001 to 898003): EPA, ETU, second half of the route.
- **The network is useful at a clock** if on all channels it delivers at most 0.5 points fewer correct blocks than *fixed* and needs less work (95% intervals). **It is better than the linear rule at a clock** if its cycles + price x lost blocks are lower on all channels (95% interval).
- **Expected**: at 100 MHz no receiver gains over the simple one, because no joint attempt fits; the largest saving at 130 MHz; at higher clocks as many correct blocks as *fixed*. The earlier guess that the network delivers clearly more blocks at a tight deadline was not supported by the exploration once *fixed* may choose its order.

# More interferers (`3gpp/chip/crowd_test.py`)
Requested by the author, who also asked for the limit. Written after an exploration on 2,000 blocks per case of EPA and ETU (`SEARCH.md`) and before the test blocks existed.
- **Nothing is trained or tuned again**: receiver, networks, linear rule and thresholds (price 60 million, `-O3`) are those of the final test, all made for one interfering cell.
- **Cases**: K cells with independent channels and data, aligned in time. *total*: they share the interference power of the block (SIR -3 to 15 dB): 1, 2, 3, 4, 8 equal cells, and two cells with the second 3, 6, 10, 15, 20 dB weaker. *each*: every cell has that power alone, so the interference grows: 2, 3, 4 cells.
- **Test**: 10,000 new blocks per case and channel (EPA, ETU, second half of the route). Bound on 2,000 of them: a receiver told the true channels of the strongest cell, or of up to three.
- **Separation is still useful** in a case if the receiver with the network delivers at least 5 points more correct blocks than the simple stage on all channels (lower end of the 95% interval). The limit is the last case for which this holds.
- **The selector is still useful** if it loses at most 0.5 points against no selector and needs fewer cycles (95% intervals), all channels. Against the linear rule: cycles + price x lost blocks at the same price.

# Retransmission (`3gpp/redcap/harq_test.py`)
Requested by the author. Written after the exploration on the threshold packets (`SEARCH.md`) and before the test packets existed.
- **Link**: the RedCap packet of `rc.py` (redundancy version 0). If the receiver does not deliver it, it is sent once more with RV 2 (start at half of the circular buffer, TS 38.212, 5.4.2.1), same SNR and SIR, new noise, new data of the other cell. Two cases: both channels as before (*static*), or drawn again (*new*). No third transmission; errors of the answer (ACK/NACK) and the time between the transmissions are not simulated.
- **Receiver**: adds the reliabilities of both transmissions and decodes the longer code (41 instead of 19 rows of the base graph; its parts measured on the chip, `harq_parts.csv`). Reference *full*: no selector, one joint attempt per transmission.
- **Selector**: first transmission exactly as in the RedCap test, not trained again. Second transmission: the same five decisions, trained on the packets the own first selector did not deliver (about 52,000 of 240,000), thresholds on 13,000, price 400 million cycles per packet lost after both transmissions. Networks of 16 units (three trainings), linear rule in the same way.
- **Main receiver, fixed now**: *late*. It also keeps the samples of the first transmission; if it skipped the joint attempt then and makes one now, it makes both and pays for both. The simpler receiver that keeps only reliabilities is reported too: in the exploration it lost 0.4 to 1.1 points.
- **Test**: 20,000 new packets per channel and case (seeds 985001 to 985004, 985011 to 985014): TDL-A30, TDL-C300, TDL-B100 (never seen in training), second half of the route (used before).
- **The selector is still useful with a retransmission** if on all channels and in both cases it needs fewer cycles over both transmissions than *full* (95% interval), delivers at most 0.5 points fewer packets after both, and causes at most 0.5 more transmissions per 100 packets. **The network earns its place** if cycles + price x lost packets is below that of the linear rule, both *late*, on all channels and in both cases (95% interval).
- **Expected** from the exploration: 50 to 60% fewer cycles, 0 to 0.4 points lost.

# Retransmission for NB-IoT (`3gpp/chip/harq_test.py`)
Requested by the author. Written after the exploration on the threshold blocks (`SEARCH.md`) and before the test blocks existed.
- **Link**: the NB-IoT downlink block of `rx.py`. If it fails, it is sent once more. The downlink has no redundancy version (TS 36.212, 6.4.3.2), so the second copy carries the same coded bits. Same SNR and SIR, new noise, new known elements, new data of the other cell; channels as before (*static*) or drawn again (*new*). No repetitions, no third transmission; ACK/NACK errors and the delay are not simulated.
- **Receiver**: up to four joint attempts per copy; every decoding of the second copy uses the sum of both copies, each over its noise estimate. Stored from the first copy: the best attempt (smallest residual), or the simple stage if none was made. Added steps measured on the chip (`harq_parts.csv`). Reference *full*: no selector.
- **Selector**: first copy exactly as in the final NB-IoT test, not trained again. Second copy: the same six decisions, trained on the blocks the own first selector did not deliver (about 87,000 of 480,000), thresholds on 22,000, price 60 million cycles per lost block as before. Networks of 16 units (three trainings), linear rule in the same way.
- **Main receiver**: *late*, as for RedCap: the samples of the first copy are kept; if no joint attempt was made on it and one is made now, one on the first copy comes first and is paid for.
- **Test**: 40,000 new blocks per channel and case (seeds 986001 to 986003, 986011 to 986013): EPA, ETU, second half of the route (used before).
- **Rules as for RedCap.** *Useful*: on all channels and in both cases fewer cycles over both copies than *full* (95% interval), at most 0.5 points fewer blocks after both copies, at most 0.5 more transmissions per 100 blocks. *The network earns its place*: cycles + price x lost blocks below the linear rule, both *late*, on all channels and in both cases (95% interval).
- **Expected**: 37 to 47% fewer cycles, up to 0.3 points lost. The second rule may fail: in the exploration the interval of one of six cases (route, new channel) reached 1.008.

# Repetitions, 1 to 2048 copies (`3gpp/chip/rep.py`, `rep_test.py`)
Requested by the author as the last experiment. Written after the exploration (`SEARCH.md`) and before the test blocks existed.
- **Link**: the NB-IoT block of `rx.py` in R copies, one per subframe, R = 1, 2, 4, ... 2048 (powers of two in table 16.4.1.3-2 of TS 36.213). Four copies in a row carry the same symbols, then the scrambling changes (TS 36.211, 10.2.3.1, 10.2.3.4). *Other cell*: *same* = it repeats too and is aligned, its data symbols are equal in the four copies, its known elements are not; *random* = its symbols differ in every copy (`interferenceRandomisationConfig`, or ordinary traffic). *Signal*: *weak* = SNR per copy 5 to 25 dB minus 10 log10 R; *strong* = 5 to 25 dB per copy. SIR -3 to 15 dB per copy. EPA and ETU fading at 1 Hz (constant within 4 ms; TS 36.101 tests 256 copies with ETU at 1 Hz), and the route with a device that stands still.
- **Receiver**: averages the four equal copies; on the known elements the joint attempt gets the first copy alone. R up to 4: exactly the receiver of the letter. More: N = R/4 groups, channel estimates averaged over 16 ms (64 ms from 512 copies on), reliabilities of all groups added; if the simple stage fails, one joint attempt per group, first on half of the groups, then on the rest (*full*: always).
- **Selector**: R up to 4: the selectors of the final NB-IoT test, **unchanged**. More: two questions after a failure of the simple stage (first half? second half?), trained on 49,553 failures over all R from 8 on; price 60 million cycles per lost block and group, because a lost block costs all copies again.
- **Test**: seeds 987001 to 987144; per case 20,000 blocks, for more than 20 groups 400,000 / N (781 for 2048 copies); EPA, ETU, second half of the route, equal weight.
- **Useful**: over the three channels together, in all 48 cases at most 0.5 points fewer blocks than *full*; for weak signals fewer cycles than *full* (95% interval) for every R; for strong signals never more than 1% more cycles.
- **The network against the linear rule** (cycles + price x lost blocks, 95% interval): reported per case. No advantage is expected from about 128 copies on, where hardly anything is left to decide.
- **Reported without a rule**: how many copies the simple stage needs to deliver as many blocks as one copy with the network.

# Eight million packets on a GPU (`3gpp/gpu/big.py`)
Requested by the author, to be more certain of the results. Written before any of these packets existed.
- **What is new**: 25 to 50 times more packets than the final tests; a channel model of the standard that was used nowhere before (EVA, TS 36.101, table B.2.1-3); selectors trained again from zero on new packets. What is *not* new: the receivers (the same C code, converted for the GPU; every run first checks that it gives the same integers as on the CPU), the ranges of SNR and SIR, and the 100 points of the second half of the measured route: more packets there do not add places.
- **Test 1, selectors of the final tests, unchanged**: 1,000,000 packets per channel; NB-IoT on EPA, ETU, EVA, second half of the route (seeds 950000000 and up), RedCap on TDL-A30, TDL-B100, TDL-C300, second half of the route (960000000 and up); -O3 cycles; three networks averaged; price as before (60 and 400 million cycles).
- **Test 2, ten complete repetitions per receiver**: new training packets (NB-IoT 300,000 + 60,000 for the thresholds, RedCap 135,000 + 45,000), one network and one linear rule from zero, 100,000 new test packets on each of the four channels (seeds 970000000 and 975000000 and up). Thresholds for the main price only.
- **Confirmed (test 1)** if on every channel (95% interval) at most 0.5 points fewer packets are delivered than by the full search, cycles + price x lost packets is below the linear rule, and on the channels of the final tests the saving is within 2 points of the value reported there.
- **Confirmed (test 2)** if in all ten repetitions the mean loss over the four channels is at most 0.5 points and in at least nine of ten the network is below the linear rule in cycles + price x lost packets (mean over the channels).
- All results are reported, also per SNR and SIR range, whatever they are.

# Memory of the channels, NB-IoT (`3gpp/chip/mem.h`, `mem_test.py`)
Suggested by the author. Written after the exploration (`SEARCH.md`) and before the test blocks existed.
- **Receiver**: as in the letter, but after a block that a search delivered it keeps the six channel values, the gain and the age (14 words). If there is a memory, the first of at most four attempts starts from it; the others start as before. The first two decisions of the selector also see the memory (there or not, age, misfit of the own channel on the known elements, strength of the other cell). Same C code on this computer and on the chip.
- **Link**: sequences of 40 blocks of one device, SNR and SIR fixed per device (ranges as before), Jakes fading of both cells, phases of both cells random in every block. The other cell is the same one and is active in every block. The first block starts without a memory.
- **Test**: EPA5 and ETU1 (the channels of the NB-IoT tests of TS 36.101) and EVA5 (never seen in training), 30, 120 and 480 ms between blocks: nine cases, 500 devices = 20,000 blocks each (seeds 957000001 to 957000009). The receiver runs in a closed loop: its memory comes from its own decisions. The timing of the standard allows about one block per 25 to 30 ms at most.
- **Compared**: (a) *full* search without memory; (b) *full + memory*; (c) the network and (d) the linear rule with memory; (e) the network without memory, trained on the same blocks with the same recipe. Networks of 16 units, three trainings averaged; 350,000 training blocks (EPA, ETU; 0.5 to 7 Hz, 20 to 1000 ms), 60,000 for the thresholds, price 60 million cycles per lost block, -O3 cycles.
- **The memory is a gain** if over all nine cases (95% interval over devices) (c) delivers more blocks than (a) with fewer cycles, and cycles + price x lost blocks of (c) is below (e). Reported per case as well; it is expected to fade at 480 ms.
- **The network earns its place** if (c) is below (d) in cycles + price x lost blocks over all cases.
- **Not covered**: the measured route (its 200 stored points are about 9 s apart), RedCap, a neighbour that is silent in some blocks, repetitions.
- **Expected** from the exploration: 1 point more delivered than (a), 45% fewer cycles.

# Better starts, NB-IoT (`3gpp/chip/starts.h`, `starts.py`, `starts_rx.py`, `starts_test.py`)
Follows from the control of the memory test. Written after the exploration (`SEARCH.md`) and before the test blocks existed.
- **Receiver**: the letter's receiver with one change: the four attempts with four starts each begin from 16 stored sets of 12 numbers (384 bytes, `starts_nb.json`) instead of a flat other cell. Found by random search on simulated training blocks (EPA, ETU, first half of the route), attempt after attempt, on the blocks the earlier attempts missed. No memory.
- **Compared**, all on the same blocks: *full* search, network and linear rule, each with the letter's starts and with the new ones. All selectors trained again with one recipe on the same 480,000 blocks (EPA, ETU, first half of the route), thresholds on 60,000, price 60 million cycles per lost block; networks of 16 units, three trainings averaged. Cycles of both versions measured on the same 72 blocks, -O3.
- **Test**: 40,000 new blocks each (seeds 95930000 and up) on EPA, ETU, EVA (used neither for the starts nor for the selectors) and the second half of the route (used in earlier tests, never for training).
- **The new starts are a gain** if on every channel (95% interval) the full search delivers more blocks than with the letter's starts, and cycles + price x lost blocks of the network is lower than with the letter's starts.
- **The selector is still useful** if on every channel the network loses at most 0.5 points against the full search *with the new starts* and needs fewer cycles (95% interval).
- **The network earns its place** if its cycles + price x lost blocks is below that of the linear rule with the new starts on every channel (95% interval).
- **Expected** from the exploration: 1.5 points more delivered; about 40% instead of 43% saved, because more searches are now worth making; a smaller lead of the network over the linear rule than before (0.75% of the total). [Note after the test: this expectation compared two different measures; see `README.md`.]
- **RedCap**: no test. The search found no start that delivers more (`SEARCH.md`).
