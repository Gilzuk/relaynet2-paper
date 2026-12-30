# Imperfect alignment, estimated noise, stronger rivals, perfect decision
Written after exploration on development packets (seeds 1.10e9 to 1.14e9) and before any test packet (seeds 1.20e9 and up) was made.

## Receiver
That of the letter with two changes: (1) the other cell's timing and frequency offset, as the device believes them, enter the joint attempt as one known rotation per element (`recv.py`); (2) NB-IoT: a decoding ends after round one if the best path starts and ends in the same state (wrap-around Viterbi, a known rule), for every receiver compared here.
Selectors: three networks and a linear rule, trained again on packets with offsets (`train.py`, 300,000 NB-IoT, 135,000 RedCap; thresholds on 60,000 and 45,000 others). Prices as before: 60 and 400 million cycles for a lost packet.

## Conditions, all uniform per packet
Other cell -4 to 4 us (3GPP requires cells on one frequency in TDD networks to be aligned within 3 us, TS 38.133 7.4; 1 us for the paths) and -200 to 200 Hz off (0.1 ppm per small base station, TS 38.104 6.5.1, at 1 GHz); the device measures both with errors up to 0.5 us and 50 Hz; own oscillator up to 30 Hz off, not corrected; noise level told with an error up to 3 dB.
SNR and SIR as in the letter. How a device measures the offsets (from synchronisation signals of the other cell) is not simulated; only the size of the errors is assumed.

## Test: 100,000 new NB-IoT blocks (EPA, ETU, EVA, robot1) and 40,000 new RedCap packets (TDL-A30, TDL-B100, TDL-C300, robot1) per channel. EVA, TDL-B100 and robot1 were not used in training.
On every channel, 95% intervals over packets and trainings:
- **H1, useful:** the network saves at least 30% of the cycles of the full receiver (lower end) and loses at most 0.5 points of correct packets (upper end).
- **H2, network:** at the same share of correct packets it needs fewer cycles than the linear rule (interval above zero).
- **H3, known rules:** the same against the decoder rule and against the one-number rule (`decide.py`).
- **H4, correction:** the full receiver with correction delivers at most 1.5 points less than the same receiver on aligned packets with known noise (separate packets); without the correction it loses at least half of its gain over the simple stage.
A failure is reported as such. Descriptive, without predictions: the distance to the perfect decision, results by SIR, sweeps over the size of the offsets and of the measurement errors, cells that are not aligned at all, complete runs on the simulated processor.

# Second part: the device measures the offsets itself
Written after exploration on development packets (seeds 1.40e9 to 1.411e9) and before any test packet (seeds 1.42e9 and up) was made. The first part assumed the errors of the measured offsets; here they come out of a simulated measurement (`sync.py`).

**Measurement.** 16 bursts, one every 20 ms (0.32 s): the SS/PBCH block for RedCap, the NSSS for NB-IoT. Both cells send theirs at the same time. The device searches the identity of the other cell among all others (1007 or 503), then its delay and frequency. The device stands still: every burst sees the channel of the packet, in another part of the band. NB-IoT: the frame number is the same in both cells.
**Packets.** As in the first part, but the other cell is up to 400 Hz off: two base stations at the limit of 0.1 ppm each at 2 GHz. Time offset -4 to 4 us, own oscillator up to 30 Hz, noise level told with an error up to 3 dB.
**Receiver and selectors.** Those of the first part, unchanged; nothing is trained again.
**Main case.** RedCap in TDD: the 3 us rule holds there, and the TDD bands n34, n38, n39 and n41 have SS/PBCH blocks with 15 kHz (TS 38.101-1, Table 5.4.3.3-1). NB-IoT is the second case.
**Exploration.** First version of the measurement: frequency error with a floor of 25 to 85 Hz (median), because symbols on different tones were compared; then only symbols on the same tones, and all strong echoes. Bursts 8, 16, 32: 16 chosen. More than three passes brought nothing.

**Test:** 40,000 new RedCap packets (TDL-A30, TDL-B100, TDL-C300, robot1) and 60,000 new NB-IoT blocks (EPA, ETU, EVA, robot1) per channel. On every channel, 95% intervals as in the first part:
- **S1:** the network saves at least 30% of the cycles of the full receiver (lower end) and loses at most 0.5 points (upper end).
- **S2:** it needs fewer cycles than the linear rule at the same share of correct packets (interval above zero).
- **S3:** the same against the one-number rule and against the decoder rule.
- **S4:** the full receiver delivers at most 1 point less with the measured offsets than with the true ones on the same packets (upper end), and the identity is found in at least 95% of the packets.
Descriptive: errors of the measurement, results by SIR, number of bursts, new fading in every burst.

# Third part: real checksum, places of the decisions, a rule from information theory, faster decoders
Written on 2026-12-28 after a critical review of the letter and after exploration on the test packets of the second part (`te*`, now development packets), and before any new test packet (seeds 1.50e9 and up) was made.

**Why.** (1) The code compared the decoded bits with the sent bits where the letter says "checksum". The packets always carried a real CRC; now the receivers check it (`crc.py`) and never see the sent bits. (2) For NB-IoT the decoder rule never lost as many packets as the network, so it was compared at a better delivery, not at the same one. All rules now get thresholds for a wider range of prices (`points.py`, WIDE), and the table says whether a rule reaches the network's delivery. (3) It was not shown which decisions bring the saving. (4) A rule from information theory was missing.

**Rules.** Networks, linear rule, one-number rule and their training: unchanged, nothing trained again. New: *information* (mutual information at the estimated powers at the decisions outside the decoder, the decoder rule inside), *lazy* (the same, only before and inside a decoding), and the networks in some places only (before a decoding; inside the decoder; before a joint attempt; everywhere except before a joint attempt). No cycles are charged for deciding to any of them except the linear rule. All thresholds come from the threshold packets of the first part.

**Test:** 40,000 new RedCap packets and 60,000 new NB-IoT blocks per channel, made as in the second part. A wrong packet whose checksum passes counts as lost. On every channel, 95% intervals over packets and trainings:
- **T1:** with the real checksum the network saves at least 30% of the cycles of the full receiver (lower end), loses at most 0.5 points (upper end), and needs fewer cycles than the linear, one-number, decoder, information and lazy rules at the same share of correct packets (intervals above zero).
- **T2:** wrong packets that pass the checksum are at most 0.01% of the packets.
- **T3:** the networks everywhere need fewer cycles than the networks in any of the four smaller sets of places (intervals above zero).
- **T4:** with a decoder that needs 10 times fewer cycles, and thresholds chosen again, the network still saves at least 25% (RedCap) and 35% (NB-IoT) of the cycles, mean of the four channels, and loses at most 0.5 points on every channel.
Descriptive: a receiver with the simple stage only that may also stop early (`simple_stop`); decoders 5 and 20 times faster; cycles of the checksum (`crc_cost.py`).
A failure is reported as such.

# Fourth part: other operating points, a third cell, strong interference
Written on 2026-12-28 after a second critical review and after a few hundred trial packets (seeds 1.590e9), before any test packet of this part (seeds 1.60e9 and up). Networks and thresholds are frozen: nothing is trained or tuned again. Real checksum, measured offsets, 5,000 RedCap packets and 10,000 NB-IoT blocks per channel and condition (`gen_more.py`, `outside.py`).
- **Operating points**, aimed at 10, 5 and 1% lost packets with the full receiver (mean of the four channels): RedCap at 11.5 dB, 14 dB, and 22 dB with 8 to 15 dB SIR; NB-IoT at 16 dB, 24 dB, and 30 dB with 8 to 15 dB SIR. Otherwise as in the main test. 22 and 30 dB lie outside the training range. The lost packets are reported as they come out.
- **Third cell:** a second interfering base station, 6 dB weaker than the first, with its own channel, delay, frequency and identity, also in the synchronization signals. No receiver knows of it.
- **Strong interference:** SIR from -10 to -3 dB, outside the training range.
- **U1:** in all five conditions the networks lose at most 0.5 points (mean of the four channels) and need fewer cycles than the full receiver on every channel (intervals above zero).
- Descriptive: the size of the saving in each condition, the linear rule at the same delivery, and the 95th percentile of the cycles per packet.
A failure is reported as such.

**Addition, same day: all sets of decision places, thresholds together or alone (`policy.py`).** The third part compared only four smaller sets of places. Thresholds come from the threshold packets as before; the comparison was tried on four channels of the old `te*` packets and is now computed on the test packets of the third part, which were seen before, but not by these rules. Written before that computation, for all eight channels:
- **V1:** the best union of two families of places needs at most 8% more-than-necessary cycles, that is, deciding everywhere needs fewer cycles by 0 to 8% (mean per receiver). It contains the decision before the joint attempts in both receivers: with "before decoding" in RedCap, with "inside the decoder" in NB-IoT.
- **V2:** any single family needs at least 10% more cycles than deciding everywhere, on every channel.
- **V3:** choosing the thresholds of the networks alone, at the same price, costs at most 3% more cycles than choosing them together (mean per receiver).
- **V4:** networks trained on the value of going on need 0 to 4% fewer cycles than ours in RedCap and make no difference in NB-IoT (within 2%), mean per receiver.

# Fifth part: try again on the same samples, or wait for the resend?
Written on 2026-12-30 after exploration on the threshold packets of this part (seeds 1.71e9, 1.73e9) and on trial packets (1.690e9 to 1.6916e9), and before any test packet (seeds 1.75e9 and up) was made.

**Why.** In both standards a packet that fails is sent again. Then a second, stronger attempt on the samples at hand competes with a resend. The older tests (`../redcap/harq.py`, `../chip/harq.py`) had aligned cells and compared with the sent bits, and their waiting receiver skipped nothing, which made it look expensive.

**Packets (`resend.py`).** First copy: as in the third part. One resend, combined with the first copy: RedCap redundancy version 2, NB-IoT the same coded bits. Same SNR, SIR and offsets, new noise and new data of the other cell; the channels stay (*static*) or are drawn again (*new*). A wrong packet that passes the checksum is lost and not sent again. If the receiver made no joint attempt on the first copy and makes one on the second, it first makes up for the one on the stored samples and pays for it.
**One change of the older code.** Without a limit of the common scale, a much stronger second copy rounded the RedCap first copy to zero; on a clean link up to 1% of such packets failed. Limit 32, chosen on trial packets.
**Receivers.** *simple* (never detects jointly), *wait* (simple stage on the first copy, everything on the second, nothing skipped), *wait_network* (the same with networks: decisions before and inside the decoder on the first copy, thresholds tuned for this receiver; all decisions on the second), *full* (joint detection on both copies, nothing skipped), *linear* and *network* (the selectors of the letter, unchanged, on the first copy). Selectors for the second copy were trained on 120,000 RedCap packets and 240,000 NB-IoT blocks, on those that the first copy did not deliver, with assumed errors of the offsets as in the first part. Same prices as in the letter; the price of a resend is not in them.

**Test:** 20,000 RedCap packets and 30,000 NB-IoT blocks per channel in the setting of the main test; 10,000 and 15,000 on a better link (SNR 11.5 and 16 dB). Every channel, static and new, 95% intervals over packets and trainings, unless a mean is named:
- **W1:** the network asks for at least 10 (RedCap) and 15 (NB-IoT) fewer resends per 100 packets than wait_network (lower end).
- **W2:** after both copies the network delivers at most 0.5 points less than wait_network and than the full receiver (upper ends).
- **W3:** against the full receiver, both copies counted, the network saves at least 40% (RedCap) and 30% (NB-IoT) of the cycles (lower end) and asks for at most 0.5 more resends per 100 packets (upper end).
- **W4, against us:** the network does not save computing compared with wait_network. Mean of the four channels: within 10% in RedCap, 10 to 60% more cycles in NB-IoT.
- **W5:** on the better link W1 and W2 hold for the mean of the four channels.
Descriptive: the linear rule; energy per packet, estimated with the figures of `energy.py`, where every copy costs one reception.
A failure is reported as such.
