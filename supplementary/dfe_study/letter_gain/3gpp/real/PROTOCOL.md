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
