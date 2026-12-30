# A gain over classical receivers: short frames with co-channel interference

Search log: `SEARCH.md` (six attempts, development data). Confirmation: `PROTOCOL.md`, committed in 7b870cf before the only
run on fresh seeds. Tables: `gain_confirm.csv`, `gain_confirm_differences.csv`.

**Primary test passed.** SNR 20 dB, one co-channel interferer at SIR 8 dB, 13 known symbols, 64 payload symbols. A frozen
32-unit network (800 multiplications per symbol, lag 5, no training at the receiver) has BER 0.0084:

| Receiver | BER | Network relative to it, 95% interval |
|---|---|---|
| Joint trellis from the pilots, refined over the frame | 0.0136 | -38% [-46, -30] |
| Widely linear DFE, re-estimated on its decisions | 0.0185 | -55% [-58, -51] |
| Joint trellis on the whole frame, 9 passes (1,152 mult.) | 0.0204 | -59% [-63, -54] |
| Trellis with I/Q cancellation, re-estimated | 0.0213 | -61% [-64, -58] |
| Joint trellis on the whole frame, 5 passes (640 mult.) | 0.0484 | -83% [-84, -81] |
| *Reference:* joint trellis, 65 passes (8,320 mult.), whole frame stored | 0.0018 | network has 4.8 times its BER |

All ten conditions, against the best classical receiver other than the reference:

| SNR / SIR | 64 payload symbols | 256 payload symbols |
|---|---|---|
| 20 / 6 | not resolved, +4% [-6, +16] | loses, +39% [24, 55] |
| 20 / 8 | wins, -38% [-46, -30] | wins, -22% [-31, -10] |
| 20 / 10 | wins, -45% [-54, -32] | loses, +25% [9, 46] |
| 15 / 8 | not resolved, -6% [-12, +0.4] | loses, +31% [22, 40] |
| 25 / 8 | wins, -68% [-73, -62] | wins, -59% [-66, -50] |

## What may be claimed
A compact network trained offline beats the classical receivers tested *at similar arithmetic* on short frames
with one interferer, for SIR 8 to 10 dB and SNR 20 to 25 dB. It is not the best receiver without a limit on arithmetic and memory: the joint
trellis with many starts wins everywhere, and on development data 25 passes (3,200 multiplications, 4 times the network) already
gave 0.0057. Without an interferer the trellis wins (attempt 1), as the article reports.

Limits: simulation; one static channel family; the network and the classical priors were trained on the family they are tested on;
the network's range of SIR and SNR covers the test points; relay BER, not destination; no channel code; arithmetic counts
multiplications of the detectors and leaves out the least-squares steps of the classical receivers and the network's tanh.
Shorter frames favor the network because classical receivers have little to estimate from.

## SNR sweep, 0 to 20 dB (`sweep.py`, `sweep.csv`, `sweep.png`)
SIR 8 dB, 13 known and 64 payload symbols. Network and priors trained on SNR -2 to 24 dB, classical settings tuned per SNR on separate
frames, 3000 fresh frames, five networks. Best classical receiver other than the 65-pass joint trellis:
- 0 to 8 dB: the trellis with I/Q cancellation has 2 to 5% fewer errors than the network, a small but resolved loss;
- 10 and 12 dB: the network leads by 4% [2, 5] and 4% [0.3, 8]; 14 dB: 5% [-0.2, 11], not resolved;
- 16, 18, 20 dB: it leads by 15% [8, 21], 20% [11, 27] and 29% [20, 37].
- The 65-pass joint trellis wins from 8 dB up. At 6 dB and below it loses to the network.
At 20 dB the lead is smaller than in the confirmation (38%), where the network was trained for 14 to 26 dB only.

## Two short-packet links sharing a channel (`share.py`, `share.csv`)
Protocol in `PROTOCOL.md`, committed before the run. Correct packets per slot; taking turns gives 1.00 (interval on the difference below).

| SIR (dB) | 4 | 6 | 8 | 10 | 12 | 16 |
|---|---|---|---|---|---|---|
| Uncoded: network | 0.37 | 1.18 | 1.60 | 1.84 | 1.94 | 1.99 |
| Uncoded: best classical except the 65-pass trellis | 1.46 | 1.66 | 1.77 | 1.85 | 1.95 | 2.00 |
| Three errors corrected: network | 0.62 | 1.45 | 1.83 | 1.97 | 1.99 | 2.00 |
| Three errors corrected: best classical except the 65-pass trellis | 1.56 | 1.74 | 1.82 | 1.93 | 1.99 | 2.00 |

- Question 1: sharing with the network beats taking turns from SIR 6 dB up (+18% [12, 24] uncoded, +45% [42, 49] with the code).
- Question 2: the network is ahead of every classical receiver except the 65-pass trellis only with the code at 10 dB (+0.039
  [0.025, 0.052]) and 12 dB (+0.006 [0.001, 0.013]). Uncoded it never is; at 8 dB with the code it ties; at 4 and 6 dB the joint
  trellis started from the pilots is clearly better.
- So sharing raises capacity, but mostly not because of the network. A lower mean BER does not mean more correct packets: the
  joint trellis fails completely on some frames and is nearly perfect on the rest, while the network spreads its errors.
- Limits: symbol-synchronous links, equal SIR at both receivers, idealized code.

## Larger Monte Carlo run (`mc.py`)
20,000 frames per SNR, fixed before the run, on new seeds and with ten new networks. Classical settings are those of `sweep_tuning.csv`.
More parts, for example from another machine, use other part numbers and are pooled by `python mc.py merge`.

Result (part 0, `mc.csv`, `mc.png`): the run replaces the 3000-frame sweep and agrees with it. Against the best classical receiver other than
the 65-pass joint trellis the network has 4% fewer errors at 10 and 12 dB, 6% [4, 8] at 14 dB, 10% [7, 12] at 16 dB, 19% [15, 22] at
18 dB and 29% [25, 32] at 20 dB. All are resolved, 14 dB included. From 0 to 8 dB the trellis with I/Q cancellation has 2 to 4%
fewer errors. The 65-pass trellis wins from 8 dB up; at 20 dB the network has 5.1 times its BER.

## Improved network, CPU set (`gru.py`, `gru_eval.py`)
Protocol in `PROTOCOL.md`; three whole-frame recurrent networks of 32 units, 6,976 multiplications per symbol.
- **Test 1 (sharing) not passed**: 7 of 8 comparisons are won, but at SIR 6 dB uncoded the network ties with the joint trellis started from
  the pilots (-0.004 [-0.034, +0.025]). Elsewhere from SIR 4 to 10 dB it delivers 0.03 to 0.13 more packets per slot than the best classical receiver
  other than the 65-pass trellis. Against that one it delivers fewer packets from 4 to 10 dB (-0.10 to -0.18 at 4 and 6 dB).
- Test 2 (BER, SIR 8 dB): 52% fewer errors than the old network at 20 dB and 66% fewer than the best classical receiver other than the
  65-pass trellis, which has 2.4 times fewer errors than the network. Below 8 dB the network is worse than the simple receivers.
- These receivers do not have the same cost: the classical ones other than the 65-pass trellis are cheaper than the network. The comparison
  that counts is the one at equal arithmetic (`fair.py`).

## Equal arithmetic, T4 set (`fair.py`, `fair_t4.csv`)
Protocol in `PROTOCOL.md`. Networks trained in Colab on a T4, three per width; 5000 new frames per SIR, SNR 20 dB, the same frames for both sides.

| Multiplications per symbol | Network better | Trellis better | Not resolved |
|---|---|---|---|
| 860 | 14 of 15 | 0 | 1 |
| 4,080 | 1 | 11 | 3 |
| 6,976 | 1 | 11 | 3 |

- **860**: the network makes 37%, 33%, 48%, 67% and 73% fewer bit errors at SIR 4, 6, 8, 10 and 12 dB. Packets without error: 0.793 against 0.694 at 4 dB,
  0.890 against 0.878 at 8 dB; not resolved at 6 dB (+0.007 [-0.005, +0.019]).
- **4,080 and 6,976**: the trellis makes fewer bit errors from 4 to 10 dB (the network makes 1.6 to 2.0 times as many) and delivers more packets without error there.
  The network's two wins are packets with at most three errors at 12 dB (4,080) and 10 dB (6,976), by 0.001 and 0.002.
- Under the protocol, an advantage at equal arithmetic may be claimed for the smallest budget only.
- Limits: multiplications only (60 tanh or sigmoid values per symbol for the 10-unit network, and the trellis's additions and comparisons, are not counted);
  one SNR; one channel family, the one used for training; the classical side is one family of receivers, tuned over 9 searches at this budget; both need the whole frame.

## Improved network, T4 set (`gru_eval.py`, `gru_t4_share.csv`, `gru_t4_sweep.csv`)
Three networks of 32 units, the two tests of the CPU set.
- Test 1 (sharing) **passed**, 8 of 8. The classical receivers in this test are the earlier ones; the trellis search of `fair.py` at the same
  arithmetic is better than these networks, so this is not evidence of an advantage at equal cost.
- Test 2 (BER, SIR 8 dB): at 20 dB 76% fewer errors than the old network and 83% fewer than the best earlier classical receiver other than the 65-pass
  trellis, which still has fewer errors from 14 dB up.

## Smallest budget at other SNRs (`fair_snr.py`, `fair_snr.csv`)
Protocol in `PROTOCOL.md`: the three 10-unit T4 networks against the classical receiver that tunes best at each point; 5000 new frames per point; SIR 4, 8, 12 dB.

| SNR (dB) | Network better | Classical better | Not resolved | BER, network against classical, SIR 4 / 8 / 12 dB |
|---|---|---|---|---|
| 8 | 1 | 6 | 2 | -18% / not resolved / +25% |
| 12 | 4 | 4 | 1 | -25% / -14% / +5% |
| 16 | 8 | 1 | 0 | -29% / -24% / -32% |
| 24 | 8 | 0 | 1 | -46% / -66% / -91% |

- By the rule fixed before the run (most cells won, none lost) an advantage may be claimed at 24 dB, and at 20 dB from the earlier test, but **not at 16 dB**:
  there the network has fewer bit errors at all three SIRs but delivers fewer error-free packets at SIR 8 dB (0.747 against 0.767).
- At 8 dB the classical receivers are better; at 12 dB the result is mixed, with the network ahead at SIR 4 dB only on all three measures.
- At SNR 24 dB, SIR 12 dB, both error rates are very small (below 0.03%), so the relative figure is of little practical weight.

## Saturation, capacity and other channels (`fair_more.py`, `fair_more.csv`, `fair_more_capacity.csv`, `fair_more.png`)
**The saturation and other-channel results of this section are replaced by "Saturation again, classical receiver fitted" below**: the classical receiver kept the cell values of the original channel here. The interference and sharing results stand.

Protocol in `PROTOCOL.md`: the three 10-unit T4 networks, trained at saturation level A = 1.2, against the classical receiver tuned at each point; budget 860, SNR 20 dB, 5000 new frames per point.
- **Saturation**: the network is robust by the rule fixed before the run at every level (A = 0.6, 0.8, 1.0, 1.6 and none): 28 of 30 cells won, none lost. Fewer bit errors:
  29 to 36% at A = 0.6, 38 to 46% at A = 1.0, 51 to 62% without saturation. The expectation written in the protocol, a loss of the advantage at the ends of the range, was wrong.
  The advantage is largest without saturation, so it does not come from the saturation.
- **Interference**: 22 of 30 cells won, none lost, from SIR 0 dB to no interferer; the largest gain in packets is at SIR 2 dB (0.712 against 0.498 without error).
- **Sharing**, packets without error per slot, taking turns = 1: at SIR 0, 2, 4, 6, 8, 10, 12 dB the network gives 0.88, 1.42, 1.60, 1.66, 1.79, 1.93, 1.99 and the classical
  receiver 0.94, 1.00, 1.44, 1.64, 1.78, 1.87, 1.94. Sharing pays from 2 dB for the network and from 4 dB for the classical receiver; at 0 dB for neither. Most of the gain from 4 dB up
  comes from sharing itself. The count assumes both receivers see the same SIR; it is a packet count, not a channel capacity.
- **Other channels**, SIR 8 dB: the network wins all three cells with weak echoes and with two interferers, and **fails with strong echoes** (0.081 of the packets against 0.434), which lie outside its training range.
- `fair_more.npz` (frames, 72 MB) is not in the repository; `python fair_more.py run` makes it again from its seeds.

## Wide training (`gru_wide.py`, `fair_more_wide.csv`, `fair_more_wide_capacity.csv`)
Three 10-unit networks trained over saturation levels, echo strengths and one or two interferers, on the frames of the previous section. Of 69 cells they win 15, lose 29 and tie 25; the networks trained on one channel win 56, lose 3 and tie 10.
- **Strong echoes**: 0.414 of the packets without error against 0.081 for the first networks and 0.434 for the classical receiver (still behind it); 29% fewer bit errors than the classical receiver.
  With weak echoes they are the best of the three (0.903).
- **Cost**: on the original channel at SIR 8 dB 0.800 against 0.896 for the first networks and 0.889 for the classical receiver, which is better there.
- Saturation needs no wide training: the first networks are better than the wide ones at every level.
- So at this budget one network does not cover all channels: the advantage holds for networks trained for the range of channels in which they are used.

## Equal arithmetic, CPU set (`fair_cpu.csv`)
Same test, frames and trellis results as for the T4 set; networks trained on 2 million frames instead of 61 million (8000 steps of 256 instead of 60,000 of 1024).

| Multiplications per symbol | Network better | Trellis better | Not resolved |
|---|---|---|---|
| 860 | 7 of 15 | 6 | 2 |
| 4,080 | 0 | 14 | 1 |
| 6,976 | 0 | 14 | 1 |

With short training the 10-unit network is ahead only at weaker interference (SIR 10 and 12 dB, and in BER at 8 dB) and clearly behind at SIR 4 dB
(0.547 of the packets without error against 0.694; the T4 set reaches 0.793). The advantage depends on long offline training. Number of steps and batch size changed together.

## Ten trainings at the smallest budget (`fair_seeds.py`, `fair_seeds.csv`)
Protocol in `PROTOCOL.md`. **Confirmed**: seven further networks alone win 14 of 15 cells and lose none, on the frames and trellis results of `fair.py`. With all ten:

| SIR (dB) | BER, network | BER, trellis | Fewer errors [95%] | Packets without error, network (worst to best training) | trellis |
|---|---|---|---|---|---|
| 4 | 0.0316 | 0.0501 | 37% [32, 41] | 0.792 (0.781 to 0.801) | 0.694 |
| 6 | 0.0169 | 0.0257 | 34% [29, 39] | 0.823 (0.817 to 0.832) | 0.815 (not resolved) |
| 8 | 0.0058 | 0.0116 | 50% [44, 55] | 0.893 (0.883 to 0.900) | 0.878 |
| 10 | 0.0015 | 0.0046 | 68% [63, 73] | 0.962 (0.958 to 0.965) | 0.929 |
| 12 | 0.0003 | 0.0012 | 72% [64, 79] | 0.990 (0.989 to 0.992) | 0.974 |

In every one of the ten trainings the network has fewer bit errors and more error-free packets than the trellis at each of these SIRs (at 6 dB the difference in packets is small). These are the figures to quote.

## Online training on known packets (`online.py`, `online_test.py`, `online_report.py`, `online.csv`, `online_network.csv`, `online_classical.csv`)
Protocol in `PROTOCOL.md`. Site with strong echoes, SNR 20 dB, 10-unit T4 networks (3 trainings x 3 sets of known packets), 5000 new frames. Packets without error:

| Known packets | SIR 8 dB: network | from random weights | classical | SIR 12 dB: network | from random weights | classical |
|---|---|---|---|---|---|---|
| 0 | 0.083 | 0 | 0.431 | 0.145 | 0 | 0.469 |
| 64 | 0.426 | 0.182 | 0.693 | 0.560 | 0.482 | 0.847 |
| 256 | 0.505 | 0.220 | 0.691 | 0.657 | 0.577 | 0.850 |
| 1024 | 0.568 | 0.254 | 0.691 | 0.735 | 0.652 | 0.850 |

- **Repaired: yes**, at every number of packets (5 to 7 times as many error-free packets at SIR 8 dB, 4 to 5 times at 12 dB). **Better than the classical receiver with the same packets: no**; it wins 17 of 18 cells,
  the other (BER, SIR 8 dB, 1024 packets) is not resolved. The classical receiver has 8 cell values of two numbers each to fit and needs only 64 packets. Both as expected.
- The number of training steps grows with the number of packets (600, 1000, 2000), so the two effects are not separated.
- **Cost**: 1000 steps of 64 packets are about 1.4e10 multiplications (three times the 860 per symbol for forward and backward pass), as many as receiving 190,000 packets. This suits a gateway better than the device.
- **Trigger and switching, version 1** (`online_loop.csv`): fixed threshold of 70%. The scheme switches to the new coefficients about 1500 packets after the change, then asks for pilots again without need, because 50% is all the
  new coefficients reach there, and takes about 1300 packets to return to the old channel.
- **Version 2** (`online_loop2.py`, 90 runs): each set is compared with its own level. No false alarm in 1000 packets on the original channel; trigger 31 packets after the change (median), switch after 1551
  (1024 to collect the pilots, 500 assumed for training); on the way back the stored set is in use after 411 packets (median), at the second visit after 283, without training. 12 false alarms in 90 runs of 6500 packets,
  each costing 64 pilots; in 3 of 90 runs the return was not made within 1500 packets, and likewise at the second visit in 3 of 90.

## Trained for the site (`gru_site.py`, `site_test.py`, `site.csv`)
Protocol in `PROTOCOL.md`. Three 10-unit networks trained offline for strong echoes only, against the classical receiver fitted to that channel: **not supported**. The classical receiver wins 5 of 6 cells,
one is not resolved (packets without error 0.628 against 0.691 at SIR 8 dB, 0.772 against 0.850 at 12 dB). The advantage at the smallest budget is therefore limited to the first type of channel (moderate echoes)
and cannot be claimed for any channel a network is trained for.

## Saturation again, classical receiver fitted (`fair_fit.py`, `fair_fit.csv`)
Protocol in `PROTOCOL.md`: same frames as `fair_more.py`; cell values of the classical receiver fitted to 256 known packets of each point; networks trained at A = 1.2, without known packets. Verdict for the three T4 networks
of the protocol; the ten networks give the same counts.
- **Saturation**: 23 of 30 cells won, 3 lost, 4 not resolved. *Robust* by the rule at A = 1.0 and 1.6; **not** at A = 0.6, 0.8 and without saturation, where the classical receiver delivers more error-free packets at SIR 8 dB
  (0.872 against 0.832, 0.880 against 0.865, 0.901 against 0.883). The network has fewer bit errors at all ten points (14 to 51%) and more error-free packets at SIR 4 dB at every level.
- **Weak echoes: the earlier win was wrong.** The fitted classical receiver delivers 0.997 of the packets without error, the network 0.857.
- **Two interferers**: the network wins (0.736); the fitted trellis reaches 0.468, the linear DFE of the earlier test, 0.623, remains the best classical receiver there.
- With the strong-echo results: the advantage is limited to moderate echoes, the channel type of the training.

## Two receivers in one device (`pair.py`, `pair.csv`)
Protocol in `PROTOCOL.md`; 5000 new frames per SIR, SNR 20 dB, ten networks. The network decodes every packet, the 6,976 trellis search repeats those that fail an ideal packet check.
Error-free packets, and mean multiplications per symbol (6,976 for the search alone):

| SIR (dB) | Pair | Search alone | Classical pair | Pair without a check | Mult., pair | Mult., classical pair | Mult., pair without a check |
|---|---|---|---|---|---|---|---|
| 4 | 0.9117 | 0.8980 | 0.9024 | 0.9016 | 2237 (32%) | 2988 | 2552 |
| 6 | 0.9537 | 0.9474 | 0.9516 | 0.9429 | 2019 (29%) | 2137 | 2319 |
| 8 | 0.9855 | 0.9800 | 0.9828 | 0.9752 | 1585 (23%) | 1643 | 1961 |
| 10 | 0.9958 | 0.9940 | 0.9954 | 0.9892 | 1114 (16%) | 1319 | 1341 |
| 12 | 0.9989 | 0.9980 | 0.9984 | 0.9963 | 935 (13%) | 1030 | 1005 |

- **Confirmed**: more error-free packets than the search alone at all five SIRs, with 13 to 32% of its multiplications.
- **Against the classical pair**: 3 of 5 SIRs won in error-free packets, none lost, with 4 to 25% fewer multiplications. By the rule the network earns its place in the pair.
- **Without a packet check** the pair still needs only 14 to 37% of the multiplications, but delivers fewer error-free packets than the search alone at 6 to 12 dB (by up to 0.005).
- Limits: mean over packets; a packet that fails costs 7,836, 12% more than the search alone, and takes longer. Multiplications, not measured energy. The search is tuned for each SIR. One SNR and one type of channel.

### Energy estimate (`pair_energy.py`, `pair_energy.csv`)
Estimated, not measured: multiplications, additions and activations at 45 nm energies per 16-bit operation (values quoted from memory of Horowitz, ISSCC 2014; **to be checked against the paper before publication**).
Arithmetic per packet at SIR 4/6/8/10/12 dB: pair 0.38/0.35/0.28/0.20/0.17 uJ, search alone 1.16 uJ: 67 to 86% less, 3.1 to 6.9 times as many error-free packets per joule. Classical pair 0.50/0.36/0.27/0.22/0.17 uJ:
the network's saving over it is 23% at 4 dB and 10% at 10 dB, but only 2% at 6 and 12 dB and none at 8 dB. The saving over the search alone is not sensitive to the energy values: 60 to 79% without counting
additions, 73 to 91% if every operation costs the same. Radio, memory traffic of the search, control and leakage are not included.

### Instructions on a Cortex-M4F (`cortex_m4/`: `rx.c`, `main.c`, `run.py`, `cortex.csv`)
Both receivers in single-precision C, compiled with `gcc -O3 -ffast-math` for a Cortex-M4 with floating-point unit and run in the QEMU emulator (mps2-an386, one instruction per time step); 40 packets per SIR, first network.
The search is helped where possible: branch values computed once per pass, the eight cell values eliminated from the least-squares system, random starts taken from memory for free; states excluded by the known symbols are skipped.
Per packet: network 0.337 million instructions, 6,976 search 3.90 to 4.77 million, 860 search 0.449 to 0.579 million. The network and the large search make the same number of bit errors as the original code on all 200 packets;
the small search on 195 of 200 (single precision). With the shares of repeated packets of `pair.csv`, SIR 4/6/8/10/12 dB: pair 1.28/1.11/0.74/0.48/0.38 million, 73 to 91% fewer than the search alone and 15 to 44% fewer than the classical pair.
The network gains more here than in multiplications, because its work is mostly multiply-accumulate and the trellis also adds, compares and stores. Instructions are not clock cycles; not measured on a board; no fixed-point version.

### The same on RISC-V (`cortex_m4/riscv.csv`, `riscvsoft.csv`; `python run.py SIR riscv`)
Same C code, 40 packets per SIR, QEMU `virt`, instructions from the instruction counter (`instret`). Same agreement with the original as on the Cortex-M4 (small search 195 of 200 packets, others all). Millions of instructions per packet, SIR 4/6/8/10/12 dB:
- **RV32IMAFC, with floating-point unit**: network 0.34; 6,976 search 4.42/4.27/3.65/3.65/4.11; pair 1.21/1.05/0.72/0.48/0.39, 73 to 91% fewer than the search alone and 13 to 39% fewer than the classical pair.
- **RV32IMAC, floating point in software**: everything needs 25 to 50 times as many instructions (network 16.6, search 107 to 131, pair 18.0 to 42.5). The pair still saves 68 to 86% against the search, but the classical pair needs fewer
  instructions at SIR 6 and 8 dB (35.5 against 37.9, 24.1 against 27.7), so there the network does not pay everywhere. Such chips would use a fixed-point version, which was not written or tested.

### Fixed point, no floating-point unit; clock cycles (`cortex_m4/rx_q.c`, `fixed.py`, `run.py`, `rtl/`, `all.sh`)
**These figures replace the floating-point ones in the letter.** 16-bit samples and weights, 32-bit sums, 64-bit products in the least-squares step only.
- **Decisions** (`fixed.csv`, all 25,000 packets of `pair.py`, ten networks): error-free packets within 0.3 points of floating point for the network, the large search and the pair; same verdicts (pair above the search alone at 5 of 5 SIRs,
  above the classical pair at 3 of 5, none lost).
- **Clock cycles**: the hardware description of the CV32E40P (RV32IMC, commit in `rtl/build.sh`), simulated with Verilator; memory without wait states, or one wait state per instruction fetch (`cv32wait`). Two packets per SIR, because
  the count varies by less than 1% between packets. Checks: same decisions as on the host; same instruction counts as QEMU, packet by packet; CoreMark 2.80 per MHz (GCC 13.2, `-O3 -funroll-loops`, 5 iterations, check values correct,
  run shorter than the official 10 s), against about 2.9 quoted for this core on the OpenHW mailing list.
- **Pair against search alone / classical pair**, percent saved, SIR 4 to 12 dB:

| Target | `-Os` (size) | `-O3` (speed) |
|---|---|---|
| CV32E40P, cycles | 71 to 88 / 6 to 28 | 72 to 90 / 12 to 36 |
| CV32E40P, one wait state, cycles | 72 to 90 / 11 to 35 | 72 to 90 / 14 to 39 |
| Cortex-M4 without FPU, instructions | 73 to 91 / 15 to 41 | 73 to 91 / 16 to 44 |

- **Memory** (`sizes.csv`), flash of network + search: Cortex-M4 6.3 kB with `-Os`, 17.4 kB with `-O3`; RV32IMC 7.1 and 20.8 kB, plus the library's 64-bit division. RAM 3.6 kB and at most 1.1 kB of stack. The size build needs 15% (search) to 33% (network) more cycles.
- **Cortex-M4 cycles are an estimate**: published Embench-IoT times of an STM32F4 (16 MHz, FPU off) divided by instructions counted in QEMU give 1.1 to 1.7 cycles per instruction for 16 of 19 programs, 1.67 for the two multiply-heavy ones
  (`edn`, `matmult-int`) (`embench_m4.csv`; compiler versions differ). No cycle-accurate model of that core was available.
- Not covered: power, flash waits other than the one tested, a DSP version (dual 16-bit multiply-accumulate, `smlad`), the removal of the common phase, which all receivers share.

### Bandwidth of IoT standards (`bandwidth.py`)
Strongest minus weakest tone of the measured robot channels, median: 0.4 dB in 180 kHz (NB-IoT), 1.8 in 1.08 MHz (LTE-M), 6.0 in 5 MHz (eRedCap), 10.2 in 10 MHz, 16.9 in 20 MHz (RedCap). In NB-IoT there is practically no echo, so the letter claims nothing for it.

### Robot route (`robot.py`, `robot_test.py`, `robot.csv`, `logs/robot_test.txt`)
200 measured points of CA02; fitted on points 0 to 99, tested on 100 to 199 (5,000 packets per SIR). Error-free packets at SIR 4/8/12 dB: networks as published 0.183/0.433/0.657, after short training 0.557/0.827/0.918; 860 search 0.704/0.910/0.965; 6,976 search 0.811/0.955/0.972;
pair with short training 0.824/0.958/0.975; **classical pair 0.825/0.962/0.980 with fewer multiplications**. By the rules of `PROTOCOL.md` the pair is useful against the search alone, but the network does not earn its place: the classical pair is better at 8 and 12 dB and not resolved at 4 dB.
The long training (Colab task 040), which decides by the rules, is still missing.

### NB-IoT downlink, simple receiver first, joint receiver until the CRC passes (`3gpp/nb_test.py`, `nb_10.csv`, `nb_20.csv`)
No network. 10,000 new blocks per point, one unknown interfering cell, Rayleigh fading, one antenna. Correct blocks in %, SIR 0/5/10 dB:

| | SNR 20 dB | SNR 10 dB |
|---|---|---|
| simple receiver | 46.8 / 72.8 / 88.5 | 41.0 / 65.0 / 79.4 |
| joint receiver on every block (491 multiplications per element) | 95.9 / 96.7 / 96.7 | 73.8 / 73.0 / 79.7 |
| **simple first, joint until the CRC passes** | **96.3 / 96.9 / 96.9** | **75.1 / 74.3 / 81.0** |
| its mean multiplications per element | 190 / 109 / 64 | 384 / 319 / 220 |
| its mean number of channel decodings | 1.7 / 1.4 / 1.2 | 2.4 / 2.1 / 1.8 |
| told both channels | 98.6 / 98.2 / 97.7 | 80.0 / 77.4 / 82.2 |

By the rules of `PROTOCOL.md` it is useful: better than the joint receiver at all six points (0.2 to 1.4 points, every 95% interval above zero) with 22 to 87% fewer multiplications. No wrong block passed the CRC. The price is more channel decodings, whose cost is not in the multiplications.
RedCap was only tested as one uncoded resource block (`ofdm.csv`).

### Neural selector on NB-IoT (`3gpp/selector.py`, `selector_test.py`, `selector.csv`)
Four networks of 16 hidden units (708 parameters together) decide whether to decode the simple receiver, go straight to the joint receiver, drop an attempt unread, or give up. Channels: EPA, ETU, and the second half of the robot route, unseen before; 16,000 new blocks each, five trainings.

| Work, decoding as expensive as 0.3 / 1 / 3 joint attempts | EPA | ETU | robot |
|---|---|---|---|
| network against no selector | -37 / -35 / -34% | -31 / -31 / -32% | -38 / -36 / -35% |
| network against linear rule | -20 / -17 / -14% | -15 / -12 / -11% | -20 / -17 / -15% |
| correct blocks, network (no selector) | 83.0 (83.2)% | 78.7 (79.0)% | 82.4 (82.6)% |

By the rules of `PROTOCOL.md` the network earns its place at all nine points (every 95% interval of the work below the linear rule; correct blocks within 0.1 points of it and 0.16 to 0.27 points below no selector).
Not included yet: the work of the features and of the networks, real cycle counts of a joint attempt and a decoding, RedCap with its own code. Work saved on blocks that are given up assumes that the network repeats them, as it also does after a failed CRC.

### Clock cycles of the selector and the channel decoder (`3gpp/chip/`)
CV32E40P (RV32IMC, no floating-point unit, memory without wait states), thousand cycles per block, `-O3` / `-Os`: simple receiver 11.6 / 12.6; features before decoding 9.4 / 9.7; one network of 16 units 0.92 / 1.65; first decoder round 132 / 157; peek features 8.4 / 10.7; rounds two and three 264 / 314; traceback 6.3 / 7.7.
A complete decoding is 402 / 478. The integer receiver decoded the three test blocks without error. The networks have random weights here: their cost is measured, not their decisions.

### Selector with a peek into the decoder (`3gpp/peek_test.py`, `peek.csv`, `logs/peek_test.txt`)
12,000 new blocks per channel, three trainings; a decoding can be stopped after its first of three rounds. Work left, no selector = 100%, decoding as expensive as one joint attempt (range for 0.3 to 3): EPA 59% (58 to 60), ETU 60% (59 to 62), robot route, second half, 58% (57 to 58).
Without the peek 63/65/61%; linear rule with the peek 68/68/67%. By the rules of `PROTOCOL.md` the peek helps and the network earns its place at all nine points (every 95% interval). Correct blocks 0.21 to 0.30 points below no selector;
on EPA and the robot route 0.13 to 0.16 points below the linear rule, on ETU 0.08 above, so a small part of the advantage there is bought with blocks.

### Whole NB-IoT receiver in clock cycles (`3gpp/chip/joint_cost.py`, `joint_check.py`, `3gpp/cycles.py`)
One joint attempt in integers: 1.01 million cycles with `-O3`, 1.35 with `-Os` (mean of six blocks, 0.95 to 1.10 and 1.28 to 1.45); a decoding 0.40 and 0.48, so D = 0.40 and 0.36. No integer overflow on 9,000 blocks; chip and computer give identical reliabilities.
Correct blocks, floating-point search / integers, 1,000 blocks each, EPA, ETU, robot: 0.867/0.894, 0.720/0.729, 0.876/0.902 (SNR 20, SIR 0); 0.934/0.953, 0.857/0.829, 0.931/0.948 (20, 8); 0.697/0.728, 0.646/0.617, 0.681/0.705 (10, 5). On ETU the integers lose up to 3 points.
Million cycles per block with `-O3`, selector's own cost included (blocks and classifiers of `peek_test.py`, thresholds chosen again on the training blocks for the measured D; so this is a conversion of the confirmed test, not a new one, and its block decisions come from the floating-point receiver):

| channel | no selector | linear + peek | network + peek | simple receiver alone |
|---|---|---|---|---|
| EPA | 1.66 (83.9% correct) | 1.15 (83.8) | 1.00 (83.7) | 0.41 (64.6) |
| ETU | 1.94 (78.4) | 1.37 (78.1) | 1.23 (78.2) | 0.41 (62.1) |
| robot, second half | 1.70 (83.1) | 1.15 (83.1) | 1.00 (82.9) | 0.41 (64.0) |

The network saves 37 to 41% against no selector and 10 to 13% against the linear rule; with `-Os` 37 to 41% and 10 to 14%. Per correct block the simple receiver alone stays the cheapest; the joint search buys 16 to 19 more points. Not counted: CRC, random numbers.

### Everything on one scale (`3gpp/normalized.py`, `normalized_O3.csv`, `normalized_Os.csv`; supersedes the network-against-linear comparison of the table above)
Each decider now pays its own measured cost, both with 13 inputs (the largest used): network 1.27 / 2.46 thousand cycles per decision (`-O3` / `-Os`), linear rule 0.07 / 0.14. The linear rule is read at the same share of correct blocks as the network, its work interpolated between eight allowed losses. Cycles per block, no selector = 100, `-O3` (`-Os` within 0.9 points):

| channel | correct blocks, network and linear | simple receiver alone | linear | network | network against linear |
|---|---|---|---|---|---|
| EPA | 83.7% (no selector 83.9) | 25 (64.6% correct) | 65.8 | 60.3 | -8% |
| ETU | 78.2% (78.4) | 21 (62.1%) | 77.3 | 63.5 | -18% |
| robot, second half | 82.9% (83.1) | 24 (64.0%) | 63.5 | 59.0 | -7% |

At equal reliability the advantage over the linear rule is smaller than the 10 to 13% above on EPA and the robot route. On ETU the linear curve is steep at that point: its neighbour with 0.08 points fewer correct blocks needs 70.1, which would make the advantage 10%. Descriptive, on the blocks of `peek_test.py`; no intervals computed.
The rerun of `cost.py` with the linear rule and 13 inputs changed the `-Os` decoder cycles by 6% (506 instead of 478 thousand per decoding; the compiler placed the code differently).

### Final test: complete integer receiver with its selector (`3gpp/chip/rx_test.py`, `rx_test.csv`, `rx_chip-*.csv`, `logs/rx_test.txt`; supersedes the selector numbers above)
40,000 new blocks per channel, SNR 5 to 25 dB, SIR -3 to 15 dB; one integer C program for correct blocks and cycles; protocol fixed before the blocks existed. Main setting, `-O3`, work relative to no selector, 95% intervals over blocks and trainings:

| channel | correct: simple / no selector / network | work, network | linear rule, same correct blocks | network against linear |
|---|---|---|---|---|
| EPA | 64.9 / 85.1 / 84.8% | 58.5% [56.8, 59.8] | 63.4% | -7.8% [-10.3, -5.2] |
| ETU | 62.1 / 77.6 / 77.4% | 60.5% [58.9, 61.9] | 63.6% | -4.9% [-8.6, -2.4] |
| robot, second half | 63.9 / 84.1 / 83.8% | 57.4% [55.7, 58.7] | 62.1% | -7.5% [-10.2, -4.8] |

**Both rules of the protocol pass on all channels**: the selector is useful (39 to 43% fewer cycles, 0.19 to 0.26 points fewer correct blocks) and the network earns its place (5 to 8% fewer cycles than the linear rule). With `-Os` the numbers differ by at most 0.2 points. At all other ten prices the network is below the linear rule too; at the lowest and highest price it lies outside the range of the rule's settings.
Complete runs on the chip, 48 other blocks: decisions and results identical to this computer, cycles within 0.7% of the sum of the parts. Not counted: CRC, gain control, noise estimation, random numbers. The first start of the script failed on a name clash before it read any data.

### RedCap (`3gpp/redcap/rc_test.py`, `rc_test.csv`, `rc_chip-*.csv`, `logs/rc_test.txt`)
One packet of 6 resource blocks, 528 data bits, 5G LDPC code; 20,000 new packets per channel, SNR 0 to 20 dB, SIR -3 to 15 dB; protocol fixed before the packets existed. Main setting, `-O3`, work relative to the same receiver without a selector (one joint attempt), 95% intervals:

| channel | correct: simple / no selector / network | million cycles, no selector | work, network | linear rule, same correct packets | network against linear |
|---|---|---|---|---|---|
| TDL-A30 | 64.5 / 78.39 / 78.36% | 11.08 | 40.7% [40.1, 41.3] | 50.1% | -18.8% [-25.0, -11.5] |
| TDL-C300 | 66.3 / 79.72 / 79.61% | 10.80 | 43.8% [43.2, 44.5] | 47.3% | -7.4% [-11.4, -4.8] |
| TDL-B100 (never seen) | 65.7 / 79.43 / 79.36% | 10.85 | 42.3% [41.7, 43.0] | 48.1% | -12.0% [-19.8, -7.7] |
| robot1, second half | 63.4 / 77.64 / 77.59% | 11.34 | 39.6% [38.9, 40.2] | 45.1% | -12.2% [-16.7, -7.9] |

**Both rules pass on all four channels**: 56 to 60% fewer cycles, 0.03 to 0.11 points fewer correct packets, 7 to 19% fewer cycles than the linear rule. The size of the advantage over the rule is uncertain at so few lost packets, because the rule's curve is steep there. `-Os` within 0.6 points.
At other prices the interval against the linear rule includes zero once (TDL-C300, highest price). Not counted: CRC, gain control, noise estimation, random numbers, FFT.

### NB-IoT with the deadline of 12 ms (`3gpp/chip/deadline_test.py`, `deadline.csv`, `logs/deadline.txt`)
40,000 new blocks per channel; a block counts only if decoded within 12 ms. *Fixed*: no selector, better of two orders. Mean of the three channels, ranges over channels:
| clock | fixed receiver, order | correct: fixed / linear / network | million cycles: fixed / linear / network | work saved by the network | useful | better than linear |
|---|---|---|---|---|---|---|
| 100 MHz | simple first | 63.6 / 63.5 / 63.5% | 0.41 / 0.35 / 0.34 | 15 to 17% | yes | **no** |
| 130 MHz | joint at once | 78.8 / 78.7 / 78.7% | 1.44 / 0.88 / 0.81 | 43 to 44% | yes | yes |
| 165 MHz | simple first | 79.9 / 79.8 / 79.8% | 0.93 / 0.79 / 0.74 | 20 to 21% | yes | yes |
| 240 MHz | joint at once | 80.1 / 80.3 / 80.3% | 1.74 / 0.82 / 0.79 | 54 to 55% | **no** | yes |
| 400 MHz | simple first | 81.8 / 81.5 / 81.6% | 1.48 / 1.00 / 0.95 | 35 to 37% | yes | yes |

At 240 MHz the first rule fails narrowly: on EPA the interval of the loss reaches 0.52 points, 0.50 allowed. At 100 MHz the network is not better than the linear rule on ETU.
**A joint attempt with its decoding takes 1.43 million cycles, so nothing helps below about 120 MHz.** An earlier version of the letter gave 78 to 99 MHz from the average time; that was misleading and is corrected.
The thresholds have to be chosen for the clock: with the old ones the network delivers 5 to 9 points less at 130 MHz. Cycles are means of the parts; single blocks differ by up to 5%.

### More than one interfering cell (`3gpp/chip/crowd_test.py`, `crowd.csv`, `logs/crowd.txt`)
10,000 new blocks per case and channel; receiver and selector unchanged, made for one cell. Mean of the three channels, ranges over channels. *Told*: a receiver that knows the channels of the strongest / of up to three cells.
| cells | correct: simple / full / network | told | gain over simple, points | work saved | points lost, at most | separation useful |
|---|---|---|---|---|---|---|
| 1 | 64.2 / 82.6 / 82.4% | 89 / 89% | 15.0 to 20.3 | 39 to 42% | 0.30 | yes |
| 2, second 20 dB weaker | 63.9 / 81.1 / 80.9% | 88 / 88% | 13.9 to 18.7 | 39 to 41% | 0.30 | yes |
| 2, second 15 dB weaker | 63.4 / 78.9 / 78.7% | 86 / 86% | 12.9 to 16.7 | 40 to 41% | 0.25 | yes |
| 2, second 10 dB weaker | 62.5 / 74.3 / 74.1% | 82 / 85% | 9.2 to 13.1 | 39 to 39% | 0.30 | yes |
| 2, second 6 dB weaker | 61.8 / 69.6 / 69.4% | 76 / 83% | 5.6 to 8.8 | 38 to 41% | 0.36 | yes |
| 2, second 3 dB weaker | 61.7 / 67.4 / 67.3% | 74 / 82% | 4.2 to 6.8 | 39 to 39% | 0.23 | **no** |
| 2, equal | 60.6 / 65.6 / 65.4% | 72 / 81% | 3.5 to 5.7 | 39 to 41% | 0.29 | **no** |
| 3, equal | 59.4 / 62.2 / 62.0% | 67 / 73% | 2.0 to 3.1 | 42 to 45% | 0.30 | **no** |
| 4, equal | 58.8 / 61.0 / 60.8% | 66 / 67% | 1.5 to 2.3 | 46 to 47% | 0.27 | **no** |
| 8, equal | 58.3 / 60.0 / 59.8% | 65 / 65% | 1.2 to 1.8 | 49 to 50% | 0.34 | **no** |
| 2, equal, each at full power | 48.9 / 55.1 / 55.0% | 63 / 79% | 3.8 to 7.9 | 34 to 38% | 0.23 | **no** |
| 3, equal, each at full power | 39.7 / 42.6 / 42.5% | 48 / 66% | 2.0 to 3.5 | 38 to 42% | 0.18 | **no** |
| 4, equal, each at full power | 32.6 / 34.5 / 34.3% | 38 / 41% | 1.7 to 1.8 | 42 to 45% | 0.22 | **no** |

**Limit**: one dominant cell. Separation keeps at least 5 points if the second cell is 6 dB weaker or more. The selector itself stays useful in all 13 cases without new training. Against the linear rule at the same price it is better in 12; with one cell the interval includes zero in this smaller test.
Two equal cells leave room: 81% with all channels known, 65% reached. A prototype for two unknown cells (`crowd3.py`, `SEARCH.md`) recovers only a small part of it.

### Checks after a critical reading of the letter
Both were made after the final tests, on the same test blocks, with nothing trained or tuned again except the two thresholds of the classical rule (on the threshold packets). They are descriptive, not a new confirmation.
- **Slower program memory** (`3gpp/chip/wait_test.py`, `3gpp/redcap/wait_test.py`, `wait.csv`): one extra cycle per instruction fetch. All receivers take 1.5 to 1.6 times the cycles; the network's savings change by at most 0.1 points (NB-IoT 40 to 43%, RedCap 56 to 60%). One joint attempt with its decoding then needs 184 instead of about 120 MHz for the 12 ms.
- **RedCap, classical stopping rule** (`3gpp/redcap/stopping.csv`): the decoder stops after four iterations if more than 499 (first decoding) or 550 (second) failed checks were counted; no cost charged for the rule.
| channel | correct: full / stopping rule / linear / network | saved: stopping rule / linear / network |
|---|---|---|
| TDL-A30 | 78.39 / 78.33 / 78.31 / 78.36% | 40 / 55 / 59% |
| TDL-C300 | 79.72 / 79.63 / 79.62 / 79.61% | 37 / 52 / 56% |
| TDL-B100 | 79.43 / 79.36 / 79.33 / 79.36% | 38 / 54 / 58% |
| robot1 | 77.64 / 77.56 / 77.57 / 77.59% | 40 / 56 / 60% |

So about two thirds of the RedCap saving is available with a known rule for the decoder; the letter now says this and cites earlier stopping rules, including one with machine learning (Gunturu et al., WCNC 2021).

### RedCap with one HARQ retransmission (`3gpp/redcap/harq.py`, `harq_test.py`, `harq_test.csv`)
A packet that fails is sent once more with redundancy version 2; the receiver adds both copies. 20,000 new packets per channel and case; the channels of the second copy are the same (static) or new. Both rules of `PROTOCOL.md` are met in all eight cases.
| case | delivered after both: simple / full / linear / network | cycles of both saved: linear / network | points lost by the network | lost if only reliabilities are kept |
|---|---|---|---|---|
| static, TDL-A30 | 76.6 / 88.0 / 87.9 / 87.9% | 53 / 59% | 0.05 (up to 0.09) | 1.04 |
| static, TDL-C300 | 80.2 / 90.2 / 90.1 / 90.1% | 50 / 54% | 0.06 (up to 0.10) | 0.81 |
| static, TDL-B100 | 77.9 / 89.3 / 89.3 / 89.2% | 52 / 56% | 0.07 (up to 0.10) | 1.03 |
| static, robot1 | 74.7 / 87.1 / 87.0 / 87.0% | 54 / 60% | 0.07 (up to 0.11) | 1.14 |
| new, TDL-A30 | 83.5 / 93.2 / 93.0 / 92.9% | 48 / 53% | 0.28 (up to 0.36) | 1.10 |
| new, TDL-C300 | 86.7 / 94.6 / 94.5 / 94.5% | 47 / 50% | 0.17 (up to 0.23) | 0.89 |
| new, TDL-B100 | 85.5 / 94.2 / 94.0 / 94.0% | 48 / 52% | 0.20 (up to 0.27) | 0.93 |
| new, robot1 | 82.6 / 92.8 / 92.6 / 92.5% | 50 / 54% | 0.26 (up to 0.34) | 1.15 |

- **Giving up has a hidden cost**: a joint attempt that was skipped on the first copy leaves poorer reliabilities for the second. The receiver therefore also keeps the samples of the first copy (936 complex samples) and makes up the skipped attempt when the second copy needs one.
- At most 0.12 more transmissions per 100 packets. Cycles + price x lost packets of the network are 1 to 2% below the linear rule (95% intervals below 1 in all cases); its cycles alone are 6 to 13% lower, with up to 0.09 points fewer packets.
- Cycles from measured parts, no complete run on the simulated chip. ACK/NACK errors, delay between the copies and a third transmission are not simulated.

### NB-IoT with one HARQ retransmission (`3gpp/chip/harq.py`, `harq.h`, `harq_test.py`, `harq_test.csv`)
The second copy carries the same coded bits (no redundancy version in the downlink). 40,000 new blocks per channel and case. Both rules of `PROTOCOL.md` are met in all six cases.
| case | delivered after both: simple / full / linear / network | cycles of both saved: linear / network | points lost by the network | lost if only reliabilities are kept |
|---|---|---|---|---|
| static, EPA | 74.5 / 91.8 / 91.6 / 91.6% | 45 / 46% | 0.23 (up to 0.29) | 0.52 |
| static, ETU | 72.6 / 86.0 / 85.8 / 86.0% | 40 / 42% | 0.02 (up to 0.10) | 0.06 |
| static, robot1 | 73.6 / 91.6 / 91.3 / 91.3% | 44 / 46% | 0.22 (up to 0.29) | 0.52 |
| new, EPA | 86.3 / 97.2 / 97.0 / 97.0% | 38 / 40% | 0.13 (up to 0.18) | 0.20 |
| new, ETU | 84.5 / 94.4 / 94.3 / 94.4% | 36 / 38% | -0.00 (up to 0.05) | 0.01 |
| new, robot1 | 85.3 / 96.7 / 96.5 / 96.6% | 40 / 42% | 0.11 (up to 0.15) | 0.27 |

| case | cycles + price x lost blocks, network against linear |
|---|---|
| static, EPA | 0.989 [0.984, 0.994] |
| static, ETU | 0.987 [0.982, 0.991] |
| static, robot1 | 0.987 [0.982, 0.992] |
| new, EPA | 0.981 [0.973, 0.989] |
| new, ETU | 0.980 [0.970, 0.990] |
| new, robot1 | 0.983 [0.974, 0.992] |

- The network's advantage over the linear rule is small here: 2 to 4% fewer cycles with 0.02 to 0.17 points more blocks.
- At most 0.25 more transmissions per 100 blocks. The added steps cost 31,000 cycles for the first decoding of the second copy; one joint attempt costs 1.02 million.
- Cycles from measured parts, no complete run on the simulated chip. The added steps give the same results on the chip as on this computer (six blocks). Not simulated: ACK/NACK errors, delay between the copies, a third transmission, the 12 ms deadline together with a retransmission.

### Repetitions, 1 to 2048 copies (`3gpp/chip/rep.py`, `rep.h`, `rep_test.py`, `rep_test.csv`)
Three channels together (EPA and ETU at 1 Hz, route with a device that stands still), 60,000 blocks per case, fewer above 64 copies (2,343 at 2048). *same*: the other cell repeats too, *random*: its symbols change in every copy; *weak*: SNR per copy 5 to 25 dB minus 10 log10 of the copies, *strong*: 5 to 25 dB per copy. The rules of `PROTOCOL.md` are met in all 48 cases.
| case | copies | correct: simple / full / network | cycles saved: linear / network | points lost | cost, network against linear |
|---|---|---|---|---|---|
| same, weak | 1 | 63.7 / 82.2 / 81.9% | 38 / 41% | 0.22 | 0.994 [0.993, 0.996] |
| same, weak | 2 | 65.3 / 82.2 / 82.2% | 31 / 34% | 0.07 | 0.994 [0.992, 0.996] |
| same, weak | 4 | 66.2 / 81.9 / 81.8% | 27 / 29% | 0.03 | 0.996 [0.995, 0.997] |
| same, weak | 8 | 75.0 / 84.7 / 84.7% | 15 / 21% | 0.03 | 0.997 [0.996, 0.998] |
| same, weak | 16 | 81.5 / 86.6 / 86.6% | 28 / 32% | 0.03 | 0.997 [0.996, 0.998] |
| same, weak | 32 | 84.6 / 87.0 / 87.0% | 41 / 44% | 0.03 | 0.998 [0.997, 0.999] |
| same, weak | 64 | 86.2 / 87.2 / 87.2% | 52 / 54% | 0.02 | 0.999 [0.998, 1.000] |
| same, weak | 128 | 86.8 / 87.1 / 87.1% | 62 / 62% | 0.01 | 0.999 [0.999, 1.000] |
| same, weak | 256 | 86.4 / 86.6 / 86.6% | 66 / 68% | 0.01 | 1.000 [0.999, 1.000] |
| same, weak | 512 | 91.5 / 91.5 / 91.5% | 63 / 63% | 0.00 | 1.000 [1.000, 1.000] |
| same, weak | 1024 | 91.1 / 91.1 / 91.1% | 65 / 65% | 0.00 | 1.000 [1.000, 1.000] |
| same, weak | 2048 | 87.7 / 87.7 / 87.7% | 71 / 71% | 0.00 | 1.000 [1.000, 1.001] |
| same, strong | 1 | 63.7 / 82.1 / 81.9% | 38 / 41% | 0.21 | 0.994 [0.993, 0.996] |
| same, strong | 2 | 68.4 / 87.7 / 87.6% | 20 / 23% | 0.05 | 0.995 [0.993, 0.997] |
| same, strong | 4 | 71.1 / 91.5 / 91.5% | 10 / 13% | 0.03 | 0.996 [0.994, 0.998] |
| same, strong | 8 | 81.1 / 95.8 / 95.8% | 1 / 2% | 0.01 | 0.997 [0.995, 0.999] |
| same, strong | 16 | 88.6 / 97.8 / 97.8% | 0 / 1% | 0.00 | 0.997 [0.994, 1.000] |
| same, strong | 32 | 93.4 / 98.8 / 98.8% | -0 / -0% | 0.00 | 0.996 [0.991, 1.000] |
| same, strong | 64 | 96.7 / 99.4 / 99.4% | -1 / -0% | 0.00 | 0.993 [0.984, 1.000] |
| same, strong | 128 | 98.5 / 99.8 / 99.8% | -1 / -1% | 0.00 | 1.000 [1.000, 1.000] |
| same, strong | 256 | 99.5 / 100.0 / 100.0% | -0 / -0% | 0.00 | 1.000 [1.000, 1.000] |
| same, strong | 512 | 99.8 / 99.9 / 99.9% | -0 / -0% | 0.00 | 1.000 [0.998, 1.000] |
| same, strong | 1024 | 100.0 / 100.0 / 100.0% | -0 / -0% | 0.00 | 1.000 [1.000, 1.000] |
| same, strong | 2048 | 100.0 / 100.0 / 100.0% | -0 / -0% | 0.00 | 1.000 [1.000, 1.000] |
| random, weak | 1 | 63.5 / 82.4 / 82.2% | 38 / 41% | 0.20 | 0.994 [0.993, 0.996] |
| random, weak | 2 | 72.9 / 73.9 / 73.8% | 38 / 43% | 0.14 | 0.994 [0.992, 0.996] |
| random, weak | 4 | 80.0 / 80.4 / 80.3% | 42 / 47% | 0.09 | 0.993 [0.989, 0.998] |
| random, weak | 8 | 84.7 / 85.0 / 84.9% | 34 / 39% | 0.04 | 0.998 [0.997, 0.999] |
| random, weak | 16 | 87.8 / 87.9 / 87.9% | 44 / 44% | 0.03 | 0.998 [0.997, 0.999] |
| random, weak | 32 | 88.6 / 88.7 / 88.7% | 53 / 52% | 0.03 | 0.999 [0.999, 1.000] |
| random, weak | 64 | 88.1 / 88.2 / 88.2% | 61 / 59% | 0.01 | 0.999 [0.998, 1.000] |
| random, weak | 128 | 87.4 / 87.4 / 87.4% | 67 / 66% | 0.01 | 1.000 [1.000, 1.001] |
| random, weak | 256 | 87.0 / 87.1 / 87.1% | 69 / 68% | 0.01 | 1.000 [0.999, 1.001] |
| random, weak | 512 | 91.8 / 91.8 / 91.8% | 63 / 63% | 0.00 | 1.000 [1.000, 1.000] |
| random, weak | 1024 | 91.0 / 91.0 / 91.0% | 66 / 66% | 0.00 | 1.000 [1.000, 1.000] |
| random, weak | 2048 | 88.7 / 88.7 / 88.7% | 70 / 70% | 0.00 | 1.000 [1.000, 1.000] |
| random, strong | 1 | 63.4 / 82.4 / 82.2% | 38 / 41% | 0.21 | 0.994 [0.993, 0.996] |
| random, strong | 2 | 76.4 / 77.2 / 77.1% | 28 / 33% | 0.07 | 0.995 [0.992, 0.997] |
| random, strong | 4 | 85.4 / 85.6 / 85.6% | 22 / 30% | 0.06 | 0.990 [0.983, 0.997] |
| random, strong | 8 | 91.8 / 91.8 / 91.8% | 20 / 29% | 0.00 | 0.994 [0.993, 0.994] |
| random, strong | 16 | 95.7 / 95.7 / 95.7% | 19 / 25% | 0.00 | 0.995 [0.994, 0.996] |
| random, strong | 32 | 97.7 / 97.7 / 97.7% | 15 / 21% | 0.00 | 0.995 [0.995, 0.996] |
| random, strong | 64 | 98.9 / 98.9 / 98.9% | 9 / 14% | 0.00 | 0.994 [0.991, 0.995] |
| random, strong | 128 | 99.5 / 99.5 / 99.5% | 5 / 8% | 0.00 | 0.990 [0.979, 0.995] |
| random, strong | 256 | 99.8 / 99.9 / 99.8% | 1 / 3% | 0.00 | 1.002 [0.994, 1.037] |
| random, strong | 512 | 99.9 / 99.9 / 99.9% | 1 / 1% | 0.00 | 0.999 [0.997, 1.001] |
| random, strong | 1024 | 100.0 / 100.0 / 100.0% | 0 / 0% | 0.00 | 1.000 [0.998, 1.002] |
| random, strong | 2048 | 100.0 / 100.0 / 100.0% | 0 / -0% | 0.00 | 1.000 [1.000, 1.000] |

- If the other cell repeats too, the simple stage needs about 16 copies (weak) or more than 8 (strong) to deliver what one copy delivers with the network (82%).
- The joint attempt adds 18 points at one copy, 2.4 at 32, 0.35 at 128 and nothing from 1024 on (weak, same). With changing interference it adds 1 point at two copies and at most 0.4 from four on.
- Up to four copies the selector is the one of the letter, not trained again. From about 128 copies on the network has no advantage over the linear rule. For strong signals nearly every block is right at the first decoding, and nothing is saved (-0.7 to 2% from 8 copies on when the other cell repeats).
- More cycles than *full* by up to 0.7% in eight strong cases: the features cost more than they save there.
- The jump between 256 and 512 copies comes from the longer averaging of the channel estimate (64 instead of 16 ms).
- Cycles from measured parts; the new steps give the same sums on the chip as on this computer. Not simulated: gaps for synchronisation signals, moving devices, misaligned repetitions of the other cell, decoding before all copies have arrived.

## What the training costs (`3gpp/chip/learn.py`, `learn_parts.py`, `learn_cost.py`, `learn_plots.py`)
NB-IoT, one copy; three trainings per point, measured on 60,000 new blocks. Descriptive; nothing in the receiver was changed because of it. Charts in `3gpp/chip/plots/`.
- **Steps** (360,000 blocks): the network saves 41% after 300 steps and 43% after 10,000; the linear rule 32% and 41%. Losses 0.2 to 0.25 points throughout.
- **Blocks** (10,000 steps): with 360 blocks both lose about 4 points, with 3,600 about 0.8, from 12,000 on 0.2 to 0.4.
- **Everything on the chip** (labelling the training blocks, training in software floating point, thresholds, receiving; `learn_cost.csv`): up to 100,000 received blocks training costs more than it saves, for both. At 1 million blocks 31% is saved with the linear rule and 26% with the network, at 100 million 40% with both, at 1 billion 41% and 42%. In cycles + price x lost blocks the network is ahead only beyond about 10 million blocks. The amount of training is chosen per case on the blocks it is measured on.
- One training sample through all six classifiers costs 0.86 million cycles for the network and 0.04 million for the linear rule. A chip with a floating-point unit or training in integers would be cheaper; not measured.
- **Trained once before delivery**, as in the letter, the device pays none of this.

## Memory of the channels, NB-IoT (`3gpp/chip/mem.h`, `mem_test.py`, `mem_control.py`)
Suggested by the author. After a successful search the receiver keeps the channels of both cells (14 words) and starts the next search from them. Nine cases, 180,000 new blocks of 4,500 devices, closed loop, rules in `PROTOCOL.md`. Delivered of 100 / cycles saved against the full search without memory; last column: network with memory against the full search, points, 95% interval over devices.

| case | full search | network | network + memory | linear + memory | more delivered |
|---|---|---|---|---|---|
| EPA5, 30 ms | 85.5 | 85.2 / 42.2% | 86.3 / 44.6% | 86.4 / 38.8% | +0.8 [0.6, 1.0] |
| EPA5, 120 ms | 84.8 | 84.5 / 44.4% | 85.4 / 46.3% | 85.5 / 39.8% | +0.6 [0.4, 0.8] |
| EPA5, 480 ms | 84.3 | 84.0 / 43.4% | 85.1 / 45.5% | 85.2 / 39.1% | +0.9 [0.6, 1.1] |
| ETU1, 30 ms | 77.9 | 77.6 / 41.5% | 80.3 / 47.3% | 80.4 / 40.2% | +2.5 [2.0, 2.9] |
| ETU1, 120 ms | 78.1 | 77.9 / 40.5% | 79.6 / 43.3% | 79.6 / 36.0% | +1.4 [1.1, 1.7] |
| ETU1, 480 ms | 76.7 | 76.4 / 42.0% | 77.7 / 43.2% | 77.8 / 35.5% | +1.0 [0.8, 1.3] |
| EVA5, 30 ms | 84.2 | 83.9 / 41.9% | 85.2 / 44.5% | 85.3 / 37.7% | +1.1 [0.9, 1.3] |
| EVA5, 120 ms | 83.1 | 82.8 / 43.6% | 83.7 / 45.4% | 83.9 / 38.6% | +0.7 [0.4, 0.9] |
| EVA5, 480 ms | 83.3 | 83.1 / 43.4% | 84.1 / 44.8% | 84.2 / 38.4% | +0.8 [0.6, 1.1] |
| all | 82.0 | 81.7 / 42.5% | 83.1 / 45.0% | 83.1 / 38.2% | +1.1 [1.0, 1.2] |

- **Both rules are met.** Over all cases the network with memory delivers 1.1 points more than the full search (0.6 to 2.5 per case) with 45% fewer cycles. In cycles + price x lost blocks it is below the network without memory and below the linear rule with memory (all cases together 0.925 [upper limit 0.937]; EVA5 at 120 ms alone reaches 1.013).
- **The expectation that the gain fades at 480 ms was wrong**, so a control was added after the test (`mem_control.csv`, full search, same blocks): delivered without memory 82.0, own memory 83.4, memory of the same device from a random other moment 83.2, memory of *another device* 83.0. **About three quarters of the gain is not memory**: any realistic pair of channels is a better first start than the flat guess of the letter's receiver. The memory itself matters for the slow channel: ETU1 at 30 ms 80.6 against 79.0 with another device's channels, at 120 ms 79.7 against 79.0; for EPA5 and EVA5 at most 0.15 points.
- This also means that the *full* search of the letter is not the best possible search with four attempts.
- Cost of the memory step: 1,416 cycles per block (0.1% of a joint attempt). Complete runs on the simulated chip: same decisions, cycles 0.99 to 1.01 of the sum of the parts.
- A seventh decision, "is the memory too old?", was tried and dropped: it always said yes to using it.
- Not covered: measured route, RedCap, a neighbour that changes or pauses, repetitions.

## Better starts, NB-IoT (`3gpp/chip/starts.h`, `starts_test.py`)
The control of the memory test showed that the search of the letter starts badly. Here its 16 starts are replaced by stored ones (384 bytes, no memory); the rest of the receiver is the same. 160,000 new blocks, rules in `PROTOCOL.md`. Delivered of 100 / cycles saved against the full search with the letter's starts; last columns: cycles + price x lost blocks of the network with the new starts, against the network with the letter's starts and against the linear rule with the new starts [95% interval].

| channel | full, letter | full, new | network, letter | network, new | linear, new | against letter's starts | against linear |
|---|---|---|---|---|---|---|---|
| EPA | 85.1 | 86.3 | 84.8 / 43.2% | 86.1 / 40.5% | 86.0 / 39.2% | 0.927 [0.920, 0.934] | 0.991 [0.988, 0.994] |
| ETU | 77.4 | 79.8 | 77.2 / 41.5% | 79.6 / 37.9% | 79.5 / 36.7% | 0.909 [0.902, 0.916] | 0.996 [0.994, 0.998] |
| EVA | 84.0 | 85.6 | 83.7 / 42.7% | 85.3 / 40.2% | 85.3 / 38.3% | 0.912 [0.905, 0.920] | 0.996 [0.994, 0.998] |
| route, second half | 84.3 | 85.6 | 84.0 / 44.4% | 85.3 / 41.8% | 85.2 / 40.1% | 0.929 [0.922, 0.937] | 0.992 [0.989, 0.995] |
| all | 82.7 | 84.3 | 82.4 / 42.9% | 84.1 / 40.0% | 84.0 / 38.5% | 0.918 [0.914, 0.922] | 0.994 [0.993, 0.995] |

Delivered after a number of attempts, full search:

| channel | letter, 1 | letter, 4 | new, 1 | new, 2 | new, 4 |
|---|---|---|---|---|---|
| EPA | 83.0 | 85.1 | 83.6 | 85.0 | 86.3 |
| ETU | 74.6 | 77.4 | 74.7 | 77.4 | 79.8 |
| EVA | 81.5 | 84.0 | 81.9 | 84.0 | 85.6 |
| route, second half | 82.4 | 84.3 | 83.0 | 84.3 | 85.6 |

- **All three rules are met**, also on EVA, which neither the starts nor the selectors had seen.
- **Two attempts with the new starts deliver as much as four with the letter's.** The first attempt gains little; the later ones no longer repeat it.
- The share of saved cycles falls from 43 to 40%, because more searches are now worth making. The lead of the network over the linear rule stays. **Correction:** an earlier version of this text said that it shrinks to 0.6%. That number (last column) divides by cycles + price x *all* lost blocks, also those that no receiver saves; with the letter's starts it is the same 0.6%. Measured as in the letter, at the same share of correct blocks (`starts_linear.py`, added after the test), the network needs 9.3, 5.0, 3.5 and 9.1% fewer cycles on EPA, ETU, EVA and the route with the new starts, and 5.6, 5.1, 5.5 and 8.6% with the letter's; every 95% interval is below the linear rule.
- The cycles of an attempt depend on the block: 1.02 million on the 24 blocks of the letter, 1.07 on these 72. With the second value the savings of the letter change by at most 0.2 points (`starts_cost.csv`).
- An attempt costs 0.2 to 0.5% more (same 72 blocks for both versions). The complete receiver on the simulated chip makes the same decisions (36 blocks, 11 and 13 attempts; cycles 0.97 and 0.98 of the sum of the parts).
- The selectors with the letter's starts were trained again here, so both versions had the same data; they are not the selectors printed in the letter.
- RedCap: the search found nothing better, no test. Not tested with the new starts: retransmission, repetitions, deadline, more interferers.

## Ten retrainings on a GPU (`3gpp/gpu/big_repeat.csv`)
Test 2 of the part "Eight million packets" of `PROTOCOL.md`: ten times new training packets, training from zero, 100,000 new test packets on each of four channels. **Confirmed.** Means over the channels: NB-IoT 0.20 to 0.28 points lost, 40.8 to 43.5% saved, cycles + price x lost packets 0.94 to 0.96 of the linear rule; RedCap 0.08 to 0.12 points lost, 58.2 to 59.6% saved, 0.89 to 0.91. The network was ahead in ten of ten for both.

## Eight million packets on a GPU (`3gpp/gpu/big_test.csv`, `big_bins.csv`)
Test 1 of the same part: the selectors of the letter, unchanged, on 1,000,000 new packets per channel. **Confirmed on all eight channels.** In brackets 95% intervals over the packets, for the mean of the three trainings.

| receiver | channel | cycles saved, % | in the letter | lost, points | cycles + price x lost, against the linear rule |
|---|---|---|---|---|---|
| NB-IoT | EPA | 41.8 [41.7, 42.0] | 41.5 | 0.22 [0.21, 0.23] | 0.939 [0.935, 0.943] |
| NB-IoT | ETU | 39.4 [39.2, 39.5] | 39.5 | 0.20 [0.19, 0.21] | 0.957 [0.954, 0.961] |
| NB-IoT | EVA | 41.3 [41.2, 41.4] | new | 0.20 [0.19, 0.21] | 0.945 [0.941, 0.949] |
| NB-IoT | robot1 | 42.6 [42.4, 42.7] | 42.6 | 0.23 [0.22, 0.24] | 0.938 [0.934, 0.942] |
| RedCap | TDL-A30 | 59.3 [59.2, 59.4] | 59.3 | 0.07 [0.07, 0.08] | 0.896 [0.891, 0.900] |
| RedCap | TDL-B100 | 58.0 [57.9, 58.1] | 57.7 | 0.09 [0.08, 0.09] | 0.903 [0.898, 0.908] |
| RedCap | TDL-C300 | 55.9 [55.8, 56.0] | 56.2 | 0.12 [0.12, 0.13] | 0.915 [0.910, 0.920] |
| RedCap | robot1 | 60.5 [60.4, 60.6] | 60.4 | 0.07 [0.07, 0.08] | 0.893 [0.888, 0.897] |

By range of SNR and SIR (`big_bins.csv`): the saving comes mostly from weak signals. NB-IoT, mean of the channels: 59 to 69% at 5 to 10 dB, 10 to 14% at 20 to 25 dB. The limit of 0.5 points holds for the average over the range, not everywhere: at 5 to 10 dB the loss is 0.41 to 0.52 points on average and up to 0.61 (EPA, SIR below 3 dB). RedCap: 71 to 76% at 0 to 5 dB, 23 to 45% at 15 to 20 dB, loss at most 0.24 points.

## Sweep over SIR (`3gpp/gpu/sir.py`, `sir.csv`, `sir_mean.csv`, `sir_plot.py`; descriptive, no predictions)
Eight million new packets on Colab (seeds 985000000 and 990000000 and up), SIR -3 to 15 dB in 2 dB bins, SNR uniform as in the letter, receivers and selectors unchanged. Means over four channels, about 444,000 packets per bin:

| SIR bin | NB-IoT simple / full / network, % correct | saved, network (linear) | RedCap simple / full / network, % correct | saved, network (linear) |
|---|---|---|---|---|
| -3 to -1 dB | 30.0 / 77.4 / 77.2 | 32.9% (28.3%) | 35.6 / 74.5 / 74.4 | 59.3% (56.1%) |
| 5 to 7 dB | 68.3 / 82.2 / 82.0 | 44.3% (41.8%) | 69.4 / 78.4 / 78.3 | 58.4% (53.7%) |
| 13 to 15 dB | 86.7 / 88.9 / 88.7 | 48.5% (48.3%) | 82.4 / 84.2 / 84.1 | 56.4% (53.6%) |

- The network loses at most 0.28 points against the full search in every bin of every channel (upper end of the 95% interval).
- Cycles + price x lost packets is below the linear rule in all 72 cells (95% intervals, not corrected for 72 comparisons); the lead is largest under strong interference (6.6% NB-IoT, 13.0% RedCap in the lowest bin) and shrinks to 2.9% and 4.1% in the highest.

## Cells that are not aligned, estimated noise, stronger rivals, perfect decision (`3gpp/real/`; rules in `3gpp/real/PROTOCOL.md`, written before the test packets)
Three questions a reviewer would ask. (1) Do the results survive when the other cell arrives earlier or later (up to 4 us) with another carrier frequency (up to 200 Hz), when the device measures these offsets with errors, its own oscillator is off, and its noise estimate is wrong by up to 3 dB? (2) How far are the networks from a perfect decision? (3) Are they better than known stopping rules?

**All four predictions held on all eight channels** (`confirm.csv`; 100,000 new NB-IoT blocks and 40,000 new RedCap packets per channel, three trainings):

| receiver | channel | simple / full / network, % correct | saved, % [95%] | share of the perfect saving, % | fewer cycles than linear / one number / decoder rule at the same share of correct packets, % |
|---|---|---|---|---|---|
| NB-IoT | EPA | 64.9 / 85.1 / 84.8 | 48.1 [47.0, 48.9] | 67.1 | 9.2 / 15.6 / 41.8 |
| NB-IoT | ETU | 62.4 / 77.9 / 77.7 | 46.2 [45.0, 47.1] | 57.6 | 6.9 / 14.9 / 40.7 |
| NB-IoT | EVA | 64.4 / 83.8 / 83.6 | 47.5 [46.5, 48.3] | 64.8 | 8.2 / 15.3 / 41.5 |
| NB-IoT | robot1 | 63.5 / 84.2 / 83.9 | 48.8 [47.8, 49.6] | 67.4 | 10.0 / 16.5 / 42.5 |
| RedCap | TDL-A30 | 65.1 / 78.7 / 78.6 | 56.9 [56.4, 57.4] | 80.8 | 10.0 / 20.5 / 28.6 |
| RedCap | TDL-B100 | 65.4 / 79.2 / 79.0 | 56.1 [55.6, 56.6] | 80.6 | 9.7 / 19.0 / 26.5 |
| RedCap | TDL-C300 | 66.4 / 79.4 / 79.2 | 54.3 [53.7, 54.8] | 78.9 | 10.7 / 17.4 / 24.5 |
| RedCap | robot1 | 63.0 / 76.8 / 76.7 | 59.0 [58.5, 59.5] | 81.7 | 14.1 / 26.1 / 33.4 |

- **The receiver of the earlier letter breaks without a change.** With these offsets and no correction the full receiver keeps only 35 to 45% of its gain over the simple stage. The correction turns each resource element by the measured offset; an attempt then takes 2% (NB-IoT) or 1% (RedCap) more cycles. Afterwards the difference from aligned cells with known noise is at most 1.4 points (upper end), estimates -0.6 to 0.4.
- **Cells that are not aligned at all** (offset over a whole symbol): almost no gain is left (`sweep.csv`). The method needs a network with aligned cells.
- All NB-IoT receivers now end a decoding after round one if the best path is closed (wrap-around Viterbi, a known rule). It takes 1.64 to 1.44 million cycles off the full receiver without losing packets, so the savings here are not directly comparable with those of the parts above.
- Not predicted correctly on the way (development packets): the rule "lead of the best over the second path" for stopping the NB-IoT decoder saved nothing; the normalized path score replaced it before the test.
- The selectors printed in the earlier letter lose up to 1.1 points with a wrong noise level; the ones here were trained with it.
- Not simulated in this part: how the device measures the offsets of the other cell; see the next part. One part of the test packets (`te3_nb_EPA`) had to be started again, with its planned seed, because two processes compiled the receiver at the same moment; nothing was dropped.
- `sweep.csv`: one quantity at a time, mean of four channels (20,000 NB-IoT, 10,000 RedCap packets per point). `sir.csv`: the test packets by SIR. `wasted.csv`: 56 to 76% of the cycles of the full receiver go into packets that are lost anyway. `full_*.csv`: complete receivers on the simulated CV32E40P, 72 NB-IoT blocks and 24 RedCap packets, all decisions as on the computer, mean cycles within 2% of the sum of the parts.
- Sweeps: errors of 0.5 us or 50 Hz in the measured offsets cost at most 0.3 points, 1 us or 100 Hz up to 3.5, 2 us or 200 Hz nearly the whole gain. With cells not aligned at all the full receiver gains 4 (NB-IoT) and 3 points (RedCap).
- The NB-IoT cycle table (`parts_nb.csv`) had been measured just before the rule for closed paths went into the program. It was measured again after the test (joint attempt +0.03%, later decoder rounds +5% for the network), and all NB-IoT results were recomputed on the same packets with the same networks and thresholds; no saving moved by more than about 0.1 points.

## The device measures the offsets itself; RedCap in TDD as the main case (`3gpp/real/sync.py`; second part of `3gpp/real/PROTOCOL.md`, committed in 87b40cd before the test packets)
Same receivers, networks and thresholds as above. The device now searches the identity of the other cell and measures its delay and frequency on 16 bursts of the 3GPP synchronization signals (SS/PBCH block or NSSS), under the interference of its own cell. The other cell is up to 4 us and 400 Hz off. 40,000 new RedCap packets and 60,000 new NB-IoT blocks per channel (`confirm_sync.csv`, by SIR `sir_sync.csv`):

| receiver | channel | simple / full / network, % correct | saved, % [95%] | share of the perfect saving, % | fewer cycles than linear / one number / decoder rule, % | identity found, % | full receiver behind true offsets, points [95%] |
|---|---|---|---|---|---|---|---|
| RedCap | TDL-A30 | 64.9 / 78.2 / 78.1 | 56.8 [56.4, 57.3] | 80.2 | 8.2 / 19.3 / 27.3 | 98.6 | 0.43 [0.34, 0.52] |
| RedCap | TDL-B100 | 64.7 / 78.5 / 78.4 | 56.5 [56.0, 57.0] | 80.4 | 11.3 / 19.8 / 27.4 | 99.2 | 0.27 [0.19, 0.36] |
| RedCap | TDL-C300 | 66.5 / 79.3 / 79.1 | 54.5 [53.9, 55.0] | 79.0 | 12.6 / 20.2 / 26.2 | 99.4 | 0.20 [0.11, 0.28] |
| RedCap | robot1 | 62.9 / 76.5 / 76.5 | 58.6 [58.1, 59.0] | 80.9 | 12.4 / 21.9 / 29.6 | 98.2 | 0.60 [0.50, 0.69] |
| NB-IoT | EPA | 64.7 / 85.4 / 85.1 | 49.0 [47.9, 49.9] | 68.9 | 10.4 / 16.1 / 42.6 | 99.5 | 0.12 [0.06, 0.18] |
| NB-IoT | ETU | 62.6 / 77.6 / 77.3 | 46.8 [45.6, 47.8] | 57.9 | 5.4 / 14.1 / 41.4 | 99.9 | 1.14 [0.99, 1.28] |
| NB-IoT | EVA | 64.4 / 83.7 / 83.5 | 48.0 [47.0, 48.9] | 65.1 | 8.8 / 15.1 / 41.9 | 99.6 | 0.68 [0.57, 0.78] |
| NB-IoT | robot1 | 63.3 / 84.6 / 84.3 | 49.2 [48.1, 50.2] | 68.6 | 10.2 / 16.3 / 42.9 | 99.6 | 0.15 [0.10, 0.21] |

- **S1, S2 and S3 held on all eight channels. S4 failed on one:** on ETU (NB-IoT) the measured offsets cost 1.14 points [0.99, 1.28], more than the limit of 1. The median timing error there is 0.54 us: the echoes of ETU reach 5 us, and 180 kHz resolve them poorly. Nothing was tuned after the test.
- Assumptions: both cells send their synchronization signals at the same moment and, for NB-IoT, count the frames alike; the device does not move; its cycles for the measurement are not counted; the PBCH data of the other cell are unknown to the device.
- Check: SSS of all 1008 identities, PSS, and the sequence and places of the PBCH pilots agree with the independent library py3gpp. The NSSS follows TS 36.211, 10.2.7.2, and was not compared with a second implementation.
- On the way (development packets): the first frequency estimate had a floor of 25 to 85 Hz because symbols on different tones were compared. It now compares only symbols on the same tones and uses all strong echoes.
- The evaluation of robot1 (NB-IoT) started before the last of its four files was written, because two lines of a warning were counted as finished files. It was repeated with all 60,000 blocks; no saving, loss or verdict changed by more than 0.1 points.
- `sync_sweep.csv` (4,000 packets per channel, descriptive), points behind the true offsets on TDL-A30, TDL-C300, EPA, ETU: 8 bursts: 0.85 / 0.38 / 0.18 / 0.85; 16 bursts: 0.35 / 0.08 / 0.18 / 1.25; 32 bursts: 0.35 / 0.10 / 0.05 / 1.00; 16 bursts, new fading in each: -0.05 / 0.00 / 0.05 / -0.47.

### Energy: an illustration, neither simulated nor measured (`3gpp/real/energy.py`)
Clock cycles of `ablation.csv` times published power figures; sources in the head of the script. Main case: 33 pJ per cycle (Vega, 22 nm); range 28.7 (core alone, 65 nm) to 80 pJ (65 nm cluster with memory).

| | RedCap | NB-IoT |
|---|---|---|
| processor, full receiver / with networks, uJ per packet | 360-382 / 158-164 | 47-60 / 24-33 |
| radio module receiving for 1 ms, uJ | 336 (LTE-M as stand-in) | 222 |
| less energy to receive a packet, main case (range) | 29-31% (27-43%) | 8-10% (7-18%) |

Whole device (`budget.csv`): one report per hour with one received packet, less than 0.02% (the budget is a lower bound: sleep and synchronization, about 1.3 J for LTE-M and 0.2 J for NB-IoT; sending left out). Connected RedCap device that receives a packet and answers with 1 ms at 23 dBm: 7% every 20 ms, 4% every 100 ms, 0.6% every second. All with an interfering cell and the signal strengths of the test.

`sweep.csv`: the time-offset curve without correction ended at 4 us and the one with correction at 6 us only because the other points had not been simulated. Added on the same packets: 0.25 and 0.5 us with correction, 3 and 6 us without.

`tradeoff.csv` (`3gpp/real/tradeoff.py`, descriptive, Fig. 3 right of the letter): cycles and lost packets of the networks and of the three rules for all prices of a lost packet, on the test packets of `confirm_sync.py`, mean of the four channels.

## Real checksum, places of the decisions, information rule, faster decoders (`3gpp/real/ablate.py`; third part of `3gpp/real/PROTOCOL.md`, committed in 60f0ef9 before the test packets)
Same networks as above. The receivers now check the real CRC (`crc.py`) and never see the sent bits. 40,000 new RedCap packets and 60,000 new NB-IoT blocks per channel (`ablation.csv`). The main table and Figs. 2 (left) and 3 of the letter come from here.

| receiver | channel | simple / full / network, % correct | saved, % [95%] | lost, points | fewer cycles than information / linear rule, % | than networks only inside the decoder / before decoding / before a joint attempt / everywhere else, % |
|---|---|---|---|---|---|---|
| RedCap | TDL-A30 | 64.4 / 77.8 / 77.7 | 57.3 [56.9, 57.8] | 0.10 | 9.6 / 11.8 | 26.1 / 17.3 / 45.6 / 12.5 |
| RedCap | TDL-B100 | 66.0 / 79.2 / 79.1 | 55.9 [55.4, 56.4] | 0.12 | 9.1 / 10.7 | 25.2 / 18.1 / 43.5 / 12.7 |
| RedCap | TDL-C300 | 65.9 / 78.9 / 78.8 | 55.0 [54.5, 55.5] | 0.15 | 8.0 / 10.6 | 24.2 / 18.4 / 42.9 / 12.1 |
| RedCap | robot1 | 63.0 / 76.8 / 76.7 | 58.8 [58.3, 59.3] | 0.08 | 10.4 / 12.7 | 27.8 / 19.2 / 46.8 / 14.4 |
| NB-IoT | EPA | 64.5 / 85.4 / 85.1 | 48.2 [47.2, 49.2] | 0.29 | 22.3 / 9.2 | N/A / 38.0 / 12.5 / 35.4 |
| NB-IoT | ETU | 62.7 / 77.7 / 77.5 | 45.7 [44.6, 46.7] | 0.26 | 20.1 / 6.7 | N/A / 36.6 / 11.4 / 32.4 |
| NB-IoT | EVA | 64.5 / 83.8 / 83.5 | 47.8 [46.7, 48.8] | 0.30 | 20.4 / 6.7 | N/A / 37.9 / 12.7 / 34.9 |
| NB-IoT | robot1 | 63.6 / 84.7 / 84.4 | 49.1 [48.1, 50.1] | 0.38 | 19.2 / 7.6 | N/A / 38.7 / 12.4 / 36.3 |

- **T1, T2 and T4 held.** T3 is supported for matched comparisons only. Two wrong packets passed the checksum (TDL-B100, 2 of 40,000); they count as lost.
- For NB-IoT, the inside-decoder-only neural policy always delivers more packets than the target, at every price, so no point matches. N/A marks these four comparisons. The classical decoder rule in Table I reached the target after widening its sweep. The original CSV files retain endpoint values for audit purposes. Exclude rows or comparisons flagged as uncovered when reporting matched results.
- `decoder_cost.csv`: with a decoder 5, 10 and 20 times faster the networks save 39, 34 and 31% (RedCap) and 41, 41 and 40% (NB-IoT). The simple stage is then much cheaper than the networks.
- `simple_stop` in `ablation.csv`: the simple stage alone with early stopping needs 2.5 to 2.8 million cycles in RedCap, the networks 4.7 to 4.9.
- `crc_cost.csv`: the checksum costs 624 (NB-IoT) and 2,324 (RedCap) cycles. `crc_waste.csv`, `crc_sir.csv`, `crc_tradeoff.csv` (`crc_more.py`): lost work, results by SIR and by price on the same packets. `energy.csv` now uses these cycles.

## Every set of decision places, thresholds alone or together, other conditions (`3gpp/real/policy.py`, `outside.py`; fourth part of `3gpp/real/PROTOCOL.md`)
A review pointed out that the third part had compared only four smaller sets of places. Two unions of two families were missing, and they are the best ones, so the earlier statement "11 to 13% fewer cycles than the best smaller set" was wrong and is withdrawn. Same test packets as the third part; predictions committed before the computation, after a trial on older packets.

Fewer cycles of the networks (all places, thresholds together) at the same share of correct packets, %, mean [smallest, largest channel]:

| compared with | RedCap | NB-IoT |
|---|---|---|
| only before decoding | 18.2 [17.3, 19.2] | 37.8 [36.6, 38.7] |
| only inside the decoder | 25.8 [24.2, 27.8] | N/A |
| only before the joint attempts | 44.7 [42.9, 46.8] | 12.3 [11.4, 12.7] |
| before decoding + inside the decoder | 12.9 [12.1, 14.4] | 34.7 [32.4, 36.3] |
| before decoding + before the joint attempts | 6.0 [5.2, 7.5] | 5.5 [4.1, 7.7] |
| inside the decoder + before the joint attempts | 11.9 [11.0, 13.2] | 0.8 [-0.4, 1.5] |
| networks, thresholds chosen alone | 0.4 [0.3, 0.5] | 2.3 [1.4, 3.7] |
| networks, thresholds from the cost of the next step, no tuning | 5.1 [4.4, 5.9] | 0.8 [-0.0, 2.9] |
| linear rule, thresholds together | 11.5 [10.6, 12.7] | 7.6 [6.7, 9.2] |
| linear rule, thresholds alone | 14.5 [12.8, 15.4] | 9.9 [8.2, 12.2] |
| linear rule, thresholds from the cost of the next step | 28.4 [23.9, 34.2] | 5.0 [4.4, 5.5] |
| networks trained on the value of going on | -1.2 [-1.7, -0.5] | -0.1 [-2.0, 3.4] |

- V1, V3 and V4 held. The covered V2 comparisons meet the target. The inside-decoder-only NB-IoT comparison is unavailable. On ETU, all decisions save −0.43% relative to inside + joint (95% interval −1.64% to 0.88%). The data do not establish a winner there. V4: training on the value of going on helps by 1.2% in RedCap and not in NB-IoT.
- In NB-IoT the untuned linear thresholds beat the tuned ones of the main table; the lead of the networks is then 4 to 6%, not 7 to 9%.
- `all_sets.csv` reports the exploratory search using training seed 0. Of 368 subset–channel rows, 72 are outside the delivery range. Requiring coverage on all four channels leaves 26 of 30 RedCap subsets and 47 of 62 NB-IoT subsets, excluding the empty and full policies. The lowest mean normalized costs among eligible triples in RedCap and quadruples in NB-IoT came from (1, 3, 5) and (2, 3, 5, 6), respectively. This search excludes decision overhead on both sides. The family comparison averages three training seeds and charges the full policy for decision overhead, favoring the restricted alternatives.
- Neural against linear with faster decoders (`decoder_cost.csv`, 1, 5, 10, 20 times): RedCap 11.5, 13.1, 12.4, 12.0%; NB-IoT 7.6, 3.7, 3.1, 2.4%.

Frozen networks and thresholds in new conditions (`outside.csv`, mean of four channels). **U1 held:** mean loss at most 0.5 points, cycles saved on every channel.

| condition | receiver | full receiver loses, % | saved, % | additional loss, points | fewer cycles than linear, % |
|---|---|---|---|---|---|
| link aimed at 10% loss | RedCap | 11.2 | 44 | 0.06 | 19 |
| link aimed at 10% loss | NB-IoT | 10.6 | 32 | 0.20 | 7 |
| link aimed at 5% | RedCap | 5.9 | 40 | 0.06 | 3 |
| link aimed at 5% | NB-IoT | 5.2 | 15 | 0.05 | 5 |
| link aimed at 1% | RedCap | 0.6 | 18 | 0.01 | 6 |
| link aimed at 1% | NB-IoT | 1.9 | 8 | 0.02 | 3 |
| third base station, 6 dB weaker | RedCap | 34.1 | 59 | 0.20 | 12 |
| third base station, 6 dB weaker | NB-IoT | 33.2 | 46 | 0.19 | 12 |
| SIR -10 to -3 dB | RedCap | 30.1 | 58 | 0.19 | 5 |
| SIR -10 to -3 dB | NB-IoT | 25.9 | 34 | 0.45 | 9 |

The NB-IoT links aimed at 1% lost 1.9%. In that condition the linear rule covers only three of the four channels. `tail.csv`: 95th percentile of the cycles per packet in the main test.

### Three-seed subset search

The letter reports this search. Of all sets, 26 of 30 (RedCap) and 47 of 62 (NB-IoT) match on all channels in all trainings, the same counts as with one training. The best sets do not change with the training: with three decisions in RedCap 1, 3, 5 (3.5% fewer cycles for all decisions), with four in NB-IoT 2, 3, 5, 6 (2.4%). Costs of deciding are left out on both sides. Results: `subsets_rc_seeds.csv`, `subsets_nb_seeds.csv` (all rows) and `subsets_*_matched.csv` (ranking). To repeat it, run `python subset_seeds.py rc FOLDER 'TRACE_DIR/te*_{w}_{c}.npz' OUT` from `3gpp/real` and repeat for `nb`. Adapt the glob to the real-CRC files from `gen_crc.py`. FOLDER must contain the original selector checkpoints and held-out threshold packets. The aggregate CSVs alone cannot reconstruct these inputs.

Each training has its own delivery target. Unmatched costs remain missing. Only subsets matched on all four channels for all three seeds enter the rankings.

## Try again on the same samples, or wait for the resend? (`3gpp/real/resend.py`, `resend_test.py`, `resend.csv`; fifth part of `3gpp/real/PROTOCOL.md`)
Both standards send a failed packet again. So a second, stronger attempt on the samples at hand competes with a resend. This test repeats the two older ones ("RedCap with one HARQ retransmission", "NB-IoT with one HARQ retransmission") with the receiver of the letter: other cell not aligned, offsets measured by the device, real checksum. It also gives the waiting receiver its own networks; in the older tests it skipped nothing, which made it look expensive. Predictions committed before any test packet was made.

Mean of four channels; 20,000 RedCap packets and 30,000 NB-IoT blocks per channel. Static: the second copy sees the same channels; new: channels drawn again.

| receiver | resends per 100 packets | delivered after both, % (static / new) | million cycles, both copies (static / new) | energy, uJ, estimated (static / new) |
|---|---|---|---|---|
| RedCap: simple stage only | 35.0 | 77.7 / 85.6 | 11.5 / 10.3 | 838 / 795 |
| RedCap: wait, nothing skipped | 35.0 | 87.9 / 93.1 | 17.5 / 14.0 | 1036 / 919 |
| RedCap: wait, networks | 35.0 | 87.8 / 93.0 | 8.0 / 7.4 | 720 / 701 |
| RedCap: try at once, nothing skipped | 21.8 | 87.8 / 93.0 | 18.3 / 16.0 | 1018 / 942 |
| RedCap: try at once, linear rule | 21.9 | 87.7 / 93.0 | 8.4 / 8.2 | 691 / 682 |
| **RedCap: try at once, networks** | 21.9 | 87.8 / 93.0 | 7.8 / 7.6 | 669 / 663 |
| NB-IoT: simple stage only | 36.3 | 73.6 / 85.2 | 0.40 / 0.37 | 316 / 315 |
| NB-IoT: wait, nothing skipped | 36.3 | 89.3 / 95.7 | 1.53 / 0.92 | 354 / 334 |
| NB-IoT: wait, networks | 36.4 | 89.1 / 95.6 | 0.96 / 0.66 | 335 / 325 |
| NB-IoT: try at once, nothing skipped | 17.2 | 89.7 / 96.1 | 2.28 / 1.87 | 336 / 323 |
| NB-IoT: try at once, linear rule | 17.5 | 89.4 / 96.0 | 1.25 / 1.10 | 303 / 298 |
| **NB-IoT: try at once, networks** | 17.5 | 89.4 / 96.0 | 1.10 / 0.99 | 297 / 294 |

- **W1 failed on one channel.** The networks ask for 13.2 (RedCap) and 18.9 (NB-IoT) fewer resends per 100 packets than the waiting receiver with networks. On ETU it is 15.3, but the interval ends at 14.9, below the promised 15. On all other channels W1 held.
- **W2 held:** at most 0.5 points fewer packets after both copies than the waiting and the full receiver, on every channel (upper ends 0.31 and 0.50).
- **W3 held:** over both copies the networks save 52 to 57% (RedCap) and 47 to 52% (NB-IoT) of the cycles of the full receiver.
- **W4 held, against us:** compared with a waiting receiver that also stops early, trying at once saves no computing: RedCap -3 to +3% cycles, NB-IoT 14 to 49% more. What it saves is resends: air time, delay and reception. Without stopping it would cost 2.2 to 2.8 times the cycles of waiting.
- **W5 held:** on the better link, where the full receiver first fails on 10.9% (RedCap) and 10.3% (NB-IoT), 16.9 and 22.1 fewer resends per 100 packets.
- The energy counts one reception per copy with the figures of `energy.py`. It is an estimate, neither simulated nor measured, and leaves out the feedback that the device sends.
- Limits: one resend, at the same SNR and SIR; the price in the training does not contain the resend; the time until the reply is not modelled.
- A fault of the older RedCap test was found: without a limit of the common scale, a much stronger second copy rounded the first one to zero. At the SNR of the tests it mattered little: of 1,200 trial packets one more was delivered with the limit, and 5 of 2,400 decodings no longer passed the checksum with wrong bits. The older tables are left as they are.
