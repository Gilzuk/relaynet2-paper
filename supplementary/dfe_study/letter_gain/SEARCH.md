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
