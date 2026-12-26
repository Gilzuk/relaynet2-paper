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
