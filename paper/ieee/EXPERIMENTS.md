# IEEE article revision history

## 2026-12-31 · R4 · A trellis that learns without known symbols

[Article](main.pdf) · [Supplement](supplementary.pdf) · [Data](../../supplementary/dfe_study/strong_relays/m6_em/README.md)

The protocol was committed before the test (`6ad9e5e`). The article keeps 9 pages and the supplement has 54.

- **EM on the received signal** (V-F, Fig. 4, S44): at 10 dB a trellis that estimates its branch values by expectation-maximization makes 18.0% fewer errors at the destination than the learned DFE, 8.0% fewer than a trellis that knows the amplifier law, and 10% to 93% fewer than the learned DFE on nine changed channels. All four predictions hold. The method is known (Kaleh and Vallet 1994), the comparison is new.
- **Corrected statement** (S5): the learned relay was called the best pilot-free detector. That holds only against the two weak blind receivers of Study T. EM beats it.
- **Corrected baseline**: the CMA update of Study T has a wrong sign in its imaginary part. The effect is small (4.95% instead of 4.92% at the relay at 10 dB).

## 2026-12-28 · R4 · Three open questions tested

[Up to 31 taps](../../supplementary/dfe_study/strong_relays/m5_very_long/README.md) · [Second look](../../supplementary/dfe_study/strong_relays/m3_unfamiliar/README.md) · [Few states, long channels](../../supplementary/dfe_study/long_trellis/README.md)

Each protocol was committed before its test trials. The article has 9 pages and the supplement 52.

- **Saturated channels with 15 to 31 taps** (V-C, S41): the trellis computes its branch values from fitted weights and one curve. With four states it makes 21.5% fewer errors than the learned DFE at 10 dB, with 16 states 29.7%. It wins in all 18 families at 10 and 15 dB, and also with ideal predistortion.
- **Unfamiliar channels** (V-E, S42): estimating the branch values again from the decisions removes 15.6% of the errors at 10 dB. A learned first estimate adds nothing after it.
- **Long changing channels** (VI-D, S43): four competing paths lower the wrong frames in the halls from 1.21% to 1.03%, 16 paths to 0.97%. On Echo64 no clear change.

These replace three statements in the limits and in Section VII that called the questions open.

## 2026-12-28 · R4 · Shorter article, new structure

[Article](main.pdf) · [Supplement](supplementary.pdf) · [New test](../../supplementary/dfe_study/strong_relays/m4_long_memory/README.md)

The article is rewritten in the order problem, solution, what exists, what is new, then background, experiments and choice. It shrinks from 17 to 8 pages. The detail moved to Supplementary Sections S32 to S39 with its text unchanged except for references, and the supplement grows from 40 to 51 pages. No earlier result changes.

One new test (Section V-C, Supplementary Section S40): on saturated channels with up to 11 taps a trellis with four or 16 states makes fewer errors than the learned DFE. This replaces the earlier remark that the learned DFE may suit channels too long for a trellis.

Records older than this entry, the registry in `provenance_audit.py` and the study READMEs use the old numbers. They map as follows.

| Before (R3) | Now |
|---|---|
| Section III, order of the impairments | Supplement S32-B |
| Section IV, analytical insights | Section III-C; the rest in Supplement S32 |
| Section V, receivers and design | Section IV; in full in Supplement S33 |
| Section VI A-D, three-tap channel | Section V-A; in full in Supplement S34 |
| Section VI-E, Tables VII and VIII | Sections V-B, V-D and V-E, Tables I and II |
| Section VII, limits of the comparison | Supplement S35 |
| Section VIII, service targets | Section VI, Fig. 4, Tables III and IV; in full in Supplement S36 |
| Section IX, processing cost | Section VII; in full in Supplement S37 |
| Section X, common budget | Section VI-E; in full in Supplement S38 |
| Data section, list of protocol commits | Supplement S39 |

## 2026-12-25 · R3 · Unfamiliar channels with few pilots

[Article](main.pdf) · [Supplement](supplementary.pdf) · [Data](../../supplementary/dfe_study/strong_relays/m3_unfamiliar/README.md)

New paragraph in Section VI-E and Supplementary Section S28 (Tables S45 and S46, Fig. S24). With 10 or 25 pilots on channels outside the training family, a trellis that estimates its branch values from the pilots does best. A neural estimate has 1.7% more errors than the classical one at 10 dB, so the prespecified stop rule ended this direction. No other result changed.

## 2026-12-25 · R3 · Stronger relays

[Article](main.pdf) · [Supplement](supplementary.pdf) · [Data](../../supplementary/dfe_study/strong_relays/README.md)

New Section VI-E (Tables VII and VIII) and Supplementary Section S27 compare the learned DFE with a Volterra DFE, ViterbiNet, a trellis that averages its branch values from data, and coded relays that decode. The learned DFE beats the linear and Volterra DFEs and loses to both trellis receivers. Decoding at the relay gains more than a change of equalizer. The abstract, contributions, related work and conclusion follow. Later tables move up by two numbers. No earlier result changes. 18 and 33 pages.

## 2026-12-19 · R3 · IEEE TMLCN format

[Article](main.pdf) · [Supplement](supplementary.pdf) · [Replication](REPRODUCE.md)

IEEEtran journal class for IEEE Transactions on Machine Learning in Communications and Networking. The static replay of six measured industrial CIRs is removed (uncited data), the AI disclosure gains a responsibility sentence, and Data and Code Availability cites relaynet2-paper. No other result changes. See README.md, section R3. The R1 and R2 PDFs below are in relaynet2 at `6986d1b2`.

## 2026-12-18 · R2 · Fixed destination, FR1/FR2, LDPC and selective NLMS

[Article](https://github.com/Gilzuk/relaynet2/blob/6986d1b2/paper/ieee/RelayNet_IEEE_R2_CA02_FR1_FR2_NLMS_QoS.pdf) · [Supplement](https://github.com/Gilzuk/relaynet2/blob/6986d1b2/paper/ieee/RelayNet_IEEE_R2_Supplement.pdf) · [Replication](REPRODUCE.md)

Section X compares the receivers at fixed destination, examines waveform and decoder controls, and evaluates the cost of adaptation. Figure 9 on page 14 shows the observed cost and BER. The selected classical policy costs less in all 19 joint service successes. Supplement S24 documents the separate timing and arithmetic models.

Article SHA-256 `f7acc1336bbb41403dbbb510566e854a1eca780c1d60b5d42dfd8a97458cda1c`

Supplement SHA-256 `aae074437011fbdebac8531d4b366b759ce33ee1ba141f9df843516719f6b04f`

## 2026-12-18 · R1 · CA02 Robot Route + 3GPP Indoor Factory

[Full article](https://github.com/Gilzuk/relaynet2/blob/6986d1b2/paper/ieee/RelayNet_IEEE_2026-12-18_CA02_Robot_Route_3GPP_Indoor_Factory_R1.pdf) · [Current article](main.pdf) · [Replication](REPRODUCE.md)

The footer identifies this edition on every page. Section VIII-F starts on page 11. Table 9 gives the reduced factory simulation with fresh paired trials. Table 10 gives the CA02 snapshot replay. Figure 7 on page 12 maps the robot route and relative channel power. The first hop uses measurements at 200 points on a single trip. The second hop is simulated.

SHA-256 of the archived R1 article is `08f3e659a70e04f018f58413b4b8ea48fcf088bb117fcb502e2fe20d29bfc9ac`.

## Previous integrated experiments

[Preceding industrial telemetry edition](https://github.com/Gilzuk/relaynet2/blob/a5367b26cd5c20150398915d1ef10bbb8eb33064/paper/ieee/main.pdf) includes the fixed gateway, pilot recovery, quantization, parity controls and CPU timing. Earlier sections cover saturation, paired training, cascade detection, mobility, adaptive equalization, coding and service targets. The six static industrial responses are separate from the CA02 robot trip.

## Future article updates

Keep revisions on the IEEE article branch, outside the thesis. Update main.tex and main.pdf together. For each added experiment, include the experiment identifier, date and revision in the PDF footer and save a matching full copy named RelayNet_IEEE_YYYY-MM-DD_Experiment_Rn.pdf. Preserve prior snapshots. Prepend a history entry with the new results, page references and SHA-256. Check the two PDFs byte for byte and verify the remote files after publishing.
