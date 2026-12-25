# IEEE article revision history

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
