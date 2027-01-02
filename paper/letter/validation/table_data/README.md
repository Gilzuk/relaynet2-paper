# Verifying Table II
The paper compiles directly from main.tex. The CSV files are copies of the per-channel estimates in the author's public repository.

https://github.com/Gilzuk/relaynet2-paper/tree/c7f20d2d34115a7ae5bb999823cc2871066b57e8/supplementary/dfe_study/letter_gain/3gpp/real

With Python 3, run the following command from this directory to print the rows included in Table II.

    python3 table5.py

The script checks channel coverage, picks the least costly of three matched linear variants on each channel, and reads the corresponding pointwise intervals. It uses the archived bootstrap estimates from ablate.py for loss and policy.py for linear comparisons. It does not refit models or rerun packet simulations.

The last column reports extra cost specific to the neural implementation that would erase its measured cycle advantage. For a fractional saving s relative to the chosen linear policy and N million neural cycles, the difference in thousands of cycles is 1000 N s / (1 - s). This is an analytical sensitivity at fixed decisions. It is not a measurement of memory stalls or execution on a board.
