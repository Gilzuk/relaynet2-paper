# Saturated channels with up to 31 taps, and predistortion

[M4](../m4_long_memory/README.md) stopped at 11 taps, where a table of averages can still be filled. Here the trellis computes its branch values from one weight per tap and one fitted curve. Rules: [PROTOCOL.md](PROTOCOL.md) (`0cacdc0`, before the test). Article Section V-C, Supplementary Section S41.

**Answer.** The learned DFE does not win on longer channels either, nor with ideal predistortion. Numbers: `results/contrasts.csv`, `results/summary.csv`.

`run_all.sh` repeats everything (about 25 minutes on four cores), `analyse.py` writes the tables, macros and the figure. Fitted receivers (`checkpoints/`) are not stored.
