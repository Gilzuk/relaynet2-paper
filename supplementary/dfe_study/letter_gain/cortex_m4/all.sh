# every target and SIR, three at a time; PY: python with PyTorch, SIM: simulator of rtl/build.sh
for q in 4 6 8 10 12; do for t in riscv riscvsoft cortex m4int rv32int m4int_os rv32int_os cv32int cv32int_os cv32wait cv32wait_os; do echo "$q $t"; done; done | OMP_NUM_THREADS=1 xargs -P 3 -L 1 "$PY" run.py
for t in riscv riscvsoft cortex m4int rv32int m4int_os rv32int_os cv32int cv32int_os cv32wait cv32wait_os; do echo $t; "$PY" run.py report $t; done
