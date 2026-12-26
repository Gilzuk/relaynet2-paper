# Builds the clock-by-clock simulator. $1: checkout of https://github.com/openhwgroup/cv32e40p at commit b353438ff469c030c89f6804f3b24a2852880e8b; $2: output directory
set -eu
export DESIGN_RTL_DIR="$1/rtl"; H="$(cd "$(dirname "$0")" && pwd)"
verilator --cc --exe --build -j 4 -O3 --x-assign fast --x-initial fast -Wno-fatal -Wno-BLKANDNBLK -Wno-lint -Wno-style --top-module tb -CFLAGS "-O3 -march=native" -f "$1/cv32e40p_fpu_manifest.flist" "$H/tb.sv" "$H/sim.cpp" --Mdir "$2" -o sim
