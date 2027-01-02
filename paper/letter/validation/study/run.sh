#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/letter_gain/3gpp/real:${PYTHONPATH:-}"
mkdir -p data out
g++ -std=c++17 -O3 -fPIC -shared replay.cpp -o replay.so
if [[ "${1:-}" = "--fresh" ]];then
    if compgen -G 'data/*.npz' >/dev/null || compgen -G 'out/*.npz' >/dev/null;then
        echo 'Use a fresh copy without data/ and out/ to regenerate packets and fits.'
        exit 1
    fi
    python3 generate.py fit cal test
    python3 generate.py sync
    python3 fit.py
    python3 score.py
fi
python3 check.py
python3 analysis.py cal
python3 forecast.py
python3 analysis.py test sync
python3 validate.py
python3 draw.py

