#!/bin/sh
# test packets of the second part of PROTOCOL.md: sh confirm_sync.sh PYTHON FOLDER
P=$1; D=$2/sy; i=0; mkdir -p $D
( for c in TDL-A30 TDL-B100 TDL-C300 robot1; do i=$((i+1)); for p in 0 1 2 3; do echo $D/te${p}_rc_$c.npz rc $c $((1420000+1000*i+100*p)) 10000; done; done
i=10; for c in EPA ETU EVA robot1; do i=$((i+1)); for p in 0 1 2 3; do echo $D/te${p}_nb_$c.npz nb $c $((1420000+1000*i+100*p)) 15000; done; done ) | xargs -P 4 -L 1 $P gen_sync.py
