#!/bin/sh
# test packets of PROTOCOL.md: sh confirm.sh PYTHON FOLDER
P=$1; D=$2; i=0
( for c in EPA ETU EVA robot1; do i=$((i+1)); for p in 0 1 2 3; do echo $D/te${p}_nb_$c.npz nb $c $((1200000+1000*i+100*p)) 25000 real; done; echo $D/al_nb_$c.npz nb $c $((1205000+1000*i)) 20000 ideal; echo $D/un_nb_$c.npz nb $c $((1200000+1000*i)) 20000 uncorrected; done
i=10; for c in TDL-A30 TDL-B100 TDL-C300 robot1; do i=$((i+1)); for p in 0 1 2 3; do echo $D/te${p}_rc_$c.npz rc $c $((1200000+1000*i+100*p)) 10000 real; done; echo $D/al_rc_$c.npz rc $c $((1205000+1000*i)) 10000 ideal; echo $D/un_rc_$c.npz rc $c $((1200000+1000*i)) 10000 uncorrected; done ) | xargs -P 4 -L 1 $P gen.py
