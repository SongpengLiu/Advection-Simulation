#!/bin/bash
#PBS -q normal
#PBS -j oe
#PBS -l walltime=00:04:00,mem=32GB
#PBS -l wd
#PBS -l ncpus=16
#

e= #echo

r=100
M=10000 # may need to be bigger
N=$M

ps="1 2 4"

for p in $ps; do
    echo ""
	numactl=
    echo OMP_NUM_THREADS=16 $numactl ./testAdvect -P $p -x $M $N $r
    OMP_NUM_THREADS=16 $e $numactl ./testAdvect -P $p -x $M $N $r
    echo ""
done


exit
