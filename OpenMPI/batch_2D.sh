#!/bin/bash
#PBS -q normal
#PBS -j oe
#PBS -l walltime=00:02:00,mem=64GB
#PBS -l wd
#PBS -l ncpus=36
#

e= #echo

r=200
M=7680 # may need to be bigger
N=$M
x=36
opts="" # "-o"
ps="1 2 4 8 16 32"

module load openmpi

for p in $ps; do
    echo ""
    echo mpirun -np $x ./testAdvect  -P 6 -w $p $opts $M $N $r
    $e mpirun -np $x ./testAdvect -P 6 -w $p $opts $M $N $r
    echo ""
done

if [ ! -z "$PBS_NODEFILE" ] ; then
    cat $PBS_NODEFILE
fi

exit

