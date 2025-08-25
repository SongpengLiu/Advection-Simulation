#!/bin/bash
#PBS -q normal
#PBS -j oe
#PBS -l walltime=00:02:00,mem=128GB
#PBS -l wd
#PBS -l ncpus=192
#

e= #echo

r=100
M=1920 # may need to be bigger
#N=$M
N=10000
#opts=-o
#opts=-x
opts=""
ps="96 192"

module load openmpi

for p in $ps; do
    echo ""
    echo mpirun -np $p ./testAdvect $opts $M $N $r
    $e mpirun -np $p ./testAdvect $opts $M $N $r
    echo ""
done

if [ ! -z "$PBS_NODEFILE" ] ; then
    cat $PBS_NODEFILE
fi

exit
