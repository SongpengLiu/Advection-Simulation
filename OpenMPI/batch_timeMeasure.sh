#PBS -q normal
#PBS -j oe
#PBS -l walltime=00:00:50,mem=32GB
#PBS -l wd
#PBS -l ncpus=2
#
module load openmpi
mpirun -np 2 ./timeMeasure
cat $PBS_NODEFILE

