#PBS -q normal
#PBS -j oe
#PBS -l walltime=00:02:00,mem=64GB
#PBS -l wd
#PBS -l ncpus=8
#
module load openmpi
mpirun -np 8 ./testAdvect -o 1920 10000 100
cat $PBS_NODEFILE

