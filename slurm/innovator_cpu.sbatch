#!/bin/bash
# A CPU job on innovator's quickq (CPU-bound analysis, no GPU):
#   sbatch -J <name> slurm/innovator_cpu.sbatch <command ...>
# e.g. sbatch -J ft_smooth slurm/innovator_cpu.sbatch python -m scripts.free_transport --gens smooth2
#SBATCH --partition=quickq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
source ~/.bashrc
conda activate torch2.2
cd ~/METransformer
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo ">>> $(date) $(hostname) job $SLURM_JOB_ID: $*"
python -c "import torch, sys; print('torch', torch.__version__, 'python', sys.version.split()[0])"
"$@"
status=$?
echo ">>> $(date) exit $status"
exit $status
