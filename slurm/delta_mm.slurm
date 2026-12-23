#!/bin/bash
# One Moving MNIST training run (an arm of run_mm.sh) on NCSA Delta, standard protocol.
#
# Layout as slurm/delta_dyn.slurm: code in /projects/bkhb/$USER/METransformer (rsync), runs/ and
# data/ symlinked to /work/hdd/bkhb/$USER/METransformer/, logs/ must exist. From the repo root:
#   sbatch --job-name=met_tl_e6_ms1 --export=ALL,TAG=_e6 slurm/delta_mm.slurm met_tl 1
#   sbatch --job-name=met_e6_ms1 --export=ALL,TAG=_e6,EXTRA_ARGS="--epochs 6" \
#       slurm/delta_mm.slurm met 1
#   sbatch --job-name=mm_smoke --time=00:30:00 --export=ALL,SMOKE=1,RUN_TESTS=1 \
#       slurm/delta_mm.slurm met_tl 1
# wandb runs offline (sync from a login node). A rerun with the same arguments resumes from the
# save dir's checkpoint; the exit code is the training's.
#SBATCH --account=bkhb-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60g
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out

echo ">>> job $SLURM_JOB_ID on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
module reset >/dev/null 2>&1   # overwrites $WORK and $SCRATCH: never use those names here
module load pytorch-conda/2.12
echo ">>> python $(which python)"
if [ -n "$RUN_TESTS" ]; then
  python -m pytest -q tests || { echo ">>> tests failed"; exit 1; }
fi
ARM=${1:?usage: sbatch slurm/delta_mm.slurm <arm> [model_seed]}
SEED=${2:-1}
NUM_WORKERS=8 EXTRA_ARGS="${EXTRA_ARGS:-} --wandb_mode offline" bash run_mm.sh "$ARM" "$SEED"
status=$?
echo ">>> $(date) training exit status $status"
exit $status
