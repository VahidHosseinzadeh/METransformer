#!/bin/bash
# One METransformer arm on NCSA Delta: train with run_mm.sh, then score its long rollouts with
# scripts/eval_dynamics.py (frozen / forecast / measured paths, 30 frames, a camera-pan test).
#
# Layout: code in /projects/bkhb/$USER/METransformer (rsync), with runs/ and data/ (torchvision
# MNIST root) symlinked to /work/hdd/bkhb/$USER/METransformer/; logs/ must exist. From the repo
# root on Delta:
#   sbatch --job-name=met_h6_tok_ms1 slurm/delta_dyn.slurm met_h6_tok 1
#   sbatch --job-name=dyn_smoke --time=00:30:00 --export=ALL,SMOKE=1,RUN_TESTS=1 \
#       slurm/delta_dyn.slurm met_h6_tok 1
# wandb runs offline (sync from a login node). Exits with the first failing exit code; a rerun
# with the same arguments resumes training from the save dir's checkpoint and skips finished
# phases (training if <run>/DONE exists, scoring if <run>/dynamics_eval.json exists).
#SBATCH --account=bkhb-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60g
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out

echo ">>> job $SLURM_JOB_ID on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
module reset >/dev/null 2>&1   # overwrites $WORK and $SCRATCH: never use those names here
module load pytorch-conda/2.12
echo ">>> python $(which python)"
if [ -n "$RUN_TESTS" ]; then
  python -m pytest -q tests || { echo ">>> tests failed"; exit 1; }
fi
ARM=${1:?usage: sbatch slurm/delta_dyn.slurm <arm> [model_seed]}
SEED=${2:-1}
DIR=runs; N=2000
if [ -n "$SMOKE" ]; then DIR=smoke; N=200; fi
RUN="$DIR/${ARM}${TAG}_ms${SEED}"
# finished phases are skipped, so the job can be resubmitted (or chained) until it is done
if [ -f "$RUN/DONE" ]; then
  echo ">>> $RUN already trained"
else
  NUM_WORKERS=8 EXTRA_ARGS="${EXTRA_ARGS:-} --wandb_mode offline" bash run_mm.sh "$ARM" "$SEED"
  status=$?
  echo ">>> training exit status $status"
  [ $status -ne 0 ] && exit $status
fi
if [ -f "$RUN/dynamics_eval.json" ]; then
  echo ">>> $RUN already scored"; exit 0
fi
python -m scripts.eval_dynamics --run "$RUN" --n $N --horizon 30
status=$?
echo ">>> eval exit status $status"
exit $status
