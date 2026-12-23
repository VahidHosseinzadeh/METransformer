#!/bin/bash
# Train one arm with run_mm.sh, then score its long rollouts with scripts/eval_dynamics.py
# (frozen / forecast / measured paths, 30 frames past the context, a camera-pan test).
# Submit from the repo root, from a shell with the environment active (the job inherits it):
#
#   source ~/.bashrc; conda activate torch2.2
#   sbatch --job-name=met_harm_dyn_ms1 submit_dyn.sbatch met_harm_dyn 1
#   SMOKE=1 RUN_TESTS=1 sbatch --job-name=dyn_smoke --time=01:00:00 submit_dyn.sbatch met_harm_dyn 1
#
# Exits with the first failing exit code, so sacct shows crashes as FAILED. A rerun with the same
# arguments resumes training from the save dir's checkpoint.

#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_%x_%j.log

echo ">>> job $SLURM_JOB_ID on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo ">>> python $(which python)"
if [ -n "$RUN_TESTS" ]; then
  python -m pytest -q tests || { echo ">>> tests failed"; exit 1; }
fi
ARM=${1:?usage: sbatch submit_dyn.sbatch <arm> [model_seed]}
SEED=${2:-1}
bash run_mm.sh "$ARM" "$SEED"
status=$?
echo ">>> training exit status $status"
[ $status -ne 0 ] && exit $status
DIR=runs; N=2000
if [ -n "$SMOKE" ]; then DIR=smoke; N=200; fi
python -m scripts.eval_dynamics --run "$DIR/${ARM}${TAG}_ms${SEED}" --n $N --horizon 30
status=$?
echo ">>> eval exit status $status"
exit $status
