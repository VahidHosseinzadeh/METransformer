#!/bin/bash
# Several Moving MNIST runs sharing one GPU. A run of the patch core alone is bound by kernel
# launches and leaves most of an A100 idle, and the GPU is billed whole, so a job runs a set of
# arms side by side. Submit from the repo root, from a shell with the environment active:
#
#   source ~/.bashrc; conda activate torch2.2
#   sbatch --job-name=vit_set1 submit_pack.sbatch "vit 1" "vit_abs 1" "vit_tf 1"
#
# Each run logs to slurm_<job name>_<job id>_<arm>_ms<seed>.log and resumes from its save dir's
# checkpoint when resubmitted. The job fails if any run fails. NUM_WORKERS (default 3) data
# workers per run; one data worker makes ~210 sequences/s, a patch-core run uses ~250/s.
# MPS=1 starts a CUDA MPS daemon for the job, so that the runs' kernels execute concurrently
# instead of time-sliced (measured on an A100 for three graphed patch-core runs: 145-162 ms per
# step each, against 52-78 ms alone). EXTRA_ARGS is passed to every run (e.g. --cuda_graph).

#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_%x_%j.log

echo ">>> job $SLURM_JOB_ID on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo ">>> python $(which python)  runs: $*"
if [ -n "$RUN_TESTS" ]; then
  python -m pytest -q tests || { echo ">>> tests failed"; exit 1; }
fi
export NUM_WORKERS=${NUM_WORKERS:-3}
if [ -n "$MPS" ]; then
  export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_pipe_$SLURM_JOB_ID CUDA_MPS_LOG_DIRECTORY=/tmp/mps_log_$SLURM_JOB_ID
  mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
  nvidia-cuda-mps-control -d || { echo ">>> could not start MPS"; exit 1; }
  echo ">>> CUDA MPS daemon started"
fi
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader -l 60 \
  > "slurm_${SLURM_JOB_NAME}_${SLURM_JOB_ID}_gpu.csv" &
SMI=$!
pids=()
names=()
for spec in "$@"; do
  read -r arm seed <<< "$spec"
  log="slurm_${SLURM_JOB_NAME}_${SLURM_JOB_ID}_${arm}${TAG}_ms${seed}.log"
  bash run_mm.sh "$arm" "$seed" > "$log" 2>&1 &
  pids+=($!)
  names+=("${arm}${TAG}_ms${seed}")
done
status=0
for i in "${!pids[@]}"; do
  wait "${pids[$i]}"
  s=$?
  echo ">>> ${names[$i]} exit status $s"
  [ $s -ne 0 ] && status=1
done
kill $SMI 2>/dev/null
[ -n "$MPS" ] && echo quit | nvidia-cuda-mps-control
exit $status
