#!/bin/bash
# Generic single-GPU SLURM job that runs one `sf` command.
#
# Fill in the placeholders (or override them on the command line), then submit from the repository root:
#
#   sbatch --account=<ACCOUNT> --partition=<PARTITION> launch/slurm.sbatch \
#       sf train configs/runs/qwen25vl_7b_compliance_robust.yaml
#
# Everything after the script name is the command to run. Optional environment variables:
#   SF_ENV       a virtualenv / conda prefix to activate (its bin/activate is sourced if present)
#   SF_OFFLINE   1 = no Hub access on the compute node (download models and data beforehand)
#   HF_HOME      where models and processors are cached
#   STEERINGFRAMES_DATA   the data root of `python -m steeringframes.data` (default ./data)
#
# Most runs fit one 40 GB GPU; for a larger one request an 80 GB GPU with --constraint or --gres as your cluster
# names it. Training jobs checkpoint and resume, so a shorter --time can be chained.
#
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=sf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --output=sf_%j.out

set -euo pipefail

if [ "$#" -eq 0 ]; then
    echo "usage: sbatch launch/slurm.sbatch <command ...>   (e.g. sf train configs/runs/<run>.yaml)" >&2
    exit 2
fi

if [ -n "${SF_ENV:-}" ] && [ -f "${SF_ENV}/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "${SF_ENV}/bin/activate"
fi
if [ "${SF_OFFLINE:-0}" = "1" ]; then
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fi
export TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

echo "host $(hostname)  job ${SLURM_JOB_ID:-local}  gpus ${CUDA_VISIBLE_DEVICES:-none}"
echo "command: $*"
srun --ntasks=1 "$@"
