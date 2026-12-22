#!/bin/bash
#SBATCH --account=aip-karans
#SBATCH --partition=gpubase_l40s_b1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --exclude=kn036,kn153,kn161,kn101,kn148,kn026
#SBATCH --output=/scratch/niwri/multiface_run_x/logs/prop_%x_%j.log
# Production propagation (RAFT + CoTracker3, unchanged code copy, flags off) on a converted Multiface capture. Usage: sbatch --job-name=<cap> prop.sbatch <cap>
set +u; source /etc/profile; set -u
module load cuda/12.6 2>/dev/null
unset PYTHONPATH
cd /scratch/niwri/multiface_run_x/code_prod
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 3)" 2>/dev/null || /home/niwri/envs/faceview_venv/bin/python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 3)" || { echo "NO CUDA on $(hostname)"; exit 3; }
cap="$1"; shift; ./run_neutral_propagation.sh "$cap" "$@"
