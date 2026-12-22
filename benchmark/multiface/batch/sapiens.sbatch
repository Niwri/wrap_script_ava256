#!/bin/bash
#SBATCH --account=aip-karans
#SBATCH --partition=gpubase_l40s_b1
#SBATCH --gres=gpu:1
#SBATCH --exclude=kn036,kn153,kn161,kn101,kn148,kn026,kn070
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --output=/scratch/niwri/multiface_x/logs/sap_%x_%j.log
set +u; source /etc/profile; set -u
module load cuda/12.6 2>/dev/null; unset PYTHONPATH
cd /scratch/niwri/multiface_x/mfx; /home/niwri/envs/faceview_sapiens_venv/bin/python sapiens_x.py "$1"
