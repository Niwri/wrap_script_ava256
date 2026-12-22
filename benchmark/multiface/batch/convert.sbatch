#!/bin/bash
#SBATCH --account=aip-karans
#SBATCH --partition=gpubase_l40s_b1
#SBATCH --gres=gpu:1
#SBATCH --exclude=kn036,kn153,kn161,kn101,kn148,kn026,kn070
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/niwri/multiface_x/logs/conv_%x_%j.log
set +u; source /etc/profile; set -u
/home/niwri/envs/faceview_venv/bin/python -I /scratch/niwri/multiface_x/mfx/convert_x.py "$1" 2>&1 | grep -v "^NOTE"
