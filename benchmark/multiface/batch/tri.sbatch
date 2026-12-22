#!/bin/bash
#SBATCH --account=aip-karans
#SBATCH --partition=gpubase_l40s_b1
#SBATCH --gres=gpu:1
#SBATCH --exclude=kn036,kn153,kn161,kn101,kn148,kn026,kn070
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/niwri/multiface_x/logs/tri_%x_%j.log
set +u; source /etc/profile; set -u
cd /scratch/niwri/multiface_x/mfx; NPROC=6 /home/niwri/envs/faceview_venv/bin/python -I tri_x.py "$1" /scratch/niwri/multiface_ava_x 2>&1 | grep -v "^NOTE"
