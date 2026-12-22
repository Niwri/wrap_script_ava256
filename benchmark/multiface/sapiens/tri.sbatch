#!/bin/bash
#SBATCH --account=aip-karans
#SBATCH --partition=gpubase_l40s_b1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --exclude=kn036,kn153,kn161,kn101,kn148,kn026
#SBATCH --output=/scratch/niwri/multiface_run2/sapiens/logs/tri_%x_%j.log
set +u; source /etc/profile; set -u
cd /scratch/niwri/multiface_run2/sapiens; NPROC=6 /home/niwri/envs/faceview_venv/bin/python -I triangulate_kp.py "$1" /scratch/niwri/multiface_ava_sap 2>&1 | grep -v "^NOTE"
