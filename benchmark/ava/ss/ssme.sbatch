#!/bin/bash
#SBATCH --account=aip-karans
#SBATCH --partition=gpubase_l40s_b1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --exclude=kn036,kn153
#SBATCH --output=/scratch/niwri/alltracker_prod/wrapexp/ss/logs/%x_%j.log
set +u; source /etc/profile; set -u
export OMP_NUM_THREADS=2
cd /scratch/niwri/alltracker_prod/wrapexp/ss; /home/niwri/envs/faceview_venv/bin/python ssme_eval.py "$@"
