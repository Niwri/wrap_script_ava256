#!/bin/bash
#SBATCH --account=aip-karans
#SBATCH --partition=gpubase_l40s_b1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --exclude=kn036,kn153,kn161,kn101,kn148,kn026
#SBATCH --output=/scratch/niwri/multiface_run_x/alltracker/logs/%x_%j.log
# AllTracker pipeline (prep -> AllTracker per camera group -> triangulated pack) on one converted Multiface capture. Own roots only.
set +u; source /etc/profile; set -u
export AVA256_AUTO_DOWNLOAD=0 MF_PLAN=${MF_PLAN:-all}; [ -n "$MF_AT_RUN" ] && export MF_AT_RUN
cd /scratch/niwri/multiface_run_x/alltracker
/home/niwri/envs/faceview_venv/bin/python mf_at_worker.py --only "$1" --budget-min 170
