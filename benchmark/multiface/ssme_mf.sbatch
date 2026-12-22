#!/bin/bash
#SBATCH --account=aip-karans
#SBATCH --partition=gpubase_l40s_b1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --exclude=kn036,kn153,kn161,kn101,kn148,kn026
#SBATCH --output=/scratch/niwri/multiface_run_x/logs/ssme_%x_%j.log
set +u; source /etc/profile; set -u
cd /scratch/niwri/multiface_run_x/eval; export MF_VARIANT=${MF_VARIANT:-prod}; /home/niwri/envs/faceview_venv/bin/python -I mf_ssme.py "$@"
