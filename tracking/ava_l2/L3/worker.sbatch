#!/bin/bash
#SBATCH --partition=gpubase_l40s_b1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --exclude=kn036,kn153
#SBATCH --output=/scratch/niwri/alltracker_prod/L3/logs/%x_%j.log
set +u; source /etc/profile; set -u
export OMP_NUM_THREADS=2 PATH=/cvmfs/soft.computecanada.ca/gentoo/2020/usr/bin:$PATH
exec /home/niwri/envs/faceview_venv/bin/python /scratch/niwri/alltracker_prod/L3/l3_worker.py --budget-min 172 "$@"
