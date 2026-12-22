#!/bin/bash
#SBATCH --account=aip-karans
#SBATCH --partition=gpubase_l40s_b1
#SBATCH --gres=gpu:1
#SBATCH --exclude=kn036,kn153,kn161,kn101,kn148,kn026,kn070
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/niwri/multiface_x/logs/eval_%x_%j.log
# SSME (face + FlowFace regions) and CD per region: AllTracker L=2 wraps, and production wraps on the same plan frames; plus point errors.
set +u; source /etc/profile; set -u
cd /scratch/niwri/multiface_run_x/eval; PY="/home/niwri/envs/faceview_venv/bin/python -I"; c="$1"
for reg in "" ff; do
  MF_VARIANT=l2 MF_REGIONS=$reg $PY mf_ssme.py $c 2>&1 | tail -1
  MF_VARIANT=prod MF_ONL2=1 MF_REGIONS=$reg $PY mf_ssme.py $c 2>&1 | tail -1
done
MF_VARIANT=l2 MF_REGIONS=ff $PY mf_cd_regions.py $c 2>&1 | tail -1
MF_VARIANT=prod MF_ONL2=1 MF_REGIONS=ff $PY mf_cd_regions.py $c 2>&1 | tail -1
MF_VARIANT=l2 $PY mf_points.py $c 2>&1 | tail -1
MF_VARIANT=prod MF_ONL2=1 $PY mf_points.py $c 2>&1 | tail -1
echo EVALDONE $c; touch /scratch/niwri/multiface_x/state/eval_$c.done
