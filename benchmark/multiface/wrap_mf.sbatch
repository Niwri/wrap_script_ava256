#!/bin/bash
#SBATCH --job-name=mf_wrap
#SBATCH --account=aip-karans
#SBATCH --partition=gpubase_l40s_b1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --exclude=kn036,kn153,kn161,kn101,kn148,kn026,kn070
#SBATCH --output=/scratch/niwri/multiface_run_x/logs/wrap_%A_%a.log
# Production per-frame wrap (flags off, unchanged code copy) of the frames in tasks_wrap.tsv, CHUNK lines per array task. Own output root.
set +u; source /etc/profile; set -u
CHUNK=${CHUNK:-12}; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PIPELINE_LOCK_PER_FRAME=1 AVA256_AUTO_DOWNLOAD=0
R=/scratch/niwri/multiface_run_x; cd $R/code_prod
for k in $(seq 0 $((CHUNK-1))); do
  N=$((SLURM_ARRAY_TASK_ID*CHUNK+k+1)); L=$(sed -n "${N}p" ${TASKS:-$R/tasks_wrap.tsv}); [ -z "$L" ] && break
  read C FR <<< "$L"
  [ -s $R/output/$C/$FR/wrapped_mesh.obj ] && continue
  ./run_wrapping.sh $C --frame $FR --no-mark-unconfirmed 2>&1 | grep -v "^NOTE: skin vertex\|Fontconfig\|QStandardPaths\|platform independent\|platform dependent\|PYTHONHOME" | tail -3
  echo "$C $FR $([ -s $R/output/$C/$FR/wrapped_mesh.obj ] && echo OK || echo MISSING)"
done
