#!/bin/bash
#SBATCH --job-name=at_wrap
#SBATCH --account=aip-karans
#SBATCH --partition=gpubase_l40s_b1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --exclude=kn036,kn153,kn161,kn101,kn148,kn026,kn070
#SBATCH --output=/scratch/niwri/multiface_run_x/alltracker/logs/wrap_%A_%a.log
# Per-frame wrap from the AllTracker packs: isolated code copy (27 extra rows, flags on), own landmark + output roots (neutral wrap linked read-only).
set +u; source /etc/profile; set -u
CHUNK=${CHUNK:-12}; A=${MF_AT_RUN:-/scratch/niwri/multiface_run_x/alltracker}; T=${TASKS:-$A/tasks_wrap_at.tsv}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PIPELINE_LOCK_PER_FRAME=1 AVA256_AUTO_DOWNLOAD=0 AVA256_INNER_LIP=1 AVA256_EXTRA_SKIN=1
export AVA256_DATA_ROOT=/scratch/niwri/multiface_ava_x AVA256_LANDMARK_ROOT=$A/landmarks/ AVA256_OUTPUT_ROOT=$A/output/ LABEL_TRACKER_PATH=/scratch/niwri/multiface_run_x/label_tracker.json
export LINE_RENDERS_ROOT=$A/line_renders POINT_OVERLAY_ROOT=$A/point_overlay MESH_OVERLAY_ROOT=$A/mesh_overlay FRAME_LABEL_PATH=$A/labels AVA256_PIPELINE_LOG_DIR=$A/pipeline_logs
cd /scratch/niwri/alltracker_prod/wrapexp/code
for k in $(seq 0 $((CHUNK-1))); do
  N=$((SLURM_ARRAY_TASK_ID*CHUNK+k+1)); L=$(sed -n "${N}p" $T); [ -z "$L" ] && break
  read C FR <<< "$L"
  [ -s $A/output/$C/$FR/wrapped_mesh.obj ] && continue
  ./run_wrapping.sh $C --frame $FR --no-mark-unconfirmed 2>&1 | grep -v "^NOTE: skin vertex\|Fontconfig\|QStandardPaths\|platform independent\|platform dependent\|PYTHONHOME" | tail -3
  echo "$C $FR $([ -s $A/output/$C/$FR/wrapped_mesh.obj ] && echo OK || echo MISSING)"
done
