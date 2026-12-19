#!/bin/bash
# Wrap the Ava-256 frames listed in tasks.tsv on one Trillium CPU node per array task (whole-node jobs; no GPU needed).
#   python3 make_tasks.py --dest /scratch/niwri > /scratch/niwri/ava256_alltracker_tasks.tsv
#   N=$(wc -l < /scratch/niwri/ava256_alltracker_tasks.tsv)
#   sbatch --account=<your-trillium-account> --array=0-9 wrap_trillium.sbatch     # 10 nodes; every array task takes lines NR%10==id (set NARRAY to match)
#SBATCH --job-name=ava_l3_wrap
#SBATCH --nodes=1
#SBATCH --cpus-per-task=192
#SBATCH --time=23:30:00
#SBATCH --output=/scratch/niwri/ava256_alltracker_logs/slurm_%A_%a.out
set -uo pipefail
export DEST="${DEST:-/scratch/niwri}" CODE="${CODE:-/scratch/niwri/wrap_script_ava256}" NARRAY="${NARRAY:-10}"
PAR="${PAR:-90}"      # simultaneous wraps; each uses WRAP_MAX_THREADS=2 (.env) -> ~180 cores
mkdir -p "$DEST/ava256_alltracker_logs"
export WRAP_ONE="$(dirname "$(readlink -f "$0")")/wrap_one.sh"
awk -v n="$NARRAY" -v id="${SLURM_ARRAY_TASK_ID:-0}" '(NR-1)%n==id' "${TASKS:-$DEST/ava256_alltracker_tasks.tsv}" \
  | xargs -P "$PAR" -L1 bash -c '"$WRAP_ONE" "$0" "$1" "$2"'
