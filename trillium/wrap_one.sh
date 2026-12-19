#!/usr/bin/env bash
# wrap_one.sh CAPTURE FRAME NEUTRAL   -- one FLAME wrap (CPU) on Trillium. Needs CODE (checked-out wrap_script_ava256 branch) with its .env from trillium.env.template.
set -uo pipefail
C="$1"; FR="$2"; NF="$3"
: "${CODE:?set CODE to the wrap_script_ava256 checkout}"; : "${DEST:=/scratch/niwri}"
OUT="$DEST/ava256_alltracker_output"
[ -s "$OUT/$C/$FR/wrapped_mesh.obj" ] && exit 0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 AVA256_INNER_LIP=1 AVA256_EXTRA_SKIN=1 PIPELINE_LOCK_PER_FRAME=1
export AVA256_AUTO_DOWNLOAD=0          # compute nodes have no internet: a missing file must fail, not hang
cd "$CODE" && ./run_wrapping.sh "$C" --frame "$FR" --no-mark-unconfirmed --force > "$DEST/ava256_alltracker_logs/$C.$FR.log" 2>&1
if [ -s "$OUT/$C/$FR/wrapped_mesh.obj" ]; then rm -f "$DEST/ava256_alltracker_logs/$C.$FR.log"; else echo "$C $FR $NF" >> "$DEST/ava256_alltracker_logs/FAILED.$SLURM_JOB_ID.txt"; fi
