#!/usr/bin/env bash
# One-frame check at Trillium BEFORE queueing the batch (login node is fine, ~1 min): compares nothing, just proves WrapCmd + python env + data are all in place.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; export DEST="${DEST:-/scratch/niwri}" CODE="${CODE:-/scratch/niwri/wrap_script_ava256}"
mkdir -p "$DEST/ava256_alltracker_logs"
tasks="$(python3 "$here/make_tasks.py" --dest "$DEST")"; read -r C F N <<< "$(printf "%s\n" "$tasks" | sed -n 1p)"
echo "test wrap: $C $F (neutral $N)"; "$here/wrap_one.sh" "$C" "$F" "$N"
ls -la "$DEST/ava256_alltracker_output/$C/$F/wrapped_mesh.obj" && echo SMOKE TEST OK || { echo "FAILED, see $DEST/ava256_alltracker_logs/"; ls "$DEST/ava256_alltracker_logs" | head; exit 1; }
