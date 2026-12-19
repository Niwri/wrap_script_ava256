#!/usr/bin/env bash
# Killarney -> Trillium transfer of what wrapping Ava-256 with the AllTracker L=2 packs needs. Run at Killarney (it can ssh to Trillium).
#   ./transfer.sh push niwri@trillium.alliancecan.ca [kinds...]        # DRY RUN (nothing is copied)
#   GO=1 ./transfer.sh push niwri@trillium.alliancecan.ca [kinds...]   # really copy
# kinds (default: packs neutral decoder):  packs | neutral | decoder | faceform
#   packs    L=2 landmark packs                       -> $DEST/landmarks_ava-256_alltracker_L3/<cap>/
#   neutral  neutral-frame wrap folders + dynamic_transform_params.npz  -> $DEST/ava256_alltracker_output/<cap>/   (read from production, never written)
#   decoder  calibration, frame list, per-frame head_pose / keypoints_3d / kinematic_tracking for the wrapped frames -> $DEST/ava-256/<cap>/decoder/
#   faceform WrapCmd + license (1.2 GB), only needed if the earlier NeRSemble transfer did not already put them in $DEST/faceform
# Lists are rebuilt from the finished captures every run (make_lists.py), so just re-run it while tracking finishes: rsync sends only new/changed files.
# Env: DEST (default /scratch/niwri on Trillium), SRC_* roots below, RSYNC_OPTS, CAPTURES="A B" to restrict.
set -euo pipefail
PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="${1:?push}"; HOST="${2:?user@host}"; shift 2
[ "$MODE" = push ] || { echo "only push is implemented (Killarney -> Trillium)"; exit 2; }
KINDS="${*:-packs neutral decoder}"
DEST="${DEST:-/scratch/niwri}"
SRC_PACKS="${SRC_PACKS:-/scratch/niwri/landmarks_ava-256_alltracker_L3}"
SRC_OUT="${SRC_OUT:-/scratch/niwri/ava_256_output}"
SRC_DATA="${SRC_DATA:-/scratch/niwri/ava-256}"
FACEFORM_SRC=/datasets/nersemble-data/faceform
PY="${PY:-/home/niwri/envs/faceview_venv/bin/python}"
dst() { if [ "$HOST" = "-" ]; then mkdir -p "$DEST/$1"; echo "$DEST/$1"; else echo "$HOST:$DEST/$1"; fi; }   # HOST "-" = copy into a local $DEST (test)
OPT=(-a --partial --info=progress2 ${RSYNC_OPTS:-})
[ "${GO:-}" = 1 ] || { OPT+=(-n); echo "(DRY RUN -- GO=1 to copy)"; }
MK=("$PY" "$PKG/make_lists.py" --packs "$SRC_PACKS" --out "$SRC_OUT" --data "$SRC_DATA" --lists "$PKG/lists" ${CAPTURES:+--captures $CAPTURES})
"${MK[@]}"
# Per-frame decoder files that Killarney already cleaned up are re-downloaded (internet needed: login node or a Killarney job) into a staging tree.
if [ "${GO:-}" = 1 ] && [[ " $KINDS " == *" decoder "* ]]; then "$PY" "$PKG/fetch_decoder.py" --data "$SRC_DATA"; "${MK[@]}"; fi
[ -s "$PKG/lists/missing.txt" ] && { echo "!! problems listed in $PKG/lists/missing.txt:"; head -5 "$PKG/lists/missing.txt"; }
for k in $KINDS; do
  echo "== $k"
  case $k in
    packs)    rsync "${OPT[@]}" --files-from="$PKG/lists/packs.txt"   "$SRC_PACKS/" "$(dst landmarks_ava-256_alltracker_L3/)";;
    neutral)  rsync "${OPT[@]}" --files-from="$PKG/lists/neutral.txt" "$SRC_OUT/"   "$(dst ava256_alltracker_output/)";;
    decoder)  rsync "${OPT[@]}" --files-from="$PKG/lists/decoder.txt" "$SRC_DATA/"  "$(dst ava-256/)"
              [ -s "$PKG/lists/decoder_stage.txt" ] && rsync "${OPT[@]}" --files-from="$PKG/lists/decoder_stage.txt" "${STAGE:-$PKG/decoder_stage}/" "$(dst ava-256/)";;
    faceform) rsync "${OPT[@]}" "$FACEFORM_SRC/" "$(dst faceform/)";;
    *) echo "unknown kind $k"; exit 2;;
  esac
done
rsync "${OPT[@]}" "$PKG/lists/captures.txt" "$(dst .)/ava256_alltracker_captures.txt" || true
echo "done. At Trillium: sbatch wrap_trillium.sbatch (see README.md)."
