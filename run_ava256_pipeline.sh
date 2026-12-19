#!/usr/bin/env bash
# Runs Ava-256 propagation and wrapping side by side, each polling forever:
#
#   propagation  run_neutral_propagation_batch.sh --poll --require-ear-label
#                Every capture at "unlabeled" whose ears are labeled in FaceView (Both ears /
#                One ear / Never ear) is propagated -- downloading the cameras it needs -- and
#                moved to "unreviewed".
#   wrapping     run_wrapping_batch.sh --poll
#                Every "unreviewed" capture is wrapped, rendered (line render overlay, landmark
#                error, wrapped mesh), moved to "unconfirmed", and its camera zips deleted.
#
# Running both at once keeps each capture's camera zips on disk only between its propagation
# and its wrap. Paths come from .env (load_env.sh); a variable set in the shell wins.
#
# Usage:
#   ./run_ava256_pipeline.sh [--gpu-ids 0 1 2 3] [--parallel N]
#       [--propagation-parallel N] [--propagation-gpu-ids ...]
#       [--wrapping-parallel N] [--wrapping-gpu-ids ...]
#       [--log-dir DIR] [--prop-args "..."] [--wrap-args "..."]
#
#   --gpu-ids / --parallel      used by both stages (ids as "0 1 2" or "0,1,2")
#   --propagation-parallel N    captures propagated at once (run_neutral_propagation_batch.sh;
#                               short form --prop-parallel); overrides --parallel
#   --wrapping-parallel N       captures wrapped at once (run_wrapping_batch.sh / run_pipeline_batch.py;
#                               short form --wrap-parallel); overrides --parallel
#   --propagation-gpu-ids / --wrapping-gpu-ids  per-stage GPUs (--prop-gpu-ids / --wrap-gpu-ids)
#   --only propagation|wrapping run just that stage (wrapping needs no GPU: run it in CPU-only jobs,
#                               any number at once -- a per-capture lock keeps them off the same capture)
#   --wrap-max-threads N        threads per WrapCmd wrap (default WRAP_MAX_THREADS in .env, 2)
#   --prop-args / --wrap-args   extra flags for run_neutral_skin_propagation_batch.py /
#                               run_pipeline_batch.py, e.g. --prop-args "--segments EXP_jaw001"
#
# Stops both stages on Ctrl-C / SIGTERM (e.g. scancel), or when either stage exits.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/load_env.sh"

usage() { sed -n '2,33p' "$0" | sed 's/^# \{0,1\}//' >&2; }

# Reads GPU ids ("0 1 2" or "0,1,2") following a flag; sets _IDS and _SHIFT.
read_ids() {
    _IDS=""; _SHIFT=1
    shift
    while [ $# -gt 0 ] && [[ "$1" =~ ^[0-9]+(,[0-9]+)*$ ]]; do
        _IDS="${_IDS:+$_IDS }${1//,/ }"
        _SHIFT=$((_SHIFT + 1))
        shift
    done
    [ -n "$_IDS" ] || { echo "expected GPU ids, e.g. 0 1 2 or 0,1,2" >&2; exit 1; }
}

ONLY=""; GPU_IDS_BOTH=""; PARALLEL_BOTH=1
PROP_GPU_IDS=""; PROP_PARALLEL=""; WRAP_GPU_IDS=""; WRAP_PARALLEL=""
LOG_DIR="${AVA256_PIPELINE_LOG_DIR:-/scratch/niwri/ava256_pipeline_logs}"
PROP_ARGS=""; WRAP_ARGS=""
while [ $# -gt 0 ]; do
    case "$1" in
        --gpu-ids)      read_ids "$@"; GPU_IDS_BOTH="$_IDS"; shift "$_SHIFT" ;;
        --prop-gpu-ids|--propagation-gpu-ids) read_ids "$@"; PROP_GPU_IDS="$_IDS"; shift "$_SHIFT" ;;
        --wrap-gpu-ids|--wrapping-gpu-ids)    read_ids "$@"; WRAP_GPU_IDS="$_IDS"; shift "$_SHIFT" ;;
        --parallel)                           PARALLEL_BOTH="$2"; shift 2 ;;
        --prop-parallel|--propagation-parallel) PROP_PARALLEL="$2"; shift 2 ;;
        --wrap-parallel|--wrapping-parallel)    WRAP_PARALLEL="$2"; shift 2 ;;
        --only)      ONLY="$2"; [[ "$ONLY" == propagation || "$ONLY" == wrapping ]] || { echo "--only expects propagation or wrapping" >&2; exit 1; }; shift 2 ;;
        --wrap-max-threads) export WRAP_MAX_THREADS="$2"; shift 2 ;;
        --log-dir)   LOG_DIR="$2"; shift 2 ;;
        --prop-args) PROP_ARGS="$2"; shift 2 ;;
        --wrap-args) WRAP_ARGS="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown argument: $1" >&2; usage; exit 1 ;;
    esac
done
PROP_GPU_IDS="${PROP_GPU_IDS:-$GPU_IDS_BOTH}"; WRAP_GPU_IDS="${WRAP_GPU_IDS:-$GPU_IDS_BOTH}"
PROP_PARALLEL="${PROP_PARALLEL:-$PARALLEL_BOTH}"; WRAP_PARALLEL="${WRAP_PARALLEL:-$PARALLEL_BOTH}"
mkdir -p "$LOG_DIR/propagation" "$LOG_DIR/wrapping"

echo "propagation: parallel=$PROP_PARALLEL gpus=[${PROP_GPU_IDS:-default}] | wrapping: parallel=$WRAP_PARALLEL gpus=[${WRAP_GPU_IDS:-default}]"
echo "data=$AVA256_DATA_ROOT landmarks=$AVA256_LANDMARK_ROOT output=$AVA256_OUTPUT_ROOT tracker=$LABEL_TRACKER_PATH"
echo "per-capture logs: $LOG_DIR/{propagation,wrapping}/"

# Each stage in its own process group (setsid), so stopping it also stops the per-capture
# subprocesses its batch script started.
PROP_PID=""; WRAP_PID=""
if [ "$ONLY" != wrapping ]; then
    # shellcheck disable=SC2086
    PARALLEL="$PROP_PARALLEL" GPU_IDS="$PROP_GPU_IDS" setsid "$SCRIPT_DIR/run_neutral_propagation_batch.sh" \
        --poll --require-ear-label --log-dir "$LOG_DIR/propagation" $PROP_ARGS \
        > >(sed -u 's/^/[propagation] /') 2>&1 &
    PROP_PID=$!
fi
if [ "$ONLY" != propagation ]; then
    # shellcheck disable=SC2086
    PARALLEL="$WRAP_PARALLEL" GPU_IDS="$WRAP_GPU_IDS" setsid "$SCRIPT_DIR/run_wrapping_batch.sh" \
        --poll --log-dir "$LOG_DIR/wrapping" $WRAP_ARGS \
        > >(sed -u 's/^/[wrapping] /') 2>&1 &
    WRAP_PID=$!
fi
echo "WrapCmd threads per wrap: ${WRAP_MAX_THREADS:-uncapped}"

stop_all() {
    trap - INT TERM
    echo "Stopping propagation (pgid ${PROP_PID:--}) and wrapping (pgid ${WRAP_PID:--})..."
    for pid in $PROP_PID $WRAP_PID; do kill -TERM -- "-$pid" 2>/dev/null; done
    wait $PROP_PID $WRAP_PID 2>/dev/null
}
trap 'stop_all; exit 130' INT TERM

# Both poll forever; if either exits, stop the other too.
wait -n -p EXITED $PROP_PID $WRAP_PID
STATUS=$?
[ "${EXITED:-}" = "$PROP_PID" ] && NAME=propagation || NAME=wrapping
echo "$NAME stage exited with status $STATUS"
stop_all
exit "$STATUS"
