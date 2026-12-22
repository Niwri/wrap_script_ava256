#!/bin/bash
#SBATCH --partition=gpubase_l40s_b1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --exclude=kn036,kn153
#SBATCH --output=/scratch/niwri/alltracker_prod/logs/%x_%j.log
# AllTracker point propagation of ONE Ava-256 capture (production selection: all cameras_attempted cameras, stride-10 frames, all segments),
# triangulated into a separate landmark root (never the production one).  usage: sbatch -J NAME run_capture.sbatch CAPTURE
set +u; source /etc/profile; set -u
CAP="$1"; R=/scratch/niwri/alltracker_prod; OUT=/scratch/niwri/landmarks_ava-256_alltracker; PY=/home/niwri/envs/faceview_venv/bin/python
export OMP_NUM_THREADS=2 TRACK_DATA=$R/data PATH=/cvmfs/soft.computecanada.ca/gentoo/2020/usr/bin:$PATH
[ -e $R/STOP ] && { echo "STOP file present, skipping $CAP"; echo '{"capture":"'$CAP'","state":"skipped_stop"}' > $R/status/$CAP.json; exit 0; }
AVAIL=$(df -BG --output=avail /scratch/niwri | tail -1 | tr -dc 0-9)
[ "$AVAIL" -lt 8 ] && { echo "only ${AVAIL}G free on /scratch/niwri, skipping $CAP"; echo '{"capture":"'$CAP'","state":"skipped_disk","avail_gb":'$AVAIL'}' > $R/status/$CAP.json; exit 1; }
[ -s $OUT/$CAP/landmarks.jsonl ] && [ -e $R/status/$CAP.json ] && grep -q '"state": "done"' $R/status/$CAP.json && { echo "$CAP already done"; exit 0; }
IMG=/scratch/niwri/ava-256/$CAP/decoder/image; mkdir -p $IMG; ls $IMG/*.zip 2>/dev/null | sort > $R/data/$CAP.zips_before
cleanup() { [ -e $R/data/$CAP.zips_before ] || return 0; for z in $IMG/*.zip; do [ -e "$z" ] && { grep -qx "$z" $R/data/$CAP.zips_before || rm -f "$z"; }; done; rm -f $R/data/$CAP.zips_before; }
trap cleanup EXIT   # failed runs also delete the zips they downloaded
T0=$(date +%s); cd /scratch/niwri/tracker_eval
$PY prep_prod.py $CAP || { echo '{"capture":"'$CAP'","state":"failed_prep"}' > $R/status/$CAP.json; exit 1; }
T1=$(date +%s)
$PY track.py $CAP alltracker || { echo '{"capture":"'$CAP'","state":"failed_track"}' > $R/status/$CAP.json; exit 1; }
T2=$(date +%s)
$PY /scratch/niwri/review_renders/scripts/build_tracker_pack.py $CAP alltracker $OUT --compare-pack || { echo '{"capture":"'$CAP'","state":"failed_pack"}' > $R/status/$CAP.json; exit 1; }
T3=$(date +%s)
# delete only the camera zips this run downloaded (re-downloadable; zips that were already on disk are kept)
NEW=0; for z in $IMG/*.zip; do grep -qx "$z" $R/data/$CAP.zips_before || { rm -f "$z"; NEW=$((NEW+1)); }; done
rm -f $R/data/$CAP.zips_before
echo "{\"capture\": \"$CAP\", \"state\": \"done\", \"prep_s\": $((T1-T0)), \"track_s\": $((T2-T1)), \"pack_s\": $((T3-T2)), \"total_s\": $((T3-T0)), \"zips_removed\": $NEW, \"job\": \"$SLURM_JOB_ID\", \"gpu_node\": \"$SLURMD_NODENAME\"}" > $R/status/$CAP.json
echo "done $CAP total $((T3-T0))s (track $((T2-T1))s), removed $NEW downloaded zips"
