#!/bin/bash
# Run FSL randomise TFCE for every comparison x contrast in parallel, with full provenance logs.
# Run from the bundle folder (the one holding checksums.md5).
#   DRY_RUN=1 bash run_tfce.sh     -> write provenance + commands only, no randomise
#   bash run_tfce.sh               -> real run (start it with: setsid nohup bash run_tfce.sh > logs/launcher.out 2>&1 &)
# Settings via environment: NPERM (default 1000), SEED (default 1), FSLDIR (default /opt/fsl-6.0.4)
set -euo pipefail
NPERM=${NPERM:-1000}; SEED=${SEED:-1}; DRY_RUN=${DRY_RUN:-0}
export FSLDIR=${FSLDIR:-/opt/fsl-6.0.4}
. "$FSLDIR/etc/fslconf/fsl.sh"; export PATH=$FSLDIR/bin:$PATH
COMPARISONS="demented_vs_cdr0_stable mci_vs_cdr0_stable progressor_vs_cdr0_stable demented_vs_mci demented_vs_progressor"
B=$(pwd); L=$B/logs; O=$B/results
[ -f "$B/checksums.md5" ] || { echo "run from the bundle folder"; exit 1; }
if [ "$DRY_RUN" = 0 ] && [ -n "$(ls -A "$O" 2>/dev/null)" ]; then echo "results/ not empty: refusing to overwrite"; exit 1; fi
mkdir -p "$L/jobs" "$O"

# 1. Inputs must be byte-identical to what was validated
md5sum -c checksums.md5 > "$L/input_checksums_verified.txt" 2>&1 \
    || { echo "INPUT CHECKSUM MISMATCH, see logs/input_checksums_verified.txt"; exit 1; }

command_for() {   # $1 comparison, $2 contrast number
    echo "randomise -i $1/logjac4d_f32 -o results/${1}_c$2 -d $1/design.mat -t $1/design.con" \
         "-m mask -T -n $NPERM --seed=$SEED --skipTo=$2"
}

# 2. Run-level provenance
{
echo "VOXEL-WISE TFCE RUN - PROVENANCE"
echo "mode:           $([ "$DRY_RUN" = 1 ] && echo 'DRY RUN (no randomise executed)' || echo 'REAL RUN')"
echo "started:        $(date --iso-8601=seconds)"
echo "user:           $(whoami)"
echo "host:           $(hostname -f)  ($(uname -sr))"
echo "cpu:            $(lscpu | sed -n 's/^Model name: *//p'), $(nproc) cores; RAM $(free -g | awk '/Mem:/{print $2" GB total, "$7" GB available"}')"
echo "load at start:  $(cut -d' ' -f1-3 /proc/loadavg)"
echo "folder:         $B"
echo "FSL:            $(cat $FSLDIR/etc/fslversion)  ($FSLDIR)"
echo "randomise:      $(command -v randomise)  md5 $(md5sum "$(command -v randomise)" | cut -d' ' -f1)"
echo "launcher:       run_tfce.sh  md5 $(md5sum "$B/run_tfce.sh" | cut -d' ' -f1)"
echo "settings:       NPERM=$NPERM SEED=$SEED, TFCE 3D defaults (H=2 E=0.5 C=26), no -D, no smoothing, nice 10"
echo "mask:           mask.nii.gz  md5 $(md5sum mask.nii.gz | cut -d' ' -f1)  ($(fslstats mask -V | cut -d' ' -f1) voxels)"
echo "atlas:          atlas_FSL.nii.gz  md5 $(md5sum atlas_FSL.nii.gz | cut -d' ' -f1)  (full grid, for summaries)"
echo "inputs:         all $(grep -c ': OK' "$L/input_checksums_verified.txt") files in checksums.md5 verified OK (logs/input_checksums_verified.txt)"
echo "input origin:   see INPUT_PROVENANCE.txt  md5 $(md5sum INPUT_PROVENANCE.txt | cut -d' ' -f1)"
echo
echo "== Jobs =="
for c in $COMPARISONS; do for k in 1 2; do echo "${c}_c$k: nice -n 10 $(command_for $c $k)"; done; done
} > "$L/RUN_PROVENANCE.txt"
cat "$L/RUN_PROVENANCE.txt"
[ "$DRY_RUN" = 1 ] && exit 0

# 3. One background job per comparison x contrast, each with its own log
run_job() {   # $1 comparison, $2 contrast number
    local log=$L/jobs/${1}_c$2.log cmd; cmd=$(command_for $1 $2)
    { echo "job:      ${1}_c$2"; echo "user:     $(whoami)@$(hostname -f)"
      echo "command:  nice -n 10 $cmd"; echo "start:    $(date --iso-8601=seconds)"; echo; } > "$log"
    set +e
    /usr/bin/time -v -o "$log.time" nice -n 10 $cmd >> "$log" 2>&1
    local status=$?
    set -e
    { echo; echo "end:      $(date --iso-8601=seconds)"; echo "exit:     $status"; cat "$log.time"; } >> "$log"
    rm -f "$log.time"
    return $status
}
pids=()
for c in $COMPARISONS; do for k in 1 2; do run_job $c $k & pids+=($!); done; done
failed=0; for p in "${pids[@]}"; do wait "$p" || failed=$((failed + 1)); done

# 4. Summary + output checksums
{
echo "finished:       $(date --iso-8601=seconds)"
echo "failed jobs:    $failed of ${#pids[@]}"
for f in "$L"/jobs/*.log; do
    printf '%-34s exit %-3s wall %-12s peak %s KB\n' "$(basename "$f" .log)" \
        "$(sed -n 's/^exit: *//p' "$f")" \
        "$(sed -n 's/.*Elapsed (wall clock) time (h:mm:ss or m:ss): //p' "$f")" \
        "$(sed -n 's/.*Maximum resident set size (kbytes): //p' "$f")"
done
} > "$L/RUN_SUMMARY.txt"
(cd "$B" && md5sum results/*) > "$L/output_checksums.md5"
cat "$L/RUN_SUMMARY.txt"
