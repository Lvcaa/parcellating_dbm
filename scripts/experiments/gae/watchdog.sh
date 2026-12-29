#!/usr/bin/env bash
# Health check of our GAE pipeline (train, graphs, classify, hubs) every 30 s. Prints a line only when something matters;
# stops OUR jobs (never anyone else's) if the GPU overheats, memory runs out or the loss becomes NaN.
# Exits when no pipeline process has been seen for 2 min (4 checks).
#
# Usage: bash scripts/experiments/gae/watchdog.sh

MAX_TEMP=85          # °C; the RTX 5090 starts throttling around 90
MAX_GPU_MEM=95       # % of GPU memory
MIN_RAM_GB=2         # available system RAM
PATTERN='python[^ ]* (scripts/experiments/[a-z_]*/)?(train|graphs|classify|hubs|residuals|sharp_train|sharp_evaluate|parcel_features|ae_train|ae_evaluate|thresholds|thr_train|thr_evaluate|deviation_covariates|plot_patients|plot_clusters)\.py'
LOGS='outputs/experiments/gae outputs/experiments/gae_sharpened outputs/experiments/attention_ae outputs/experiments/gae_threshold outputs/experiments/gae_threshold_keep10_e500 outputs/experiments/gae_threshold_keep20_e500 outputs/experiments/gae_threshold_keep50_e500 outputs/experiments/gae_threshold_keep50_e500_lat4'

cd "$(dirname "$0")/../../.." || exit 1
missing=0; warned_others=0

stop() {
    echo "STOP: $1. Interrupting our training: $(pgrep -u "$USER" -f "$PATTERN" | tr '\n' ' ')"
    pkill -INT -u "$USER" -f "$PATTERN"; sleep 10; pkill -TERM -u "$USER" -f "$PATTERN"
    exit 1
}

while true; do
    ours=$(pgrep -u "$USER" -f "$PATTERN" | tr '\n' ' ')
    if [ -z "$ours" ]; then
        missing=$((missing + 1))
        if [ $missing -ge 4 ]; then
            log=$(ls -t $(for d in $LOGS; do [ -d $d ] && echo $d/*/train.log; done) 2>/dev/null | head -1)
            echo "DONE: no pipeline process for 2 min. Last log ($log): $(tail -1 "$log")"
            grep -l Traceback $(for d in $LOGS; do echo $d/*.log; done) 2>/dev/null | sed 's/^/ERROR in /'
            exit 0
        fi
    else
        missing=0
        read -r temp mem total < <(nvidia-smi --query-gpu=temperature.gpu,memory.used,memory.total \
                                   --format=csv,noheader,nounits | tr -d ',')
        ram=$(free -g | awk '/^Mem:/ {print $7}')
        log=$(ls -t $(for d in $LOGS; do [ -d $d ] && echo $d/*/train.log; done) 2>/dev/null | head -1)
        [ "$temp" -ge $MAX_TEMP ] && stop "GPU at ${temp} °C"
        [ $((100 * mem / total)) -ge $MAX_GPU_MEM ] && stop "GPU memory ${mem}/${total} MiB"
        [ "$ram" -lt $MIN_RAM_GB ] && stop "only ${ram} GB RAM available"
        grep -qiE 'nan|inf ' "$log" && stop "NaN/inf loss in $log"
        others=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits |
                 awk -F', ' -v ours="$ours" '$2 > 100 && index(" " ours " ", $1) == 0' | wc -l)
        if [ "$others" -gt 0 ] && [ $warned_others -eq 0 ]; then
            echo "NOTE: another user's process is now on the GPU; ours keeps running, decide if we should yield."
            warned_others=1
        fi
    fi
    sleep 30
done
