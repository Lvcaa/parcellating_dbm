#!/usr/bin/env bash
# Run NBS for the clinical group comparisons, one MATLAB session per comparison.
#
#   ./run_group_contrasts.sh [--thresholds 3.1,3.5] [--perms 500]
#       [--mean-centered true|false] [--strict] [--comparisons 1,2,3]
#       [--directions 1,-1] [--data-root DIR]
#
# Comparisons: 1 demented vs cdr0_stable, 2 demented vs mci, 3 demented vs progressor,
#              4 mci vs cdr0_stable,      5 progressor vs cdr0_stable.
# Directions: 1 tests (first group > second) similarity, -1 the opposite.
# --data-root holds sim_500/, sim_500_centered/ and the two clinical_groups JSON files.
set -euo pipefail
umask 077   # temporary files hold subject data and /tmp is shared

thresholds=3.1
perms=500
centered=false
groups=clinical_groups
comparisons=1,2,3
directions=1,-1
data_root=$HOME/nbs_run
command="$0 $*"   # kept before the options are consumed, for the manifest

while [ $# -gt 0 ]; do
  case $1 in
    --thresholds)    thresholds=$2; shift 2 ;;
    --perms)         perms=$2; shift 2 ;;
    --mean-centered) centered=$2; shift 2 ;;
    --strict)        groups=clinical_groups_strict; shift ;;
    --comparisons)   comparisons=$2; shift 2 ;;
    --directions)    directions=$2; shift 2 ;;
    --data-root)     data_root=$2; shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

case $centered in
  true)  version=sim_500_centered ;;
  false) version=sim_500 ;;
  *) echo "--mean-centered must be true or false" >&2; exit 1 ;;
esac

case $directions in
  1|-1|1,-1|-1,1) ;;
  *) echo "--directions must be 1, -1 or 1,-1" >&2; exit 1 ;;
esac

script_dir=$(cd "$(dirname "$0")" && pwd)
data_root=$(cd "$data_root" && pwd)
out_dir=$data_root/results/$groups/$version
mkdir -p "$out_dir"

# Tracing: one manifest per session, so parallel sessions never overwrite each other.
nbs_home=$HOME/tools/NBS1.2
[ -f "$nbs_home/NBSrun.m" ] || nbs_home=$HOME/matlab/toolboxes/NBS1.2
manifest=$out_dir/manifest_$(date +%Y%m%d_%H%M%S)_$$.json
now() { TZ=Europe/Rome date +%Y-%m-%dT%H:%M:%S%:z; }
checksum() { sha256sum "$1" | cut -d' ' -f1; }
started=$(now)
write_manifest() {   # $1 = status
  cat > "$manifest" <<EOF
{
  "status": "$1",
  "started": "$started",
  "updated": "$(now)",
  "user": "$(id -un)",
  "machine": "$(hostname)",
  "command": "$command",
  "parameters": {"thresholds": [$thresholds], "perms": $perms, "mean_centered": $centered,
                 "groups": "$groups", "comparisons": [$comparisons], "directions": [$directions]},
  "data_dir": "$data_root/$version",
  "output_dir": "$out_dir",
  "nbs_home": "$nbs_home",
  "nbs_limit_line": "$(grep -m1 '^Limit=' "$nbs_home/NBSrun.m" | tr -d '\r')",
  "sha256": {
    "run_group_contrasts.sh": "$(checksum "$script_dir/run_group_contrasts.sh")",
    "run_nbs_groups.m": "$(checksum "$script_dir/run_nbs_groups.m")",
    "NBSrun.m": "$(checksum "$nbs_home/NBSrun.m")",
    "$groups.json": "$(checksum "$data_root/$groups.json")",
    "subjects.txt": "$(checksum "$data_root/$version/subjects.txt")",
    "design_matrix.txt": "$(checksum "$data_root/$version/design_matrix.txt")"
  }
}
EOF
}

# One private temporary folder per session, removed however the script ends.
tmp_dir=$(mktemp -d /tmp/nbs_XXXXXX)
status=failed   # becomes "finished" only if every comparison succeeds
trap 'rm -rf "$tmp_dir"; write_manifest "$status"' EXIT
write_manifest running

echo "$groups | $version | t = $thresholds | $perms permutations | comparisons $comparisons | directions $directions"
for comparison in ${comparisons//,/ }; do
  log=$out_dir/comparison${comparison}_dir${directions//,/_}_t${thresholds}_${perms}perms.log
  matlab -batch "addpath('$script_dir'); run_nbs_groups('$data_root/$version', \
'$data_root/$groups.json', $comparison, [$thresholds], [$directions], $perms, '$out_dir', '$tmp_dir')" \
    < /dev/null 2>&1 | tee -a "$log"
done
status=finished
echo "Finished. Results in $out_dir"
