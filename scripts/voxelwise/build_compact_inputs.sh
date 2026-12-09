#!/bin/bash
# Step 1: design files + compact 4D log-Jacobians for every NBS comparison.
# Compact = float32, zero outside the atlas mask, gzip (~4 MB per subject).
# Usage: bash build_compact_inputs.sh
set -euo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd)
WARPS=$HOME/Data/our-data/subjects-reg
V=$R/outputs/voxelwise
LJ=$V/logjac                 # cropped float64 log-Jacobians (cache)
CJ=$V/logjac_compact         # masked float32 copies
COMPARISONS="demented_vs_cdr0_stable mci_vs_cdr0_stable progressor_vs_cdr0_stable demented_vs_mci demented_vs_progressor"
mkdir -p "$LJ" "$CJ"
read x0 xs y0 ys z0 zs _ _ <<< "$(fslstats $R/atlas_FSL.nii.gz -w)"

# Mask in the cropped grid (shared by all comparisons)
fslmaths $R/atlas_FSL.nii.gz -bin "$V/mask_full" -odt char
fslroi "$V/mask_full" "$V/mask" $x0 $xs $y0 $ys $z0 $zs

# 1. Design + subject order exactly as stored in each NBS result
for cmp in $COMPARISONS; do
    O=$V/$cmp; mkdir -p "$O"
    python $R/scripts/nbs/export_nbs_design.py \
        $R/outputs/nbs/results/clinical_groups/sim_500/${cmp}_dir+1_t3.1_500perms.mat \
        $R/outputs/nbs/sim_500 $R/data/clinical_groups.json "$O"
    grep -v '^#' "$O/${cmp}_design.txt" > "$O/design.txt"
    python -c "
import numpy as np; k=np.loadtxt('$O/design.txt').shape[1]
c=np.zeros((2,k)); c[0,1]=1; c[1,1]=-1; np.savetxt('$O/contrasts.txt',c,fmt='%g')"
    Text2Vest "$O/design.txt" "$O/design.mat"
    Text2Vest "$O/contrasts.txt" "$O/design.con"
done

# 2. Log-Jacobians (same ANTs call as extract_parcel_values.py), then compact copies
make_one() {
    if [ ! -f "$LJ/$1.nii.gz" ]; then
        tmp=$(mktemp -d)
        ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1 CreateJacobianDeterminantImage 3 \
            "$WARPS/$1/Reg_/_SyN1Warp.nii.gz" "$tmp/lj.nii.gz" 1 0 > /dev/null
        fslroi "$tmp/lj.nii.gz" "$LJ/$1.nii.gz" $x0 $xs $y0 $ys $z0 $zs
        rm -r "$tmp"
    fi
    [ -f "$CJ/$1.nii.gz" ] || fslmaths "$LJ/$1" -mas "$V/mask" "$CJ/$1" -odt float
}
export -f make_one; export WARPS LJ CJ V x0 xs y0 ys z0 zs
for cmp in $COMPARISONS; do cat "$V/$cmp/${cmp}_subjects.txt"; done | sort -u > "$V/all_subjects.txt"
echo "jacobians for $(wc -l < "$V/all_subjects.txt") subjects, start $(date +%T)"
xargs -P 16 -I{} bash -c 'make_one {}' < "$V/all_subjects.txt"

# 3. One compressed 4D per comparison, volumes in design row order
for cmp in $COMPARISONS; do
    echo "merge $cmp $(date +%T)"
    fslmerge -t "$V/$cmp/logjac4d_f32.nii.gz" $(sed "s#.*#$CJ/&.nii.gz#" "$V/$cmp/${cmp}_subjects.txt")
done
echo "done $(date +%T)"
