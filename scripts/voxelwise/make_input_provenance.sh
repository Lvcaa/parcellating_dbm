#!/bin/bash
# Write INPUT_PROVENANCE.txt + provenance/ (script copies, validation log) for the voxel-wise bundle.
# Usage: bash make_input_provenance.sh
set -euo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd)
V=$R/outputs/voxelwise
S=$R/scripts/voxelwise
P=$V/provenance
COMPARISONS="demented_vs_cdr0_stable mci_vs_cdr0_stable progressor_vs_cdr0_stable demented_vs_mci demented_vs_progressor"
mkdir -p "$P"

# Copies of every script that built or checked the inputs (they are not all committed to git)
cp $S/build_compact_inputs.sh $S/validate_inputs.py $S/make_input_provenance.sh "$P/"
cp $R/scripts/nbs/export_nbs_design.py $R/scripts/graph_building/prepare_nbs_inputs.py "$P/"

# Re-run the validation and keep its full output
python $S/validate_inputs.py > "$P/validation_output.txt" 2>&1
grep -q "ALL CHECKS PASSED" "$P/validation_output.txt" || { echo "validation failed"; exit 1; }

{
echo "VOXEL-WISE TFCE INPUTS - PROVENANCE"
echo "written:        $(date --iso-8601=seconds)"
echo "built by:       $(whoami) on $(hostname -f)  ($(uname -sr), $(lscpu | sed -n 's/^Model name: *//p'))"
echo "repository:     $R"
echo "git commit:     $(git -C $R rev-parse HEAD)  (uncommitted changes: $(git -C $R status --porcelain | wc -l) paths; scripts copied to provenance/)"
echo "ANTs:           $(antsRegistration --version | head -1)  (CreateJacobianDeterminantImage 3 <warp> <out> 1 0)"
echo "FSL (build):    $(cat $FSLDIR/etc/fslversion)  ($FSLDIR)"
echo "python:         $(python --version 2>&1); nibabel $(python -c 'import nibabel; print(nibabel.__version__)')"
echo "warps:          $HOME/Data/our-data/subjects-reg/<sub>/Reg_/_SyN1Warp.nii.gz"
echo "crop box:       fslroi 18 144 19 181 5 148 (MNI152 1 mm 182x218x182 -> 144x181x148)"
echo "mask:           atlas_FSL.nii.gz > 0, cropped; 4D = float32, zero outside mask"
echo "validation:     ALL CHECKS PASSED (provenance/validation_output.txt)"
echo
echo "== Source files (md5) =="
(cd $R && md5sum data/database_finale_verified.csv data/clinical_groups.json data/scan_match.csv \
    atlas_FSL.nii.gz outputs/nbs/sim_500/design_matrix.txt outputs/nbs/sim_500/subjects.txt \
    $(for c in $COMPARISONS; do echo outputs/nbs/results/clinical_groups/sim_500/${c}_dir+1_t3.1_500perms.mat; done))
echo
echo "== Scripts (md5, copies in provenance/) =="
(cd $P && md5sum *.sh *.py)
echo
echo "== Bundle files (md5, same as checksums.md5) =="
cat $V/checksums.md5
echo
echo "== Comparisons =="
for c in $COMPARISONS; do
    echo "$c: $(wc -l < $V/$c/${c}_subjects.txt) subjects; columns: $(head -1 $V/$c/${c}_design.txt | sed 's/^# //')"
done
echo "contrasts: c1 = first group > second (more volume), c2 = first group < second (less volume)"
} > "$V/INPUT_PROVENANCE.txt"
echo "wrote $V/INPUT_PROVENANCE.txt"
