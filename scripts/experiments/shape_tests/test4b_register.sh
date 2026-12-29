#!/usr/bin/env bash
# Test 4b: SyN smoothing dose-response (design: docs/experiments/TEMP_shape_tests_decisions.md).
# Whole-head T1w-enhanced -> whole-head MNI152 1 mm, brain masks. Inputs only read (nilab-nexus is read-only).
# Usage: bash test4b_register.sh affine <subject> [threads]
#        bash test4b_register.sh <su> <st> <subject> [threads]     e.g. 3 0 sub-0001
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd)
base=$root/outputs/experiments/shape_tests/test4b
fixed=/home/lucagalli/Data/our-data/MNI152_T1_1mm.nii.gz
fixed_mask=/usr/local/fsl/data/standard/MNI152_T1_1mm_brain_mask_dil.nii.gz
nexus=/nilab-nexus/datasets/OASIS/data/outputs

if [ "$1" = affine ]; then
  subject=$2; threads=${3:-4}
  out=$base/affine/$subject; mkdir -p "$out"
  [ -f "$out/_aff0GenericAffine.mat" ] && exit 0
  export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=$threads
  moving=$nexus/$subject/ses-V01/anat/${subject}_ses-V01_T1w-enhanced.nii.gz
  ImageMath 3 "$out/moving_mask.nii.gz" MD "$nexus/$subject/ses-V01/anat/${subject}_ses-V01_T1w-brainmask.nii.gz" 2
  antsRegistration -d 3 --float 0 -o "$out/_aff" -r "[$fixed,$moving,1]" -w [0.005,0.995] -u 0 -z 1 \
    -x "[$fixed_mask,$out/moving_mask.nii.gz]" \
    -t Rigid[0.1] -m "MI[$fixed,$moving,1,32,Regular,0.25]" -c [1000x500x250x100,1e-6,10] -f 8x4x2x1 -s 3x2x1x0vox \
    -t Affine[0.1] -m "MI[$fixed,$moving,1,32,Regular,0.25]" -c [1000x500x250x100,1e-6,10] -f 8x4x2x1 -s 3x2x1x0vox \
    > "$out/log.txt" 2>&1
  exit 0
fi

su=$1; st=$2; subject=$3; threads=${4:-4}
aff=$base/affine/$subject
out=$base/su${su}_st${st}/$subject; mkdir -p "$out"
[ -f "$out/_SyN1Warp.nii.gz" ] && exit 0
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=$threads
moving=$nexus/$subject/ses-V01/anat/${subject}_ses-V01_T1w-enhanced.nii.gz
antsRegistration -d 3 --float 0 -o "[$out/_SyN,$out/_SyNWarped.nii.gz]" -r "$aff/_aff0GenericAffine.mat" \
  -w [0.005,0.995] -u 0 -z 1 -x "[$fixed_mask,$aff/moving_mask.nii.gz]" \
  -t "SyN[0.1,$su,$st]" -m "CC[$fixed,$moving,1,4]" -c [100x70x50x20,1e-6,10] -f 8x4x2x1 -s 3x2x1x0vox \
  > "$out/log.txt" 2>&1
