#!/usr/bin/env bash
# Test 4: register one subject's brain-enhanced T1 to MNI152 1 mm with a named variant (exploratory).
# Inputs are only read; outputs go to outputs/experiments/shape_tests/test4/<variant>/<subject>/.
# Usage: bash test4_register.sh <variant> <subject> [threads]
#   quick_head   antsRegistrationSyNQuick.sh -t s, whole-head template (what the old README describes)
#   quick_brain  same, brain template
#   antspy_syn   ANTsPy type_of_transform='SyN' defaults (MI, SyN[0.2,3,0], 40x20x0, shrink 4x2x1), brain template
#   full_brain   antsRegistrationSyN.sh -t s (CC radius 4, SyN[0.1,3,0], 100x70x50x20: includes full resolution)
#   full_brain_lowreg  as full_brain but SyN[0.1,1,0]: less smoothing of the update field
set -euo pipefail
variant=$1; subject=$2; threads=${3:-4}
root=$(cd "$(dirname "$0")/../../.." && pwd)
moving=/home/lucagalli/Data/our-data/subjects-reg/$subject/${subject}_ses-V01_T1w-brain-enhanced.nii.gz
head=/home/lucagalli/Data/our-data/MNI152_T1_1mm.nii.gz
brain=/usr/local/fsl/data/standard/MNI152_T1_1mm_brain.nii.gz
out=$root/outputs/experiments/shape_tests/test4/$variant/$subject
mkdir -p "$out"
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=$threads
[ -f "$out/_SyN1Warp.nii.gz" ] && exit 0

case $variant in
  quick_head)  antsRegistrationSyNQuick.sh -d 3 -f $head -m $moving -t s -o $out/_SyN -n $threads ;;
  quick_brain) antsRegistrationSyNQuick.sh -d 3 -f $brain -m $moving -t s -o $out/_SyN -n $threads ;;
  full_brain)  antsRegistrationSyN.sh -d 3 -f $brain -m $moving -t s -o $out/_SyN -n $threads ;;
  antspy_syn)
    antsRegistration -d 3 --float 1 -o [$out/_SyN,$out/_SyNWarped.nii.gz] -r [$brain,$moving,1] \
      -m MI[$brain,$moving,1,32,Regular,0.2] -t Affine[0.25] -c 2100x1200x1200x0 -s 3x2x1x0 -f 4x2x2x1 \
      -m MI[$brain,$moving,1,32] -t SyN[0.2,3,0] -c [40x20x0,1e-7,8] -s 2x1x0 -f 4x2x1 -u 0 -z 1 ;;
  full_brain_lowreg)
    antsRegistration -d 3 --float 0 -o [$out/_SyN,$out/_SyNWarped.nii.gz] -r [$brain,$moving,1] \
      -w [0.005,0.995] -u 0 -z 1 \
      -t Rigid[0.1] -m MI[$brain,$moving,1,32,Regular,0.25] -c [1000x500x250x100,1e-6,10] -f 8x4x2x1 -s 3x2x1x0vox \
      -t Affine[0.1] -m MI[$brain,$moving,1,32,Regular,0.25] -c [1000x500x250x100,1e-6,10] -f 8x4x2x1 -s 3x2x1x0vox \
      -t SyN[0.1,1,0] -m CC[$brain,$moving,1,4] -c [100x70x50x20,1e-6,10] -f 8x4x2x1 -s 3x2x1x0vox ;;
  *) echo "unknown variant $variant" >&2; exit 1 ;;
esac > "$out/log.txt" 2>&1
