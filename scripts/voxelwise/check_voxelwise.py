"""Checks 2-3: sign of the log-Jacobian, and agreement of our t-map with Dimitri's.

Usage: python check_voxelwise.py OUT_DIR   (OUT_DIR = outputs/voxelwise/<comparison>)
"""
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import stats

R = Path(__file__).resolve().parents[2]
HO = Path('/usr/local/fsl/data/atlases/HarvardOxford/HarvardOxford-sub-maxprob-thr50-1mm.nii.gz')
DIMITRI = R / 'outputs/voxel-wise-dimitri/tstat/tstat_dementia_lt_healthy.nii.gz'
out = Path(sys.argv[1])
cmp = out.name

box = subprocess.run(['fslstats', str(R / 'atlas_FSL.nii.gz'), '-w'], capture_output=True, text=True)
x0, xs, y0, ys, z0, zs = map(int, box.stdout.split()[:6])
crop = (slice(x0, x0 + xs), slice(y0, y0 + ys), slice(z0, z0 + zs))

# --- Check 2: sign. Group means of log-J in ventricles and hippocampus, straight from the 4D.
group = np.loadtxt(out / 'design.txt')[:, 1].astype(bool)          # True = first group (demented)
data = nib.load(out / 'logjac4d_f32.nii.gz').dataobj                       # compressed: slow to slice, reads the file
ho = np.asarray(nib.load(HO).dataobj)[crop]
for name, labels in [('lateral ventricles', (3, 14)), ('hippocampus', (9, 19))]:
    idx = np.nonzero(np.isin(ho, labels))
    lo, hi = [i.min() for i in idx], [i.max() + 1 for i in idx]
    block = np.asarray(data[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2], :])
    roi = np.isin(ho[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], labels)
    per_subject = block[roi].mean(axis=0)
    t, p = stats.ttest_ind(per_subject[group], per_subject[~group])
    print(f'{name:20s} mean log-J  {cmp.split("_vs_")[0]} {per_subject[group].mean():+.3f}  '
          f'{cmp.split("_vs_")[1]} {per_subject[~group].mean():+.3f}   t = {t:+.1f}')

# --- Check 3: our t-map (contrast 2: first group < second) vs Dimitri's dementia<healthy, in full space.
atlas = np.asarray(nib.load(R / 'atlas_FSL.nii.gz').dataobj) > 0
ours = np.zeros(atlas.shape, np.float32)
ours[crop] = np.asarray(nib.load(out / 'check_tstat2.nii.gz').dataobj)
theirs = np.asarray(nib.load(DIMITRI).dataobj)
m = atlas & (theirs != 0) & (ours != 0)
a, b = ours[m], theirs[m]
print(f'\nvoxels compared: {m.sum():,}')
print(f'Pearson r = {np.corrcoef(a, b)[0, 1]:.3f}   Spearman r = {stats.spearmanr(a, b)[0]:.3f}')
print(f'slope (ours on theirs) = {np.polyfit(b, a, 1)[0]:.2f}   max t ours {a.max():.1f} / theirs {b.max():.1f}')
for thr in (3.1, 5.0):
    sa, sb = a > thr, b > thr
    print(f't > {thr}: ours {sa.sum():,}  theirs {sb.sum():,}  Dice {2 * (sa & sb).sum() / (sa.sum() + sb.sum()):.3f}')
