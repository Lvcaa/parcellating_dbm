# Parcellating DBM

**Do deformation-based similarity networks reveal changes beyond local atrophy?**

We compare the network-based statistic (NBS) with voxel-wise deformation-based morphometry (DBM) in 984 OASIS-3 participants. We contrast dementia (225), mild cognitive impairment (73), and progressors (135) with stable controls (551), adjusting for age at MRI, sex, education, and scanner.

## Analysis

Both methods use the same participants and log-Jacobian maps derived from ANTs warps to MNI152.

- **Voxel-wise DBM** tests local volume differences with FSL `randomise` and threshold-free cluster enhancement (1,000 permutations).
- **Network analysis** compares log-Jacobian distributions across 1,908 brain regions. Similarity is `exp(−W₁)`, with the 1-Wasserstein distance approximated using 500 quantiles. NBS tests connected groups of edges (t > 3.1, 500 permutations). Repeating the analysis after subtracting each region’s mean isolates differences in distribution shape and spread.

NBS components spanned more regions than voxel-wise DBM, and their edges involved regions with volume loss more often than expected by chance. Agreement fell after mean-centring. Whether the additional regions reflect distinct biological changes remains open.

## Code and inputs

Start with the [analysis decisions](docs/paper/DECISIONS.md) and [results and script map](docs/paper/nbs_vs_voxelwise_report.md). The [documentation index](docs/README.md) covers experiments and earlier workflows.

Install the [Python dependencies](requirements.txt) with `python -m pip install -r requirements.txt`. The analysis also requires ANTs, FSL, MATLAB, and NBS 1.2.

The [atlas](atlas_FSL.nii.gz) is included. Supply OASIS-3 scans and metadata, existing registration warps, and the parcel label table `parcel_regions_degree.csv` separately. The scripts use local data paths.
