"""Paint each parcel of the atlas with its number of edges in an NBS component.

Writes one NIfTI per significant component, next to the result file:
    <result name>_component<k>_degree.nii.gz
Value 0 means no edges, a dropped parcel or background.

Usage:
    python3 scripts/nbs/component_to_nifti.py RESULT.mat [RESULT.mat ...]
"""

import argparse
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
from scipy.sparse import csc_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_components(path):
    """The significant components as (p-value, parcel x parcel sparse matrix)."""
    with h5py.File(path, 'r') as file:
        nbs = file['result/NBS']
        components = []

        for k in range(int(nbs['n'][0, 0])):
            sparse = file[nbs['con_mat'][k, 0]]   # MATLAB cell -> sparse matrix
            size = len(sparse['jc']) - 1
            matrix = csc_matrix((sparse['data'][:], sparse['ir'][:], sparse['jc'][:]),
                                shape=(size, size))
            components.append((float(nbs['pval'][k, 0]), matrix))
    return components


def edges_per_parcel(matrix):
    """Only the upper triangle is stored, so count both rows and columns."""
    edges = matrix != 0
    degree = np.asarray(edges.sum(axis=0)).ravel() + np.asarray(edges.sum(axis=1)).ravel()
    assert degree.sum() == 2 * edges.nnz
    return degree


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('results', type=Path, nargs='+', help='NBS result .mat files.')
    parser.add_argument('--atlas', type=Path, default=PROJECT_ROOT / 'atlas_FSL.nii.gz')
    parser.add_argument('--parcel-order', type=Path,
                        default=PROJECT_ROOT / 'outputs/nbs/sim_500/parcel_order.txt',
                        help='Atlas label of each matrix row, one per line.')
    args = parser.parse_args()

    atlas_image = nib.load(args.atlas)
    atlas = np.asarray(atlas_image.dataobj)
    parcel_ids = np.loadtxt(args.parcel_order, dtype=int)

    for result in args.results:
        components = load_components(result)
        if not components:
            print(f'{result.name}: no significant component, nothing written')
        for k, (pvalue, matrix) in enumerate(components, start=1):
            degree = edges_per_parcel(matrix)
            assert len(degree) == len(parcel_ids), 'Matrix and parcel list differ in size'

            value_of_label = np.zeros(atlas.max() + 1, dtype=np.int16)
            value_of_label[parcel_ids] = degree
            image = nib.Nifti1Image(value_of_label[atlas], atlas_image.affine)
            output = result.with_name(f'{result.stem}_component{k}_degree.nii.gz')
            nib.save(image, output)

            top = np.argsort(degree)[::-1][:5]
            print(f'{result.name}: component {k}, p = {pvalue:g}, {degree.sum() // 2} edges, '
                  f'{np.count_nonzero(degree)} parcels, median degree {np.median(degree):.0f}')
            print('  highest (atlas label: edges): '
                  + ', '.join(f'{parcel_ids[i]}: {degree[i]}' for i in top))
            print(f'  saved {output}')


if __name__ == '__main__':
    main()
