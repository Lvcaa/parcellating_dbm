"""Export the design matrix and subject order that NBS actually used for one comparison.

The full design_matrix.txt has column 2 = "unhealthy" (all impaired subjects). For a two-group
comparison, run_nbs_groups.m keeps only the two groups and resets column 2 (1 = first group,
0 = second). This script reads that stored design from the NBS result .mat, rebuilds it in Python
the same way, checks that both agree, and writes both files to out_dir.

Usage:
    python scripts/nbs/export_nbs_design.py RESULT.mat DATA_DIR GROUPS_JSON OUT_DIR
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np


def read_matlab_string(f, ref):
    return "".join(map(chr, f[ref][()].ravel()))


def stored_design(result_path):
    """Design (subjects x columns) and subject IDs saved by run_nbs_groups.m."""
    with h5py.File(result_path, "r") as f:
        r = f["result"]
        design = r["design"][()].T                       # h5py gives MATLAB arrays transposed
        subjects = [read_matlab_string(f, ref) for ref in r["subjects"][:, 0]]
        groups = [read_matlab_string(f, ref) for ref in r["groups"][0, :]]
    return design, subjects, groups


def rebuilt_design(data_dir, groups_json, groups):
    """Same steps as run_nbs_groups.m, in Python."""
    all_subjects = (data_dir / "subjects.txt").read_text().split()
    X = np.loadtxt(data_dir / "design_matrix.txt")
    columns = json.loads((data_dir / "info.json").read_text())["columns"]
    members = json.loads(groups_json.read_text())["groups"]
    a = [all_subjects.index(s) for s in members[groups[0]]]
    b = [all_subjects.index(s) for s in members[groups[1]]]
    X = X[a + b]
    X[:, 1] = [1] * len(a) + [0] * len(b)
    used = ~np.all(X == 0, axis=0)                       # drop a scanner nobody here used
    return X[:, used], [all_subjects[i] for i in a + b], [c for c, u in zip(columns, used) if u]


def main(result_path, data_dir, groups_json, out_dir):
    design, subjects, groups = stored_design(result_path)
    X, rebuilt_subjects, columns = rebuilt_design(data_dir, groups_json, groups)
    assert subjects == rebuilt_subjects, "Subject order differs from the stored result"
    assert np.allclose(design, X), "Design differs from the stored result"

    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{groups[0]}_vs_{groups[1]}"
    np.savetxt(out_dir / f"{name}_design.txt", design, fmt="%g", header=" ".join(columns))
    (out_dir / f"{name}_subjects.txt").write_text("\n".join(subjects) + "\n")
    n_first = int(design[:, 1].sum())
    print(f"{name}: {n_first} vs {len(subjects) - n_first} subjects, columns {columns}; matches stored result")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:5]))
