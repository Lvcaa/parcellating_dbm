"""Shared pieces of the centred-NBS experiment (docs/experiments/DECISIONS_experiments.md, 2026-12-02, EXPERIMENT).

Every map is computed for many subject weightings at once (rows of W):
    row 0              full sample
    rows 1..N_BOOT     bootstraps, resampled within group (frozen Test 1)
    then N_SPLIT pairs halves stratified by group x scanner (frozen Test 2): A, B, A, B, ...
"""

import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[3]
DESIGN_DIR = ROOT / 'shared_results/nbs_biological_evaluation/05_design'
OUTPUT_DIR = ROOT / 'outputs/experiments/centered_checks'
LABELS = ROOT / 'outputs/nbs/results/clinical_groups/sim_500/parcel_regions_degree.csv'
GROUP = 1                      # design column 2: 1 = demented, 0 = CDR 0 stable
THRESHOLD = 3.1
N_BOOT, N_SPLIT, TOP_K = 1000, 200, 95


def load_design(contrast='demented_vs_cdr0_stable'):
    """Design rows, subject ids and 0-based position of each subject in the NBS stack."""
    X = np.loadtxt(DESIGN_DIR / f'{contrast}_design.txt')
    subjects = (DESIGN_DIR / f'{contrast}_subjects.txt').read_text().split()
    groups = json.loads((ROOT / 'data/clinical_groups.json').read_text())['subjects']
    stack = np.array([groups[s]['stack_index'] - 1 for s in subjects])
    return X, subjects, stack


def resampling_weights(X, n_boot=N_BOOT, n_split=N_SPLIT, seed=0):
    """Frequency weights: full sample, bootstraps, then split halves (A, B per split)."""
    rng = np.random.default_rng(seed)
    n = len(X)
    group = X[:, GROUP].astype(int)
    strata = group * 4 + (X[:, 2:5] @ [1, 2, 3]).astype(int)    # group x scanner
    rows = [np.ones(n)]
    for _ in range(n_boot):
        w = np.zeros(n)
        for g in (0, 1):
            members = np.flatnonzero(group == g)
            np.add.at(w, rng.choice(members, len(members)), 1)
        rows.append(w)
    for _ in range(n_split):
        half = np.zeros(n)
        for s in np.unique(strata):
            members = rng.permutation(np.flatnonzero(strata == s))
            half[members[:(len(members) + rng.integers(2)) // 2]] = 1   # odd stratum: random extra
        rows += [half, 1 - half]
    return np.array(rows, dtype=np.float32)


def split_rows(n_boot, n_split):
    """Row indices of the bootstraps and of the two halves of each split."""
    boots = np.arange(1, n_boot + 1)
    first = n_boot + 1 + 2 * np.arange(n_split)
    return boots, first, first + 1


def standardize(Y):
    """z-score each column over subjects; t-values do not change, float32 stays accurate."""
    Y = Y - Y.mean(0)
    sd = Y.std(0)
    sd[sd == 0] = 1
    return (Y / sd).astype(np.float32)


def stacked_t(X, W, Y, column=GROUP):
    """t of one design column, for every weighting (rows of W) and every column of Y."""
    Y = standardize(Y)
    n, p = X.shape
    A = (W[:, :, None] * X[None].astype(np.float32)).transpose(0, 2, 1).reshape(-1, n)
    XtWY = (A @ Y).reshape(len(W), p, -1)                                    # (B, p, m)
    G = np.einsum('bn,np,nq->bpq', W.astype(np.float64), X, X)
    Ginv = np.linalg.inv(G)
    beta = np.einsum('bpq,bqm->bpm', Ginv.astype(np.float32), XtWY)
    residual = W @ (Y * Y) - np.einsum('bpm,bpm->bm', beta, XtWY)
    df = W.sum(1) - p
    scale = (Ginv[:, column, column] / df).astype(np.float32)[:, None]
    with np.errstate(invalid='ignore', divide='ignore'):
        t = beta[:, column] / np.sqrt(np.maximum(residual, 0) * scale)
    return np.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0)


def t_with_edge_covariate(X, Y, P, column=GROUP):
    """Full-sample t of the group column when each column of Y gets its own covariate (column of P).
    Frisch-Waugh: remove the other covariates from everything, then a 2-regressor fit per column."""
    Z = np.delete(X, column, 1)
    H = Z @ np.linalg.pinv(Z)
    g = X[:, column] - H @ X[:, column]
    Ry = standardize(Y).astype(np.float64)
    Ry -= H @ Ry
    Rp = standardize(P).astype(np.float64)
    Rp -= H @ Rp
    a, b, c = g @ g, g @ Rp, (Rp * Rp).sum(0)
    y1, y2 = g @ Ry, (Rp * Ry).sum(0)
    det = a * c - b * b
    with np.errstate(invalid='ignore', divide='ignore'):
        beta_g = (c * y1 - b * y2) / det
        beta_p = (a * y2 - b * y1) / det
        residual = (Ry * Ry).sum(0) - beta_g * y1 - beta_p * y2
        t = beta_g / np.sqrt(np.maximum(residual, 0) / (len(X) - Z.shape[1] - 2) * c / det)
    return np.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def largest_component(i, j, n):
    """Which of the edges (i, j) belong to the largest connected component (NBS extent = edge count)."""
    if len(i) == 0:
        return np.zeros(0, bool)
    graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    _, label = connected_components(graph, directed=False)
    return label[i] == np.argmax(np.bincount(label[i]))


def largest_component_degree(i, j, n):
    """Degree of each node inside the largest connected component."""
    keep = largest_component(i, j, n)
    return np.bincount(i[keep], minlength=n) + np.bincount(j[keep], minlength=n)


def auc(score, key):
    """Ranking AUC with average ranks for ties."""
    rank = rankdata(score)
    n_key = key.sum()
    return (rank[key].sum() - n_key * (n_key + 1) / 2) / (n_key * (len(key) - n_key))


def precision_at_k(score, key, k=TOP_K):
    """Share of key parcels in the top k; ties at the cut-off count fractionally (average-rank rule)."""
    cut = np.sort(score)[::-1][k - 1]
    above, tied = score > cut, score == cut
    return (key[above].sum() + (k - above.sum()) * key[tied].mean()) / k


def dice_top_k(a, b, k=TOP_K, seed=0):
    """Dice of the two top-k sets (equal sizes, so = overlap / k); ties broken at random."""
    rng = np.random.default_rng(seed)
    top = lambda x: set(np.lexsort((rng.random(len(x)), -x))[:k])
    return len(top(a) & top(b)) / k
