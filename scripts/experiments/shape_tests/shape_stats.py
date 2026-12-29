"""Per subject x parcel shape statistics of the raw log-Jacobian (test 1 of the shape tests handoff).

skew      : sample skewness G1 (bias-corrected)
kurt      : sample excess kurtosis G2 (bias-corrected)
bc        : bimodality coefficient (G1^2 + 1) / (G2 + 3(n-1)^2 / ((n-2)(n-3))); > 0.555 hints at bimodality
            (a uniform distribution also gives 0.555)
bowley    : quantile skewness (Q3 + Q1 - 2 Q2) / (Q3 - Q1); robust to a few extreme voxels
mean, sd  : for the "beyond mean/SD" control
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'centered_checks'))
from subject_data import load_values  # noqa: E402

NAMES = ['mean', 'sd', 'skew', 'kurt', 'bc', 'bowley']


def segment_quantiles(values, offsets, q):
    """q-th quantile (linear interpolation) of each parcel's values."""
    size = np.diff(offsets)
    rows = np.repeat(np.arange(len(size)), size)
    ordered = values[np.lexsort((values, rows))]
    pos = offsets[:-1] + q * (size - 1)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, offsets[1:] - 1)
    return ordered[lo] + (pos - lo) * (ordered[hi] - ordered[lo])


def parcel_shape(values, offsets):
    """(6, parcels) array in NAMES order, for one subject."""
    values = values.astype(np.float64)
    n = np.diff(offsets).astype(np.float64)
    start = offsets[:-1]
    mean = np.add.reduceat(values, start) / n
    d = values - np.repeat(mean, np.diff(offsets))
    m2, m3, m4 = (np.add.reduceat(d ** k, start) / n for k in (2, 3, 4))
    g1 = m3 / m2 ** 1.5
    g2 = m4 / m2 ** 2 - 3
    skew = g1 * np.sqrt(n * (n - 1)) / (n - 2)
    kurt = ((n + 1) * g2 + 6) * (n - 1) / ((n - 2) * (n - 3))
    bc = (skew ** 2 + 1) / (kurt + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3)))
    q1, q2, q3 = (segment_quantiles(values, offsets, q) for q in (0.25, 0.5, 0.75))
    bowley = (q3 + q1 - 2 * q2) / (q3 - q1)
    return np.array([mean, np.sqrt(m2), skew, kurt, bc, bowley])


def subject_shapes(subjects, workers=8):
    """(6, subjects, parcels) float32."""
    def one(subject):
        return parcel_shape(*load_values(subject))
    with ThreadPoolExecutor(workers) as pool:
        out = list(pool.map(one, subjects))
    return np.stack(out, 1).astype(np.float32)
