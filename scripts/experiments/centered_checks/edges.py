"""One chunked pass over an NBS similarity stack: edge t-maps for every weighting, plus extras.

Kept per weighting (rows of W): supra-threshold edges of each direction (packed bits, upper triangle),
the mean t of each parcel's row, and the sum of supra-threshold |t| per parcel (threshold-free version).
Kept for the full sample only: the t matrix, the t matrix with a ventricle covariate and, if a spread
model is given, the t of the spread-only edges, the t controlled for them and their per-edge correlation.
"""

import time

import h5py
import numpy as np

from common import THRESHOLD, stacked_t, t_with_edge_covariate


def spread_model(sd, spread_c):
    """Centred edges if only spreads mattered: exp(-c * |SD_A - SD_B|), as a model(start, stop) function."""
    return lambda start, stop: np.exp(-spread_c * np.abs(sd[:, start:stop, None] - sd[:, None, :]))


def edge_pass(path, X, W, stack, ventricles, sd=None, spread_c=None, rows_per_chunk=23, split_pairs=None, deep=None,
              model=None):
    """model(start, stop) -> (subjects, rows, parcels) predicted similarity from parcel summaries (optional);
    sd + spread_c is the older way to ask for the centred spread model."""
    n_parcels = 1908
    order = np.argsort(stack)                     # h5py needs increasing indices
    undo = np.argsort(order)
    X_vent = np.column_stack([X, ventricles])
    out = {k: np.zeros((n_parcels, n_parcels), np.float32) for k in ['t', 't_vent']}
    if model is None and sd is not None:
        model = spread_model(sd, spread_c)
    if model is not None:
        out.update({k: np.zeros((n_parcels, n_parcels), np.float32) for k in ['t_spread', 't_ctrl', 'r_spread']})
    out['row_mean_t'] = np.zeros((len(W), n_parcels), np.float32)
    out['row_supra_sum'] = np.zeros((len(W), n_parcels), np.float32)
    bits = {'pos': [], 'neg': []}
    first, second = split_pairs
    sums = {name: np.zeros((len(first), 6)) for name in ['all', 'deep']}   # n, a, b, ab, aa, bb

    with h5py.File(path, 'r') as file:
        data = file['similarity_matrices']
        for start in range(0, n_parcels, rows_per_chunk):
            tic = time.time()
            stop = min(start + rows_per_chunk, n_parcels)
            block = data[np.sort(stack), start:stop, :][undo]                 # (subjects, r, parcels)
            Y = block.reshape(len(X), -1)
            t = stacked_t(X, W, Y).reshape(len(W), stop - start, n_parcels)
            out['t'][start:stop] = t[0]
            out['t_vent'][start:stop] = stacked_t(X_vent, W[:1], Y)[0].reshape(stop - start, n_parcels)
            if model is not None:
                P = model(start, stop).reshape(len(X), -1)
                out['t_spread'][start:stop] = stacked_t(X, W[:1], P)[0].reshape(stop - start, n_parcels)
                out['t_ctrl'][start:stop] = t_with_edge_covariate(X, Y, P).reshape(stop - start, n_parcels)
                Ys, Ps = (Y - Y.mean(0)), (P - P.mean(0))
                with np.errstate(invalid='ignore', divide='ignore'):
                    r = (Ys * Ps).sum(0) / np.sqrt((Ys ** 2).sum(0) * (Ps ** 2).sum(0))
                out['r_spread'][start:stop] = np.nan_to_num(r).reshape(stop - start, n_parcels)

            supra = np.abs(t) > THRESHOLD
            out['row_mean_t'][:, start:stop] = t.sum(2) / (n_parcels - 1)
            out['row_supra_sum'][:, start:stop] = (np.abs(t) * supra).sum(2)
            upper = np.arange(n_parcels)[None, :] > np.arange(start, stop)[:, None]   # j > i
            t_up = t[:, upper]                                                         # (B, edges)
            bits['pos'].append(np.packbits(t_up > THRESHOLD, axis=1))
            bits['neg'].append(np.packbits(t_up < -THRESHOLD, axis=1))
            deep_up = (deep[start:stop, None] & deep[None, :])[upper]
            for name, sel in [('all', slice(None)), ('deep', deep_up)]:
                a, b = t_up[first][:, sel].astype(np.float64), t_up[second][:, sel].astype(np.float64)
                sums[name] += np.column_stack([np.full(len(a), a.shape[1]), a.sum(1), b.sum(1),
                                               (a * b).sum(1), (a * a).sum(1), (b * b).sum(1)])
            print(f'  rows {start}-{stop - 1}: {time.time() - tic:.1f}s', flush=True)

    out['bits'] = bits
    out['bit_lengths'] = [int(((np.arange(n_parcels)[None, :] > np.arange(s, min(s + rows_per_chunk, n_parcels))[:, None])).sum())
                          for s in range(0, n_parcels, rows_per_chunk)]
    out['split_corr'] = {name: _corr(s) for name, s in sums.items()}
    return out


def _corr(s):
    n, a, b, ab, aa, bb = s.T
    return (ab - a * b / n) / np.sqrt((aa - a * a / n) * (bb - b * b / n))


def degree_maps(out, n_weights, n_parcels=1908):
    """Frozen NBS map per weighting: largest component in each direction (t > 3.1), degrees summed."""
    from common import largest_component_degree
    iu, ju = np.triu_indices(n_parcels, 1)
    maps = np.zeros((n_weights, n_parcels), np.int32)
    for direction in ('pos', 'neg'):
        for w in range(n_weights):
            edges = np.concatenate([np.unpackbits(chunk[w], count=length).astype(bool)
                                    for chunk, length in zip(out['bits'][direction], out['bit_lengths'])])
            maps[w] += largest_component_degree(iu[edges], ju[edges], n_parcels)
    return maps
