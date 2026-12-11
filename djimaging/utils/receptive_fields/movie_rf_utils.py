"""Receptive fields (RFs) from movies, e.g. natural movies: stimulus preprocessing, a separable B-spline STRF basis, and
regularized linear (ridge, i.e. whitened STA) or GLM (group lasso, see `group_lasso_glm`) fits with the penalty
selected on held-out repeats of a test sequence, per ROI or per field. Optionally with a spatial smoothness penalty
(`spatial_smoothness_matrix`).

Conventions as in the other RF tables: the RF time axis ``rf_time`` is relative to the response, negative values are
stimulus frames before the response. Movies have shape ``(n_frames, ny, nx[, n_colors])``, STRFs
``(n_t, ny, nx[, n_colors])``.

Ported from eyewire2-functional-analysis (``receptive_fields.py``, ``scripts/preprocessing/mc_rfs/fit_mc_rfs.py``).
"""
from __future__ import annotations

import hashlib

import numpy as np
from scipy.interpolate import BSpline

METHODS = ('ridge', 'group_lasso')
ALPHA_SELECTIONS = ('roi', 'field')


def bspline_basis(n: int, df: int, degree: int = 3) -> np.ndarray:
    """B-spline basis of shape ``(n, df)`` with uniformly spaced knots on ``0, ..., n - 1``.

    ``df <= 0`` or ``df >= n`` gives the identity ``(n, n)``, i.e. one weight per sample (no basis).
    """
    if df <= 0 or df >= n:
        return np.eye(n)
    if df <= degree:
        raise ValueError(f'df={df} must be larger than the spline degree {degree} (or 0 for no basis).')
    inner = np.linspace(0, n - 1, df - degree + 1)
    knots = np.r_[[inner[0]] * degree, inner, [inner[-1]] * degree]
    return BSpline.design_matrix(np.arange(n, dtype=float), knots, degree).toarray()


def as_color_movie(stim: np.ndarray) -> np.ndarray:
    """Movie as ``(n_frames, ny, nx, n_colors)``: a single-color movie ``(n_frames, ny, nx)`` gets a color axis."""
    stim = np.asarray(stim)
    if stim.ndim == 3:
        return stim[..., None]
    if stim.ndim != 4:
        raise ValueError(f'Expected a movie of shape (n_frames, ny, nx[, n_colors]), got {stim.shape}.')
    return stim


def downsample_movie(stim: np.ndarray, nframes_per_trigger: int, factor: int) -> tuple[np.ndarray, int]:
    """Average ``factor`` consecutive frames. Frames are only averaged within a trigger, so ``factor`` must divide
    ``nframes_per_trigger``.

    Returns
    -------
    tuple
        The downsampled movie and the number of its frames per trigger.
    """
    factor = int(factor)
    if factor <= 1:
        return stim, int(nframes_per_trigger)
    if nframes_per_trigger % factor:
        raise ValueError(f'stim_downsample={factor} does not divide the {nframes_per_trigger} frames per trigger.')
    n = stim.shape[0] // nframes_per_trigger * nframes_per_trigger  # whole triggers only
    stim = stim[:n].reshape(n // factor, factor, *stim.shape[1:]).mean(axis=1)
    return stim, nframes_per_trigger // factor


def get_frame_times(triggertimes: np.ndarray, nframes_per_trigger: int) -> np.ndarray:
    """Times of the movie frames: ``nframes_per_trigger`` evenly spaced frames per trigger interval (the last interval
    has the median length)."""
    triggertimes = np.asarray(triggertimes, dtype=float)
    dt_trigger = np.median(np.diff(triggertimes)) if triggertimes.size > 1 else np.nan
    ends = np.append(triggertimes[1:], triggertimes[-1] + dt_trigger)
    frac = np.arange(nframes_per_trigger) / nframes_per_trigger
    return (triggertimes[:, None] + (ends - triggertimes)[:, None] * frac[None, :]).ravel()


def get_rf_shifts(dt: float, dur_past_s: float, dur_future_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Frame shifts (negative: past) and the corresponding RF time axis in seconds."""
    shifts = np.arange(-int(round(dur_past_s / dt)), int(round(dur_future_s / dt)) + 1)
    return shifts, shifts * dt


def get_block_frames(trigger_blocks: dict, n_triggers: int, nframes_per_trigger: int) -> tuple[np.ndarray, list]:
    """Train and test frames from the trigger blocks of a stimulus.

    Parameters
    ----------
    trigger_blocks : dict
        ``{name: (first_trigger, end_trigger)}`` (end exclusive). Blocks whose name starts with ``test`` are repeats
        of the same test sequence (equal length), all others are training data. E.g. mouse cam:
        ``{'test1': (0, 5), 'train1': (5, 59), 'test2': (59, 64), 'train2': (64, 118), 'test3': (118, 123)}``.
    n_triggers : int
        Number of recorded triggers. Blocks beyond are dropped, training blocks are truncated; a test block that was
        not recorded completely is dropped.
    nframes_per_trigger : int
        Movie frames per trigger.

    Returns
    -------
    tuple
        Boolean training mask ``(n_triggers * nframes_per_trigger,)`` and a list of frame indices per test repeat.
    """
    n_frames = n_triggers * nframes_per_trigger
    train = np.zeros(n_frames, dtype=bool)
    tests, test_lens = [], set()
    for name, (t0, t1) in sorted(trigger_blocks.items(), key=lambda kv: kv[1][0]):
        f0, f1 = int(t0) * nframes_per_trigger, int(t1) * nframes_per_trigger
        if str(name).lower().startswith('test'):
            test_lens.add(f1 - f0)
            if f1 <= n_frames:
                tests.append(np.arange(f0, f1))
        else:
            train[f0:min(f1, n_frames)] = True
    if len(test_lens) > 1:
        raise ValueError(f'Test blocks must have the same length, got {trigger_blocks}.')
    return train, tests


def standardize_movie(stim: np.ndarray, frame_mask: np.ndarray | None = None) -> np.ndarray:
    """Subtract the mean of each pixel and divide by the standard deviation of each color (over pixels and frames),
    both computed on the frames of ``frame_mask``. Keeps the relative contrast of the pixels."""
    stim = as_color_movie(stim).astype(np.float32)
    ref = stim if frame_mask is None else stim[np.asarray(frame_mask)[:stim.shape[0]]]
    mean = ref.mean(axis=0, keepdims=True)
    std = (ref - mean).std(axis=(0, 1, 2), keepdims=True)
    return (stim - mean) / np.where(std > 0, std, 1.)


def compute_basis_features(stim: np.ndarray, shifts: np.ndarray, basis_t: np.ndarray, basis_y: np.ndarray,
                           basis_x: np.ndarray) -> np.ndarray:
    """Design matrix of a movie ``(n_frames, ny, nx, n_colors)`` projected onto a separable STRF basis.

    Feature ``(k, i, l, c)`` at frame ``t`` is ``sum_{j,y,x} B_t[j, k] B_y[y, i] B_x[x, l] stim[t + shifts[j], y, x, c]``;
    frames outside the movie are zero. The color is the last (fastest) feature axis, so the colors of one
    spatio-temporal basis function are consecutive features (the groups of the group lasso). Use `basis_to_strf` to map
    weights back to STRFs.

    Returns
    -------
    np.ndarray
        Features ``(n_frames, n_bt * n_by * n_bx * n_colors)``, float32.
    """
    stim = as_color_movie(stim)
    n_frames = stim.shape[0]
    s = np.einsum('tyxc,yi,xl->tilc', stim, basis_y, basis_x, optimize=True).reshape(n_frames, -1).astype(np.float32)
    feats = np.zeros((n_frames, basis_t.shape[1], s.shape[1]), dtype=np.float32)
    for j, shift in enumerate(shifts):
        lagged = np.zeros_like(s)
        if shift <= 0:
            lagged[-shift:] = s[:n_frames + shift]
        else:
            lagged[:n_frames - shift] = s[shift:]
        feats += basis_t[j][None, :, None].astype(np.float32) * lagged[:, None, :]
    return feats.reshape(n_frames, -1)


def basis_to_strf(w: np.ndarray, basis_t: np.ndarray, basis_y: np.ndarray, basis_x: np.ndarray) -> np.ndarray:
    """Map basis weights ``(n_rfs, n_features)`` to STRFs ``(n_rfs, n_shifts, ny, nx, n_colors)``."""
    w = np.asarray(w).reshape(w.shape[0], basis_t.shape[1], basis_y.shape[1], basis_x.shape[1], -1)
    return np.einsum('jk,yi,xl,nkilc->njyxc', basis_t, basis_y, basis_x, w, optimize=True)


def second_difference_penalty(n: int) -> np.ndarray:
    """``D' D`` for the second-difference matrix ``D`` ``((n - 2) x n)``: ``w' D' D w`` is the sum of squared second
    differences of ``w`` (zero for constant and linear ``w``). All zeros for ``n < 3``."""
    if n < 3:
        return np.zeros((n, n))
    d = np.diff(np.eye(n), 2, axis=0)
    return d.T @ d


def spatial_smoothness_matrix(basis_shape: tuple):
    """Sparse ``Q`` of the spatial smoothness penalty ``w' Q w``: the squared second differences of the basis weights
    along y and along x (P-splines, Eilers & Marx 1996), for each time basis function and color.

    Parameters
    ----------
    basis_shape : tuple
        ``(n_bt, n_by, n_bx, n_colors)``, the feature order of `compute_basis_features`.

    Returns
    -------
    scipy.sparse.csr_matrix
        ``(n_features, n_features)``.
    """
    from scipy import sparse
    n_t, n_y, n_x, n_c = (int(n) for n in basis_shape)
    q_yx = (sparse.kron(second_difference_penalty(n_y), sparse.identity(n_x))
            + sparse.kron(sparse.identity(n_y), second_difference_penalty(n_x)))
    return sparse.kron(sparse.identity(n_t), sparse.kron(q_yx, sparse.identity(n_c))).tocsr()


def ridge_decomposition(x: np.ndarray, smooth_rel: float = 0., basis_shape: tuple | None = None) -> dict:
    """Mean and eigendecomposition of the feature covariance ``C`` of a design matrix ``(n_samples, n_features)``
    (plus ``smooth_rel * lam_scale * Q``, see `ridge_path`). Can be reused for all responses fitted on the same
    samples."""
    x = np.asarray(x, dtype=np.float64)
    x_mean = x.mean(axis=0)
    cov = x.T @ x / x.shape[0] - np.outer(x_mean, x_mean)
    lam_scale = max(np.trace(cov) / cov.shape[0], np.finfo(float).tiny)
    if smooth_rel > 0:
        if basis_shape is None:
            raise ValueError('A smoothness penalty needs the basis_shape.')
        q = spatial_smoothness_matrix(basis_shape).tocoo()
        if q.shape[0] != cov.shape[0]:
            raise ValueError(f'basis_shape {basis_shape} does not match {cov.shape[0]} features.')
        np.add.at(cov, (q.row, q.col), smooth_rel * lam_scale * q.data)
    evals, evecs = np.linalg.eigh(cov)
    return dict(x_mean=x_mean, evals=np.clip(evals, 0., None), evecs=evecs, lam_scale=lam_scale)


def ridge_path(x: np.ndarray, y: np.ndarray, alphas_rel, decomposition: dict | None = None, smooth_rel: float = 0.,
               basis_shape: tuple | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Ridge regression ``y ~ X w + b`` of several responses for several penalties, from one eigendecomposition.

    ``w = (C + lambda I + gamma Q)^-1 X_c' y_c / n`` with the feature covariance ``C``, i.e. the STA whitened with the
    regularized inverse stimulus covariance (as ``whiten`` of `FastStaParamsTemplate`). ``lambda = alpha_rel *
    trace(C) / n_features`` (relative to the mean eigenvalue, invariant to the stimulus scale). Optional spatial
    smoothness penalty ``gamma w' Q w`` with ``Q`` from `spatial_smoothness_matrix` and ``gamma = smooth_rel *
    trace(C) / n_features``.

    Parameters
    ----------
    x : np.ndarray
        Design matrix ``(n_samples, n_features)``.
    y : np.ndarray
        Responses ``(n_samples, n_responses)``.
    alphas_rel : array-like
        Penalties relative to the mean eigenvalue of ``C``.
    decomposition : dict or None
        `ridge_decomposition` of ``x`` (with the same smoothness penalty), to reuse it. Computed if None.
    smooth_rel, basis_shape
        Smoothness penalty, only used if ``decomposition`` is None, see `ridge_decomposition`.

    Returns
    -------
    tuple
        Weights ``(n_responses, n_alphas, n_features)`` and intercepts ``(n_responses, n_alphas)``.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(x.shape[0], -1)
    if decomposition is None:
        decomposition = ridge_decomposition(x, smooth_rel=smooth_rel, basis_shape=basis_shape)
    x_mean, evals, evecs = decomposition['x_mean'], decomposition['evals'], decomposition['evecs']
    y_mean = y.mean(axis=0)
    xty = x.T @ y / x.shape[0] - np.outer(x_mean, y_mean)
    lam_scale = decomposition.get('lam_scale', max(evals.mean(), np.finfo(float).tiny))
    proj = evecs.T @ xty  # (n_features, n_responses)

    alphas_rel = np.atleast_1d(np.asarray(alphas_rel, dtype=float))
    weights = np.zeros((y.shape[1], alphas_rel.size, x.shape[1]))
    intercepts = np.zeros((y.shape[1], alphas_rel.size))
    for a, alpha in enumerate(alphas_rel):
        w = evecs @ (proj / (evals + alpha * lam_scale)[:, None])  # (n_features, n_responses)
        weights[:, a] = w.T
        intercepts[:, a] = y_mean - x_mean @ w
    return weights, intercepts


def predict(x: np.ndarray, weights: np.ndarray, intercepts: np.ndarray, relu: bool) -> np.ndarray:
    """Predictions ``(n_samples, n_models)`` for weights ``(n_models, n_features)`` and intercepts ``(n_models,)``,
    with a ReLU output non-linearity if ``relu``."""
    pred = np.asarray(x) @ np.asarray(weights).T + np.asarray(intercepts)
    return np.maximum(pred, 0.) if relu else pred


def _colwise_cc(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Correlation of each column of ``a`` with the same column of ``b``; NaN for constant columns."""
    a, b = a - a.mean(axis=0), b - b.mean(axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.sum(a * b, axis=0) / np.sqrt(np.sum(a ** 2, axis=0) * np.sum(b ** 2, axis=0))


def response_reliability(repeats: np.ndarray) -> np.ndarray:
    """Mean correlation between all pairs of repeats of the responses ``(n_repeats, n_samples, n_responses)``;
    NaN with fewer than 2 repeats."""
    n_rep = repeats.shape[0]
    if n_rep < 2:
        return np.full(repeats.shape[2], np.nan)
    ccs = [_colwise_cc(repeats[i], repeats[j]) for i in range(n_rep) for j in range(i + 1, n_rep)]
    return np.nanmean(np.stack(ccs), axis=0) if np.any(np.isfinite(ccs)) else np.full(repeats.shape[2], np.nan)


def fit_movie_rfs(features: np.ndarray, responses: np.ndarray, train_mask: np.ndarray, test_frames: list,
                  method: str, alphas_rel, n_eval_skip: int = 0, group_size: int = 1,
                  solver_kw: dict | None = None, cache: dict | None = None, smooth_rel: float = 0.,
                  basis_shape: tuple | None = None, alpha_selection: str = 'roi') -> dict:
    """Fit the RFs of several responses for all penalties and score them on the test repeats.

    Parameters
    ----------
    features : np.ndarray
        Design matrix ``(n_frames, n_features)``, e.g. from `compute_basis_features`.
    responses : np.ndarray
        Responses at the movie frames ``(n_frames, n_responses)``; frames that are NaN in any response are not used.
    train_mask : np.ndarray
        Training frames ``(n_frames,)``.
    test_frames : list of np.ndarray
        Frame indices of each test repeat.
    method : str
        ``'ridge'``: linear model, ridge penalty (whitened STA), see `ridge_path`. ``'group_lasso'``: GLM with ReLU
        output, group-lasso penalty over groups of ``group_size`` consecutive features (the colors of a basis
        function), see `group_lasso_glm.fit_group_lasso_path`; needs JAX.
    alphas_rel : array-like
        Penalties, relative to the mean eigenvalue (ridge) or to the smallest penalty with all-zero weights
        (group lasso).
    n_eval_skip : int
        Frames at the start of each test repeat that are not scored (their stimulus history is in another block).
    group_size : int
        Features per group of the group lasso, i.e. the number of colors.
    solver_kw : dict or None
        Passed to `group_lasso_glm.fit_group_lasso_path`.
    cache : dict or None
        Ridge: the eigendecomposition of the training features is stored in and reused from this dict, keyed by the
        training frames and the smoothness penalty, e.g. for all presentations of a movie.
    smooth_rel : float
        Spatial smoothness penalty ``gamma w' Q w`` (`spatial_smoothness_matrix`), ``gamma`` relative to the mean
        feature variance (the scale of the ridge penalty). 0: none.
    basis_shape : tuple or None
        ``(n_bt, n_by, n_bx, n_colors)`` of the features, needed for ``smooth_rel > 0``.
    alpha_selection : str
        ``'roi'``: the penalty with the best mean test correlation of each response. ``'field'``: one penalty for all
        responses, the best mean test correlation averaged over the responses (much less noisy than the test
        correlation of one response, whose maximum over the penalties is a poor guide for the RF shape). An undefined
        test correlation (constant prediction, e.g. all weights zero) counts as 0 in the average; responses without
        a valid test correlation at the selected penalty fall back to their own best.

    Returns
    -------
    dict
        ``weights`` ``(n_responses, n_alphas, n_features)``, ``intercepts`` ``(n_responses, n_alphas)``, ``y_std``
        ``(n_responses,)``, ``test_cc`` and ``test_mse`` ``(n_responses, n_alphas, n_repeats)``, ``frac_nonzero``
        ``(n_responses, n_alphas)``, ``best_idx`` ``(n_responses,)`` (selected penalty, see ``alpha_selection``; -1
        if no penalty has a finite test cc),
        ``reliability`` ``(n_responses,)`` and ``infos`` (list per response of per-penalty solver infos, empty for
        ridge). The model is fitted to the responses divided by their standard deviation on the training frames
        (``y_std``), weights and intercepts are in these units.
    """
    if method not in METHODS:
        raise ValueError(f'Unknown method {method!r}, use one of {METHODS}.')
    if alpha_selection not in ALPHA_SELECTIONS:
        raise ValueError(f'Unknown alpha_selection {alpha_selection!r}, use one of {ALPHA_SELECTIONS}.')
    alphas_rel = np.atleast_1d(np.asarray(alphas_rel, dtype=float))
    responses = np.asarray(responses, dtype=np.float64).reshape(features.shape[0], -1)
    n_resp = responses.shape[1]

    valid = np.all(np.isfinite(responses), axis=1)
    train_idxs = np.flatnonzero(np.asarray(train_mask) & valid)
    if train_idxs.size == 0:
        raise ValueError('No training frames with valid responses.')
    y_train = responses[train_idxs]
    y_std = y_train.std(axis=0)
    y_std = np.where(y_std > 0, y_std, 1.)
    y_train = y_train / y_std

    infos = [[] for _ in range(n_resp)]
    if method == 'ridge':
        decomposition = None
        if cache is not None:
            cache_key = (hashlib.sha1(train_idxs.astype(np.int64).tobytes()).hexdigest(), float(smooth_rel))
            if cache_key not in cache:
                cache.clear()  # Keep one decomposition
                cache[cache_key] = ridge_decomposition(features[train_idxs], smooth_rel, basis_shape)
            decomposition = cache[cache_key]
        weights, intercepts = ridge_path(features[train_idxs], y_train, alphas_rel, decomposition=decomposition,
                                         smooth_rel=smooth_rel, basis_shape=basis_shape)
    else:
        from djimaging.utils.receptive_fields import group_lasso_glm as glm
        x_train = glm.to_device(features[train_idxs])
        weights, intercepts, infos = glm.fit_group_lasso_path(
            x_train, y_train, alphas_rel, group_size=group_size, smooth_rel=smooth_rel, basis_shape=basis_shape,
            **(solver_kw or {}))
        del x_train
    relu = method == 'group_lasso'

    # Test: each repeat without the first frames (and without invalid frames)
    n_rep = len(test_frames)
    test_cc = np.full((n_resp, alphas_rel.size, n_rep), np.nan)
    test_mse = np.full((n_resp, alphas_rel.size, n_rep), np.nan)
    resp_repeats = []
    for r, frames in enumerate(test_frames):
        frames = np.asarray(frames)[n_eval_skip:]
        frames = frames[valid[frames]]
        if frames.size < 2:
            continue
        resp = responses[frames] / y_std  # (n_t, n_resp)
        if frames.size == len(test_frames[r]) - n_eval_skip:  # complete repeats only, to compare them
            resp_repeats.append(resp)
        for i in range(n_resp):
            pred = predict(features[frames], weights[i], intercepts[i], relu=relu)  # (n_t, n_alphas)
            test_cc[i, :, r] = _colwise_cc(pred, np.repeat(resp[:, [i]], alphas_rel.size, axis=1))
            test_mse[i, :, r] = np.mean((pred - resp[:, [i]]) ** 2, axis=0)

    cc_mean = np.full((n_resp, alphas_rel.size), np.nan)
    finite = np.any(np.isfinite(test_cc), axis=2)
    cc_mean[finite] = np.nanmean(test_cc[finite], axis=1)
    best_idx = np.array([int(np.nanargmax(c)) if np.any(np.isfinite(c)) else -1 for c in cc_mean])
    if alpha_selection == 'field' and np.any(np.isfinite(cc_mean)):
        # Mean over the responses with a valid test cc at some penalty; where the prediction is constant (e.g. all
        # weights zero at a large group-lasso penalty) the test cc is undefined and counts as 0, it predicts nothing.
        scored = np.any(np.isfinite(cc_mean), axis=1)
        field_idx = int(np.argmax(np.nan_to_num(cc_mean[scored], nan=0.).mean(axis=0)))
        best_idx = np.where(np.isfinite(cc_mean[:, field_idx]), field_idx, best_idx)

    reliability = response_reliability(np.stack(resp_repeats)) if len(resp_repeats) >= 2 \
        else np.full(n_resp, np.nan)

    return dict(weights=np.asarray(weights), intercepts=np.asarray(intercepts, dtype=float), y_std=y_std,
                test_cc=test_cc, test_mse=test_mse, frac_nonzero=np.mean(np.asarray(weights) != 0, axis=2),
                best_idx=best_idx, reliability=reliability, infos=infos)
