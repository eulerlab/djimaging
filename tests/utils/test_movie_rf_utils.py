import numpy as np
import pytest

from djimaging.utils.receptive_fields import movie_rf_utils as mru
from djimaging.utils.stimulator import MOUSE_CAM_TRIGGER_BLOCKS, mouse_cam_stim_dict

try:
    import jax  # noqa: F401
    HAS_JAX = True
except ImportError:
    HAS_JAX = False


def test_bspline_basis_partition_of_unity_and_identity():
    basis = mru.bspline_basis(20, 8)
    assert basis.shape == (20, 8)
    np.testing.assert_allclose(basis.sum(axis=1), 1., atol=1e-12)
    np.testing.assert_array_equal(mru.bspline_basis(20, 0), np.eye(20))
    np.testing.assert_array_equal(mru.bspline_basis(20, 25), np.eye(20))
    with pytest.raises(ValueError):
        mru.bspline_basis(20, 3)


def test_downsample_movie_averages_within_triggers():
    stim = np.arange(12, dtype=float).reshape(12, 1, 1)
    ds, npt = mru.downsample_movie(stim, nframes_per_trigger=4, factor=2)
    assert npt == 2
    np.testing.assert_allclose(ds.ravel(), [0.5, 2.5, 4.5, 6.5, 8.5, 10.5])
    with pytest.raises(ValueError):
        mru.downsample_movie(stim, nframes_per_trigger=4, factor=3)
    assert mru.downsample_movie(stim, 4, 1)[0] is stim


def test_get_frame_times():
    times = mru.get_frame_times(np.array([0., 1., 2.1]), nframes_per_trigger=2)
    np.testing.assert_allclose(times, [0., 0.5, 1., 1.55, 2.1, 2.625])  # last interval: median 1.05


def test_get_block_frames_mouse_cam_and_truncation():
    train, tests = mru.get_block_frames(MOUSE_CAM_TRIGGER_BLOCKS, n_triggers=123, nframes_per_trigger=2)
    assert train.sum() == 2 * (54 + 54) and len(tests) == 3
    np.testing.assert_array_equal(tests[1], np.arange(118, 128))
    assert not np.any(train[np.concatenate(tests)])

    # Recording stopped in train2: test3 is dropped, train2 truncated
    train, tests = mru.get_block_frames(MOUSE_CAM_TRIGGER_BLOCKS, n_triggers=100, nframes_per_trigger=1)
    assert len(tests) == 2 and train.size == 100 and train.sum() == 54 + 36

    with pytest.raises(ValueError):
        mru.get_block_frames({'test1': (0, 2), 'test2': (5, 8)}, 10, 1)


def test_mouse_cam_stim_dict():
    stim_dict = mouse_cam_stim_dict(bin_xy=2)
    assert stim_dict['pix_scale_x_um'] == 25. and stim_dict['nframes_per_trigger'] == 150
    assert stim_dict['trigger_blocks'] == MOUSE_CAM_TRIGGER_BLOCKS


def test_basis_features_with_identity_basis_is_lagged_movie():
    rng = np.random.default_rng(0)
    stim = rng.normal(size=(30, 3, 4, 2))
    shifts = np.array([-2, -1, 0, 1])
    bases = (np.eye(4), np.eye(3), np.eye(4))
    feats = mru.compute_basis_features(stim, shifts, *bases).reshape(30, 4, 3, 4, 2)
    t = 10
    for j, s in enumerate(shifts):
        np.testing.assert_allclose(feats[t, j], stim[t + s], rtol=1e-6)
    np.testing.assert_array_equal(feats[0, 0], 0.)  # before the movie start

    # basis_to_strf inverts the reshaping
    w = rng.normal(size=(2, feats.shape[1] * 0 + 4 * 3 * 4 * 2))
    np.testing.assert_allclose(mru.basis_to_strf(w, *bases), w.reshape(2, 4, 3, 4, 2))


def test_ridge_path_matches_direct_solution():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(200, 6)) @ rng.normal(size=(6, 6)) + 3.
    y = rng.normal(size=(200, 2))
    weights, intercepts = mru.ridge_path(x, y, [1e-2, 1.])
    xc, yc = x - x.mean(axis=0), y - y.mean(axis=0)
    cov = xc.T @ xc / 200
    lam = 1. * np.trace(cov) / 6
    w = np.linalg.solve(cov + lam * np.eye(6), xc.T @ yc / 200)
    np.testing.assert_allclose(weights[:, 1].T, w, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(intercepts[:, 1], y.mean(axis=0) - x.mean(axis=0) @ w, rtol=1e-8)


def _simulate(rng, n_frames=3000, ny=8, nx=8, noise=0.3):
    """Smooth (correlated) 2-color movie and responses of two ROIs with known STRFs (no basis)."""
    from scipy.ndimage import gaussian_filter
    stim = gaussian_filter(rng.normal(size=(n_frames, ny, nx, 2)), sigma=(1, 1, 1, 0))
    stim = mru.standardize_movie(stim)
    shifts, _ = mru.get_rf_shifts(1., 5., 1.)
    yy, xx = np.mgrid[:ny, :nx]
    srf = np.exp(-((yy - 4) ** 2 + (xx - 3) ** 2) / 3.)
    trf = np.zeros(shifts.size)
    trf[[2, 3, 4]] = [0.5, 1., 0.5]
    strfs = np.stack([trf[:, None, None, None] * srf[None, :, :, None] * np.array([1., 0.5]),
                      -trf[:, None, None, None] * srf[None, :, :, None] * np.array([0.3, 1.])])
    bases = (np.eye(shifts.size), np.eye(ny), np.eye(nx))
    feats = mru.compute_basis_features(stim, shifts, *bases)
    drive = feats @ strfs.reshape(2, -1).T
    responses = np.maximum(drive, 0) + noise * rng.normal(size=drive.shape)
    return feats, responses, strfs, bases


def _blocks(n_frames, n_rep=3, test_len=200):
    train = np.ones(n_frames, dtype=bool)
    starts = np.linspace(0, n_frames - test_len, n_rep).astype(int)
    tests = [np.arange(s, s + test_len) for s in starts]
    for t in tests:
        train[t] = False
    return train, tests


def _strf_cc(a, b):
    return np.corrcoef(a.ravel(), b.ravel())[0, 1]


def test_fit_movie_rfs_ridge_recovers_strfs():
    rng = np.random.default_rng(2)
    feats, responses, strfs, bases = _simulate(rng)
    # The test repeats are different segments here; reliability is low, but the RFs are well defined
    train, tests = _blocks(feats.shape[0])
    responses[:5, 0] = np.nan  # Invalid frames are ignored
    res = mru.fit_movie_rfs(feats, responses, train, tests, method='ridge', alphas_rel=np.logspace(-3, 2, 6),
                            n_eval_skip=5)
    assert res['weights'].shape == (2, 6, feats.shape[1]) and res['test_cc'].shape == (2, 6, 3)
    assert np.all(res['best_idx'] >= 0)
    for i in range(2):
        strf = mru.basis_to_strf(res['weights'][i, [res['best_idx'][i]]], *bases)[0]
        assert _strf_cc(strf, strfs[i]) > 0.8
        assert np.nanmean(res['test_cc'][i, res['best_idx'][i]]) > 0.5
    assert res['infos'] == [[], []]


def test_fit_movie_rfs_reliability_of_identical_repeats():
    rng = np.random.default_rng(3)
    feats = rng.normal(size=(400, 5)).astype(np.float32)
    responses = rng.normal(size=(400, 1))
    tests = [np.arange(0, 50), np.arange(200, 250)]
    responses[200:250] = responses[0:50]
    train = np.ones(400, dtype=bool)
    train[np.concatenate(tests)] = False
    res = mru.fit_movie_rfs(feats, responses, train, tests, method='ridge', alphas_rel=[1.])
    np.testing.assert_allclose(res['reliability'], 1.)


def test_fit_movie_rfs_rejects_unknown_method():
    with pytest.raises(ValueError):
        mru.fit_movie_rfs(np.zeros((10, 2)), np.zeros((10, 1)), np.ones(10, bool), [], method='lasso',
                          alphas_rel=[1.])


@pytest.mark.skipif(not HAS_JAX, reason='needs jax')
def test_fit_movie_rfs_group_lasso_recovers_strfs_and_zeroes_groups():
    rng = np.random.default_rng(4)
    feats, responses, strfs, bases = _simulate(rng, n_frames=2000)
    train, tests = _blocks(feats.shape[0])
    res = mru.fit_movie_rfs(feats, responses, train, tests, method='group_lasso', alphas_rel=np.logspace(-2, 0, 4),
                            n_eval_skip=5, group_size=2, solver_kw=dict(num_iters=2000))
    assert np.all(res['best_idx'] >= 0)
    for i in range(2):
        best = res['best_idx'][i]
        w = res['weights'][i, best]
        strf = mru.basis_to_strf(w[None], *bases)[0]
        assert _strf_cc(strf, strfs[i]) > 0.8
        # Groups (both colors of a basis function) are zero together
        groups = w.reshape(-1, 2)
        assert np.all((groups[:, 0] == 0) == (groups[:, 1] == 0))
        assert 0 < res['frac_nonzero'][i, best] < 1
        assert len(res['infos'][i]) == 4 and [d['alpha_idx'] for d in res['infos'][i]] == [0, 1, 2, 3]
    # The largest penalty (alpha_rel = 1) zeroes (almost) all weights
    assert np.all(res['frac_nonzero'][:, -1] < 0.05)


@pytest.mark.skipif(not HAS_JAX, reason='needs jax')
def test_group_lasso_with_x64_enabled():
    """rfest enables jax_enable_x64 globally: the FISTA loop must keep its carry types."""
    import jax
    from djimaging.utils.receptive_fields import group_lasso_glm as glm
    x64 = jax.config.jax_enable_x64
    try:
        jax.config.update('jax_enable_x64', True)
        rng = np.random.default_rng(5)
        x = rng.normal(size=(100, 4))
        y = np.maximum(x @ np.array([[1.], [0.], [-1.], [0.]]), 0) + 0.1
        weights, intercepts, infos = glm.fit_group_lasso_path(x, y, [0.1], group_size=2, num_iters=200)
        assert weights.shape == (1, 1, 4) and infos[0][0]['n_iter'] <= 200
    finally:
        jax.config.update('jax_enable_x64', x64)


def test_ridge_cache_reuses_decomposition():
    rng = np.random.default_rng(6)
    feats = rng.normal(size=(300, 5)).astype(np.float32)
    responses = rng.normal(size=(300, 2))
    train = np.ones(300, dtype=bool)
    train[:50] = False
    cache = {}
    res1 = mru.fit_movie_rfs(feats, responses, train, [np.arange(50)], 'ridge', [0.1, 1.], cache=cache)
    assert len(cache) == 1
    decomposition = next(iter(cache.values()))
    res2 = mru.fit_movie_rfs(feats, responses * 2, train, [np.arange(50)], 'ridge', [0.1, 1.], cache=cache)
    assert next(iter(cache.values())) is decomposition
    np.testing.assert_allclose(res1['weights'], res2['weights'], rtol=1e-6)  # responses are scaled by their std
    train[50] = False  # Other training frames: new decomposition
    mru.fit_movie_rfs(feats, responses, train, [np.arange(50)], 'ridge', [0.1, 1.], cache=cache)
    assert len(cache) == 1 and next(iter(cache.values())) is not decomposition


def test_spatial_smoothness_matrix_zero_for_planes_positive_for_bumps():
    basis_shape = (2, 5, 6, 2)
    q = mru.spatial_smoothness_matrix(basis_shape)
    n = int(np.prod(basis_shape))
    assert q.shape == (n, n)
    np.testing.assert_allclose((q - q.T).toarray(), 0.)
    yy, xx = np.meshgrid(np.arange(5), np.arange(6), indexing='ij')
    plane = np.broadcast_to((1. + 0.5 * yy - 2. * xx)[None, :, :, None], basis_shape).ravel()
    np.testing.assert_allclose(plane @ (q @ plane), 0., atol=1e-9)
    bump = np.zeros(basis_shape)
    bump[0, 2, 3, 1] = 1.
    # One interior weight: second differences 1, -2, 1 along y and along x, 6 each
    np.testing.assert_allclose(bump.ravel() @ (q @ bump.ravel()), 12.)
    # Fewer than 3 basis functions along an axis: no penalty along it
    assert mru.spatial_smoothness_matrix((1, 2, 2, 1)).nnz == 0


def test_ridge_path_with_smoothness_matches_direct_solution():
    rng = np.random.default_rng(7)
    basis_shape = (1, 3, 4, 1)
    x = rng.normal(size=(300, 12)) @ rng.normal(size=(12, 12))
    y = rng.normal(size=(300, 2))
    weights, intercepts = mru.ridge_path(x, y, [0.1, 1.], smooth_rel=2., basis_shape=basis_shape)
    xc, yc = x - x.mean(axis=0), y - y.mean(axis=0)
    cov = xc.T @ xc / 300
    lam_scale = np.trace(cov) / 12
    q = mru.spatial_smoothness_matrix(basis_shape).toarray()
    w = np.linalg.solve(cov + lam_scale * (1. * np.eye(12) + 2. * q), xc.T @ yc / 300)
    np.testing.assert_allclose(weights[:, 1].T, w, rtol=1e-8, atol=1e-10)
    with pytest.raises(ValueError, match='basis_shape'):
        mru.ridge_path(x, y, [1.], smooth_rel=1.)


def test_smoothness_makes_ridge_strfs_smoother():
    rng = np.random.default_rng(8)
    feats, responses, strfs, bases = _simulate(rng, noise=1.)
    train, tests = _blocks(feats.shape[0])
    basis_shape = (bases[0].shape[1], bases[1].shape[1], bases[2].shape[1], 2)
    q = mru.spatial_smoothness_matrix(basis_shape)
    rough = []
    for smooth_rel in (0., 1.):
        res = mru.fit_movie_rfs(feats, responses, train, tests, 'ridge', [0.01], smooth_rel=smooth_rel,
                                basis_shape=basis_shape)
        w = res['weights'][:, 0]
        rough.append(np.einsum('ij,ij->i', w, (q @ w.T).T) / np.sum(w ** 2, axis=1))
    assert np.all(rough[1] < 0.5 * rough[0])


def test_fit_movie_rfs_field_selection_uses_one_penalty():
    rng = np.random.default_rng(9)
    feats, responses, strfs, bases = _simulate(rng, noise=1.)
    train, tests = _blocks(feats.shape[0])
    alphas = np.logspace(-3, 2, 6)
    res_roi = mru.fit_movie_rfs(feats, responses, train, tests, 'ridge', alphas)
    res = mru.fit_movie_rfs(feats, responses, train, tests, 'ridge', alphas, alpha_selection='field')
    cc_mean = np.nanmean(res['test_cc'], axis=2)
    assert np.all(res['best_idx'] == np.argmax(cc_mean.mean(axis=0)))
    np.testing.assert_array_equal(res_roi['best_idx'], np.argmax(cc_mean, axis=1))
    np.testing.assert_allclose(res['weights'], res_roi['weights'])  # selection only
    with pytest.raises(ValueError, match='alpha_selection'):
        mru.fit_movie_rfs(feats, responses, train, tests, 'ridge', alphas, alpha_selection='best')


def test_fit_movie_rfs_field_selection_falls_back_for_invalid_responses():
    rng = np.random.default_rng(10)
    feats = rng.normal(size=(400, 4))
    responses = np.stack([feats @ [1., 0., 0., 0.], feats @ [0., 1., 0., 0.], np.ones(400)], axis=1)
    responses[:, :2] += 0.1 * rng.normal(size=(400, 2))
    train = np.ones(400, bool)
    train[:100] = False
    res = mru.fit_movie_rfs(feats, responses, train, [np.arange(50), np.arange(50, 100)], 'ridge', [0.1, 1.],
                            alpha_selection='field')
    assert res['best_idx'][0] == res['best_idx'][1] >= 0
    assert res['best_idx'][2] == -1  # constant response: no valid test cc


def test_ridge_cache_depends_on_smoothness():
    rng = np.random.default_rng(11)
    feats = rng.normal(size=(300, 8)).astype(np.float32)
    responses = rng.normal(size=(300, 1))
    train = np.ones(300, dtype=bool)
    train[:50] = False
    cache = {}
    kw = dict(basis_shape=(1, 2, 4, 1))
    res0 = mru.fit_movie_rfs(feats, responses, train, [np.arange(50)], 'ridge', [0.1], cache=cache, **kw)
    res1 = mru.fit_movie_rfs(feats, responses, train, [np.arange(50)], 'ridge', [0.1], cache=cache, smooth_rel=1.,
                             **kw)
    assert len(cache) == 1 and next(iter(cache))[1] == 1.
    assert not np.allclose(res0['weights'], res1['weights'])


@pytest.mark.skipif(not HAS_JAX, reason='needs jax')
def test_group_lasso_smoothness_operator_matches_matrix():
    from djimaging.utils.receptive_fields import group_lasso_glm as glm
    basis_shape = (3, 4, 5, 2)
    rng = np.random.default_rng(12)
    w = rng.normal(size=(int(np.prod(basis_shape)), 3)).astype(np.float32)
    q = mru.spatial_smoothness_matrix(basis_shape)
    qw = glm._apply_smoothness(w, mru.second_difference_penalty(4).astype(np.float32),
                               mru.second_difference_penalty(5).astype(np.float32), basis_shape)
    np.testing.assert_allclose(np.asarray(qw), q @ w, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not HAS_JAX, reason='needs jax')
def test_group_lasso_with_smoothness_converges_to_smoother_strfs():
    rng = np.random.default_rng(13)
    feats, responses, strfs, bases = _simulate(rng, n_frames=2000, noise=1.)
    train, tests = _blocks(feats.shape[0])
    basis_shape = (bases[0].shape[1], bases[1].shape[1], bases[2].shape[1], 2)
    q = mru.spatial_smoothness_matrix(basis_shape)
    rough = []
    for smooth_rel in (0., 1.):
        res = mru.fit_movie_rfs(feats, responses, train, tests, 'group_lasso', [0.01], group_size=2,
                                solver_kw=dict(num_iters=3000), smooth_rel=smooth_rel, basis_shape=basis_shape)
        assert all(d['converged'] for inf in res['infos'] for d in inf)
        w = res['weights'][:, 0]
        rough.append(np.einsum('ij,ij->i', w, (q @ w.T).T) / np.sum(w ** 2, axis=1))
        groups = w.reshape(2, -1, 2)  # groups are still zero together
        assert np.all((groups[..., 0] == 0) == (groups[..., 1] == 0))
    assert np.all(rough[1] < 0.5 * rough[0])
    with pytest.raises(ValueError, match='basis_shape'):
        mru.fit_movie_rfs(feats, responses, train, tests, 'group_lasso', [0.01], group_size=2, smooth_rel=1.)
