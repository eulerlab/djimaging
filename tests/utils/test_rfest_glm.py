import numpy as np
import pytest

pytest.importorskip('rfest')

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from djimaging.utils.receptive_fields import rfest_glm  # noqa: E402
from djimaging.utils.receptive_fields.rfest_glm import (  # noqa: E402
    GLM, _ModelConfig, _best_index, _cost, _new_history, _score, _tree_stack, _tree_take, _update_params,
    apply_nonlinearity, basis_projections_to_device, cpu_device, gpu_available, optimize_many)


# ----------------------------------------------------------------------------------------------------------------------
# Device helpers
# ----------------------------------------------------------------------------------------------------------------------

def test_gpu_available_is_bool():
    assert isinstance(gpu_available(), bool)


def test_cpu_device_places_arrays_on_cpu():
    with cpu_device():
        x = jnp.ones(3)
    assert all(d.platform == 'cpu' for d in x.devices())


def test_basis_projections_to_device_keeps_structure_and_dtype():
    bp = {4: {'stimulus': np.arange(6.).reshape(3, 2)}, 5: {'a': [[1, 2]], 'b': np.ones((1, 1), dtype=int)}}
    out = basis_projections_to_device(bp, dtype=np.float32)
    assert set(out) == {4, 5} and set(out[5]) == {'a', 'b'}
    assert isinstance(out[4]['stimulus'], jax.Array)
    assert out[4]['stimulus'].dtype == jnp.float32 and out[5]['b'].dtype == jnp.float32
    np.testing.assert_array_equal(np.asarray(out[4]['stimulus']), bp[4]['stimulus'])


# ----------------------------------------------------------------------------------------------------------------------
# apply_nonlinearity
# ----------------------------------------------------------------------------------------------------------------------

X_NL = np.array([-3., -0.5, 0., 0.5, 3.])


def _sigmoid(x):
    return 1. / (1. + np.exp(-x))


@pytest.mark.parametrize('kind, expected', [
    ('softplus', np.log1p(np.exp(X_NL))),
    ('exponential', np.exp(X_NL)),
    ('softmax', 100. * np.exp(X_NL) / np.exp(X_NL).sum()),
    ('sigmoid', _sigmoid(X_NL)),
    ('sigmoid_shifted', _sigmoid(X_NL - 1.)),
    ('tanh', np.tanh(X_NL)),
    ('relu', np.maximum(X_NL, 0.)),
    ('leaky_relu', np.where(X_NL > 0, X_NL, 0.01 * X_NL)),
    ('selu', 1.0507009873554805 * np.where(X_NL > 0, X_NL, 1.6732632423543772 * (np.exp(X_NL) - 1.))),
    ('swish', X_NL * _sigmoid(X_NL)),
    ('elu', np.where(X_NL > 0, X_NL, np.exp(X_NL) - 1.)),
    ('none', X_NL),
    ('identity', X_NL),
])
def test_apply_nonlinearity_matches_definition(kind, expected):
    out = np.asarray(apply_nonlinearity(jnp.asarray(X_NL), kind))
    assert out.shape == X_NL.shape
    np.testing.assert_allclose(out, expected, rtol=1e-6, atol=1e-12)


def test_apply_nonlinearity_softmax_sums_to_100_for_2d_input():
    x = jnp.asarray(np.random.default_rng(0).normal(size=(4, 1)))
    assert float(apply_nonlinearity(x, 'softmax').sum()) == pytest.approx(100.)


def test_apply_nonlinearity_unknown_kind_raises():
    with pytest.raises(ValueError, match='not supported'):
        apply_nonlinearity(jnp.zeros(2), 'cubic')


def test_glm_fnl_delegates_to_apply_nonlinearity():
    np.testing.assert_allclose(np.asarray(GLM().fnl(jnp.asarray(X_NL), kind='tanh')), np.tanh(X_NL))


@pytest.mark.xfail(strict=True, reason="BUG: softplus = log(1 + exp(x)) overflows to inf for large x and "
                                       "underflows to 0 for very negative x")
def test_apply_nonlinearity_softplus_is_numerically_stable():
    x = jnp.asarray([-50., 0., 800.])
    out = np.asarray(apply_nonlinearity(x, 'softplus'))
    np.testing.assert_allclose(out, [np.exp(-50.), np.log(2.), 800.], rtol=1e-10)
    grad = np.asarray(jax.vmap(jax.grad(lambda v: apply_nonlinearity(v, 'softplus')))(x))
    np.testing.assert_allclose(grad, _sigmoid(np.array([-50., 0., 800.])), rtol=1e-10)


@pytest.mark.xfail(strict=True, reason="BUG: softmax exponentiates without subtracting the max and overflows")
def test_apply_nonlinearity_softmax_is_numerically_stable():
    x = jnp.asarray([1000., 1000., 999.])
    expected = 100. * np.exp([1., 1., 0.]) / np.exp([1., 1., 0.]).sum()
    np.testing.assert_allclose(np.asarray(apply_nonlinearity(x, 'softmax')), expected, rtol=1e-10)


# ----------------------------------------------------------------------------------------------------------------------
# _score and _cost
# ----------------------------------------------------------------------------------------------------------------------

def test_score_metrics_match_numpy():
    rng = np.random.default_rng(1)
    y = rng.normal(size=50)
    y_pred = 0.5 * y + rng.normal(size=50)
    yj, pj = jnp.asarray(y), jnp.asarray(y_pred)
    assert float(_score(yj, pj, 'mse')) == pytest.approx(np.mean((y - y_pred) ** 2))
    assert float(_score(yj, pj, 'corrcoef')) == pytest.approx(np.corrcoef(y, y_pred)[0, 1])
    r2 = 1. - np.sum((y - y_pred) ** 2) / np.sum((y - y.mean()) ** 2)
    assert float(_score(yj, pj, 'r2')) == pytest.approx(r2)


def test_score_perfect_and_scaled_predictions():
    y = jnp.asarray([1., 2., 4., 3.])
    assert float(_score(y, y, 'mse')) == 0.
    assert float(_score(y, y, 'r2')) == pytest.approx(1.)
    # Correlation is invariant to positive affine transforms, flips sign for negative ones.
    assert float(_score(y, 3. * y + 7., 'corrcoef')) == pytest.approx(1.)
    assert float(_score(y, -y, 'corrcoef')) == pytest.approx(-1.)
    # Predicting the mean gives r2 = 0.
    assert float(_score(y, jnp.full(4, y.mean()), 'r2')) == pytest.approx(0.)


def test_score_unknown_metric_raises():
    with pytest.raises(NotImplementedError):
        _score(jnp.ones(3), jnp.ones(3), 'gcv')


def _cfg(distr='gaussian', alpha=0.5, fit_intercept=False, fit_R=False, output_nonlinearity='none',
         filter_nonlinearity='none'):
    return _ModelConfig(filter_names=('stimulus',), filter_nonlinearity=(('stimulus', filter_nonlinearity),),
                        output_nonlinearity=output_nonlinearity, distr=distr, fit_intercept=fit_intercept,
                        fit_R=fit_R, alpha=alpha, dtype=jnp.float64)


def _cost_data(n=20, seed=2):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    w = np.array([[0.3], [-0.2], [0.1]])
    p = {'stimulus': jnp.asarray(w)}
    fixed = {'intercept': {'stimulus': 0., 'global': 0.5}, 'R': {'global': 2.}}
    return X, w, p, {'stimulus': jnp.asarray(X)}, fixed


def test_forwardpass_uses_fixed_or_fitted_intercept_and_gain():
    X, w, p, inputs, fixed = _cost_data()
    expected_fixed = 2. * ((X @ w).ravel() + 0.5)
    np.testing.assert_allclose(np.asarray(rfest_glm._forwardpass(p, inputs, fixed, _cfg())), expected_fixed)

    p_fit = dict(p, intercept={'stimulus': 0.1, 'global': -0.2}, R={'global': 3.})
    expected_fit = 3. * ((X @ w).ravel() + 0.1 - 0.2)
    out = rfest_glm._forwardpass(p_fit, inputs, fixed, _cfg(fit_intercept=True, fit_R=True))
    np.testing.assert_allclose(np.asarray(out), expected_fit)


def test_forwardpass_applies_filter_and_output_nonlinearities():
    X, w, p, inputs, fixed = _cost_data()
    cfg = _cfg(filter_nonlinearity='exponential', output_nonlinearity='relu')
    expected = 2. * np.maximum(np.exp((X @ w).ravel()) + 0.5, 0.)
    np.testing.assert_allclose(np.asarray(rfest_glm._forwardpass(p, inputs, fixed, cfg)), expected)


def test_cost_gaussian_is_mse_and_penalty_is_added():
    X, w, p, inputs, fixed = _cost_data()
    y = np.linspace(0, 1, X.shape[0])
    r = 2. * ((X @ w).ravel() + 0.5)
    mse = np.mean((y - r) ** 2)
    assert float(_cost(p, inputs, jnp.asarray(y), fixed, 0.1, _cfg(), penalize=False)) == pytest.approx(mse)

    alpha, beta = 0.5, 0.1
    penalty = beta * ((1 - alpha) * np.linalg.norm(w.ravel(), 2) + alpha * np.linalg.norm(w.ravel(), 1))
    cost = _cost(p, inputs, jnp.asarray(y), fixed, beta, _cfg(alpha=alpha), penalize=True)
    assert float(cost) == pytest.approx(mse + penalty)
    assert np.ndim(cost) == 0


def test_cost_poisson_is_normalized_by_number_of_samples():
    X, w, p, inputs, fixed = _cost_data()
    y = np.arange(X.shape[0]) % 3
    r = np.exp(np.random.default_rng(3).normal(size=X.shape[0]))
    expected = (np.sum(r) - np.log(r) @ y) / y.size
    cost = _cost(p, inputs, jnp.asarray(y, dtype=float), fixed, 0., _cfg(distr='poisson'), penalize=False,
                 precomputed=jnp.asarray(r))
    assert float(cost) == pytest.approx(expected)


def test_cost_precomputed_prediction_is_used():
    X, w, p, inputs, fixed = _cost_data()
    y = jnp.zeros(X.shape[0])
    cost = _cost(p, inputs, y, fixed, 0., _cfg(), penalize=False, precomputed=jnp.ones(X.shape[0]))
    assert float(cost) == pytest.approx(1.)


def test_cost_unknown_distribution_raises():
    X, w, p, inputs, fixed = _cost_data()
    with pytest.raises(NotImplementedError):
        _cost(p, inputs, jnp.zeros(X.shape[0]), fixed, 0., _cfg(distr='binomial'), penalize=False)


# ----------------------------------------------------------------------------------------------------------------------
# _best_index
# ----------------------------------------------------------------------------------------------------------------------

def _history(**values):
    n = len(next(iter(values.values())))
    history = _new_history(n)
    for k, v in values.items():
        history[k][:] = v
    return history


def test_new_history_is_nan():
    history = _new_history(4)
    assert set(history) == {'cost_train', 'cost_dev', 'metric_train', 'metric_dev'}
    assert all(v.shape == (4,) and np.all(np.isnan(v)) for v in history.values())


def test_best_index_costs_are_minimized_up_to_stop_iteration():
    history = _history(cost_train=[5., 3., 4., 1., 0.], cost_dev=[5., 2., 3., 4., 0.])
    assert _best_index(history, 3, None, 'best_train_cost', 'corrcoef', 2) == 3
    assert _best_index(history, 3, None, 'best_dev_cost', 'corrcoef', 2) == 1
    # The iteration `i` itself is included, later iterations are not.
    assert _best_index(history, 4, None, 'best_dev_cost', 'corrcoef', 2) == 4
    assert _best_index(history, 0, None, 'best_dev_cost', 'corrcoef', 2) == 0


@pytest.mark.parametrize('metric, expected', [('corrcoef', 2), ('r2', 2), ('mse', 1), ('gcv', 1)])
def test_best_index_metric_direction(metric, expected):
    values = [0.5, 0.1, 0.9, 0.3, 0.95]
    history = _history(metric_train=values, metric_dev=values)
    assert _best_index(history, 3, None, 'best_dev_metric', metric, 2) == expected
    assert _best_index(history, 3, None, 'best_train_metric', metric, 2) == expected


def test_best_index_ties_return_first_iteration():
    history = _history(cost_train=[2., 1., 1., 1.], metric_dev=[0.5, 0.7, 0.7, 0.1])
    assert _best_index(history, 3, None, 'best_train_cost', 'corrcoef', 1) == 1
    assert _best_index(history, 3, None, 'best_dev_metric', 'corrcoef', 1) == 1


def test_best_index_last(capsys):
    history = _new_history(30)
    assert _best_index(history, 20, 'train_stop', 'last', 'corrcoef', 5) == 20
    assert _best_index(history, 20, 'maxiter_stop', 'last', 'corrcoef', 5) == 20
    # After a dev stop, the model before the `tolerance` increasing dev costs is returned.
    assert _best_index(history, 20, 'dev_stop', 'last', 'corrcoef', 5) == 15
    assert capsys.readouterr().out == ''
    assert _best_index(history, 20, 'train_stop', 'unknown', 'corrcoef', 5) == 20
    assert 'Fallback to `last`' in capsys.readouterr().out


def test_best_index_returns_python_int():
    history = _history(cost_train=[3., 1., 2.])
    assert type(_best_index(history, 2, None, 'best_train_cost', 'mse', 1)) is int


# ----------------------------------------------------------------------------------------------------------------------
# Pytree helpers
# ----------------------------------------------------------------------------------------------------------------------

def test_tree_stack_and_take_roundtrip():
    trees = [{'w': np.full((2, 1), k), 'intercept': {'global': float(k)}} for k in range(3)]
    stacked = _tree_stack(trees, jnp.float32)
    assert stacked['w'].shape == (3, 2, 1) and stacked['w'].dtype == jnp.float32
    assert stacked['intercept']['global'].shape == (3,)
    for k in range(3):
        tree = _tree_take(stacked, k)
        np.testing.assert_array_equal(np.asarray(tree['w']), trees[k]['w'])
        assert float(tree['intercept']['global']) == k


def test_tree_take_tuple_index():
    tree = {'w': jnp.arange(24.).reshape(2, 3, 4)}
    np.testing.assert_array_equal(np.asarray(_tree_take(tree, (slice(None), 1))['w']),
                                  np.arange(24.).reshape(2, 3, 4)[:, 1])


def test_update_params_replaces_only_selected_models():
    n_models, chunk = 3, 4
    old = {'w': jnp.zeros((n_models, 2)), 'g': jnp.zeros(n_models)}
    chunk_params = {'w': jnp.arange(n_models * chunk * 2.).reshape(n_models, chunk, 2),
                    'g': jnp.arange(n_models * chunk * 1.).reshape(n_models, chunk)}
    update = np.array([True, False, True])
    idx = np.array([3, 1, 0])
    new = _update_params(old, chunk_params, update, idx)
    np.testing.assert_array_equal(np.asarray(new['w'][0]), np.asarray(chunk_params['w'][0, 3]))
    np.testing.assert_array_equal(np.asarray(new['w'][1]), [0., 0.])
    np.testing.assert_array_equal(np.asarray(new['w'][2]), np.asarray(chunk_params['w'][2, 0]))
    np.testing.assert_array_equal(np.asarray(new['g']), [3., 0., 8.])


def test_update_params_without_update_returns_old_object():
    old = {'w': jnp.zeros((2, 1))}
    assert _update_params(old, {'w': jnp.ones((2, 3, 1))}, np.zeros(2, dtype=bool), np.zeros(2, dtype=int)) is old


# ----------------------------------------------------------------------------------------------------------------------
# GLM
# ----------------------------------------------------------------------------------------------------------------------

def _data(n=120, n_features=3, seed=0, noise=0.05):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_features))
    w = np.array([0.8, -0.5, 0.3])[:n_features]
    y = X @ w + 0.2 + noise * rng.normal(size=n)
    return X, w, y


def _glm(X, X_dev=None, distr='gaussian', **kwargs):
    model = GLM(distr=distr, **kwargs)
    model.add_design_matrix(X, dims=X.shape[-1] if X.ndim > 1 else 1, is_design_matrix=True, burn_in=0, kind='train')
    if X_dev is not None:
        model.add_design_matrix(X_dev, is_design_matrix=True, kind='dev', name='stimulus')
    return model


@pytest.mark.xfail(strict=True, reason="BUG: _initialize_mle slices the MLE vector without skipping the global "
                                       "intercept, so filter weights are shifted by one")
def test_glm_mle_recovers_linear_filter():
    X, w, y = _data()
    model = _glm(X)
    model.initialize(y=y, method='mle', compute_ci=False)
    np.testing.assert_allclose(np.asarray(model.w['mle']['stimulus']).ravel(), w, atol=0.03)
    # Intercepts of the filter and the global one are not identifiable separately, only their sum.
    total = float(model.intercept['mle']['global']) + float(np.squeeze(model.intercept['mle']['stimulus']))
    assert total == pytest.approx(0.2, abs=0.03)
    assert np.std(np.asarray(model.y_pred['mle']['train']) - y) < 0.1


def test_glm_1d_design_matrix_is_a_column():
    X, w, y = _data(n_features=1)
    model = _glm(X[:, 0])
    assert model.X['train']['stimulus'].shape == (X.shape[0], 1)


def test_compute_mle_empty_training_set_raises():
    X, w, y = _data(n=10)
    model = GLM(distr='gaussian')
    model.add_design_matrix(X, dims=3, is_design_matrix=True, burn_in=10)
    with pytest.raises(ValueError, match='empty'):
        model.compute_mle(y)


def test_initialize_unknown_method_raises():
    X, w, y = _data()
    with pytest.raises(ValueError, match='not supported'):
        _glm(X).initialize(y=y, method='zeros')


def test_initialize_mle_empty_dev_set_raises():
    X, w, y = _data()
    model = _glm(X, X_dev=X[:5])
    model.burn_in = 0
    with pytest.raises(ValueError, match='Dev set is empty'):
        model.initialize(y={'train': y, 'dev': np.zeros(0)}, method='mle', compute_ci=False)


def test_initialize_random_is_reproducible_and_fixes_intercept():
    X, w, y = _data()
    m1, m2 = _glm(X), _glm(X)
    m1.initialize(method='random', random_seed=3, fit_intercept=False)
    m2.initialize(method='random', random_seed=3, fit_intercept=False)
    np.testing.assert_array_equal(np.asarray(m1.p0['stimulus']), np.asarray(m2.p0['stimulus']))
    assert 'intercept' not in m1.p0 and 'R' not in m1.p0
    assert m1._fixed_params() == {'intercept': {'stimulus': 0., 'global': 0.}, 'R': {'global': 1.}}


def _fit_kwargs(**kwargs):
    kw = dict(num_iters=60, alpha=0., beta=0., metric='corrcoef', step_size=0.05, tolerance=5, verbose=0,
              min_iters=10, early_stopping=False)
    kw.update(kwargs)
    return kw


def test_fit_from_random_init_recovers_filter():
    X, w, y = _data()
    model = _glm(X)
    model.initialize(method='random', random_seed=1, compute_ci=False, fit_R=True)
    model.fit(y=y, **_fit_kwargs(num_iters=400, tolerance=0))
    assert model.train_stop == 'maxiter_stop'
    assert model.best_iteration == int(np.argmin(model.cost_train))
    assert len(model.cost_train) == 400
    assert np.corrcoef(np.asarray(model.y_pred['opt']['train']), y)[0, 1] > 0.99
    assert set(model.R['opt']) == {'global'}


def test_fit_with_num_iters_not_multiple_of_chunk_stops_at_num_iters():
    X, w, y = _data()
    model = _glm(X)
    model.initialize(y=y, method='mle', compute_ci=False)
    model.fit(y=y, **_fit_kwargs(num_iters=30, tolerance=0))
    assert len(model.cost_train) == 30 and model.train_stop == 'maxiter_stop'
    assert model.best_iteration < 30


def test_fit_without_y_requires_stored_train_response():
    X, w, y = _data()
    model = _glm(X)
    model.initialize(method='random', compute_ci=False)
    with pytest.raises(ValueError, match='No `y`'):
        model.fit(y=None, **_fit_kwargs())


def test_optimize_return_last_after_dev_stop(capsys):
    X, w, y = _data(n=160)
    model = _glm(X[:120], X_dev=X[120:])
    y_dict = {'train': y[:120], 'dev': y[120:]}
    model.initialize(y=y_dict, method='mle', compute_ci=False)
    model.y_pred['opt'] = {}
    # A large step size makes the dev cost increase monotonically away from the MLE.
    model.alpha, model.beta, model.metric = 0., 0., 'mse'
    p = model.optimize(model.p0, num_iters=100, metric='mse', step_size=0.5, tolerance=3, verbose=10,
                       return_model='last', min_iters=3, early_stopping=True)
    assert model.train_stop in ('dev_stop', 'train_stop')
    i = len(model.cost_train) - 1
    expected_best = i - 3 if model.train_stop == 'dev_stop' else i
    assert model.best_iteration == expected_best
    params = jax.tree_util.tree_map(lambda x: x[expected_best % 25], model.all_params[expected_best // 25])
    np.testing.assert_array_equal(np.asarray(p['stimulus']), np.asarray(params['stimulus']))
    assert 'Stop at' in capsys.readouterr().out


def test_check_stop_train_and_dev_criteria():
    n = 50
    history = _new_history(n)
    history['cost_train'][:] = 1.
    history['cost_dev'][:] = np.arange(n, dtype=float)
    kw = dict(num_iters=n, has_dev=True, tolerance=3, min_iters=5, atol=1e-5, verbose=0, time_elapsed=0.)
    # Dev cost increases monotonically: dev stop at the first iteration after min_iters.
    assert GLM._check_stop(history, 0, early_stopping=True, **kw) == (6, 'dev_stop')
    # Without early stopping the dev criterion is ignored, the flat train cost stops.
    assert GLM._check_stop(history, 0, early_stopping=False, **kw) == (6, 'train_stop')
    # tolerance = 0 disables early stopping.
    assert GLM._check_stop(history, 0, early_stopping=True, **dict(kw, tolerance=0)) is None
    # Decreasing train cost does not stop.
    history['cost_train'][:] = -np.arange(n, dtype=float)
    assert GLM._check_stop(history, 0, early_stopping=False, **kw) is None
    # Only iterations up to num_iters are checked.
    assert GLM._check_stop(history, 25, early_stopping=False, **dict(kw, num_iters=30)) is None


def test_fit_hps_selects_best_hyperparameters_and_warm_starts():
    X, w, y = _data(n=160, noise=0.3)
    model = _glm(X[:120], X_dev=X[120:])
    y_dict = {'train': y[:120], 'dev': y[120:]}
    model.initialize(y=y_dict, method='mle', compute_ci=False)
    metrics = model.fit_hps(y=y_dict, num_iters=50, metric='mse', step_size=0.01, step_size_finetune=0.005,
                            tolerance=0, min_iters=10, alphas=(0.,), betas=(0., 50.), verbose=1)
    assert metrics.shape == (2,)
    best = int(np.argmin(metrics))  # mse: lower is better
    assert (model.alpha, model.beta) == ((0., 0.), (0., 50.))[best]
    assert model.metric_dev_opt == metrics[best]
    np.testing.assert_array_equal(np.asarray(model.p['opt']['stimulus']),
                                  np.asarray(model.p['hp_opt'][f'set_{best}']['stimulus']))


def test_fit_hps_requires_dev_set():
    X, w, y = _data()
    model = _glm(X)
    model.initialize(y=y, method='mle', compute_ci=False)
    with pytest.raises(AssertionError):
        model.fit_hps(y={'train': y}, num_iters=25)


@pytest.mark.xfail(strict=True, reason="BUG: predict of a design matrix without spline basis looks up a "
                                       "non-existent spline basis and raises KeyError")
def test_predict_with_design_matrix_matches_forwardpass():
    X, w, y = _data()
    model = _glm(X)
    model.initialize(y=y, method='mle', compute_ci=False)
    model.fit(y=y, **_fit_kwargs(num_iters=25, tolerance=0))
    np.testing.assert_allclose(np.asarray(model.predict(X)), np.asarray(model.y_pred['opt']['train']), rtol=1e-10)
    np.testing.assert_allclose(np.asarray(model.predict({'stimulus': X})), np.asarray(model.y_pred['opt']['train']))


# Projected design matrices (spline basis) ---------------------------------------------------------------------------

def _projected_models(n=100, dims=6, df=4, seed=0, n_models=2, distr='gaussian', n_train=None):
    from rfest.splines import build_spline_matrix
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, dims))
    S = np.asarray(build_spline_matrix(dims=[dims], df=[df], smooth='cr', dtype=jnp.float64))
    XS = X @ S
    ys = [X @ (S @ rng.normal(size=df)) + 0.1 * rng.normal(size=n) for _ in range(n_models)]
    ref = GLM(distr=distr)
    n_train = n if n_train is None else n_train
    ref.add_design_matrix(XS[:n_train], dims=dims, df=df, smooth='cr', is_design_matrix=True, is_projected=True,
                          burn_in=0)
    if n_train < n:
        ref.add_design_matrix(XS[n_train:], is_design_matrix=True, is_projected=True, kind='dev', name='stimulus')
    models = [ref]
    for _ in range(n_models - 1):
        m = GLM(distr=distr)
        m.share_design_matrices(ref)
        models.append(m)
    return X, XS, S, ys, models


def test_projected_design_matrix_matches_unprojected():
    X, XS, S, ys, (model,) = _projected_models(n_models=1)
    unproj = GLM(distr='gaussian')
    unproj.add_design_matrix(X, dims=6, df=4, smooth='cr', is_design_matrix=True, burn_in=0)
    np.testing.assert_allclose(np.asarray(model.XS['train']['stimulus']), np.asarray(unproj.XS['train']['stimulus']))
    np.testing.assert_allclose(np.asarray(model.S['stimulus']), np.asarray(unproj.S['stimulus']))
    assert model.X['train']['stimulus'] is None and model.n_features['stimulus'] == 4


def test_projected_design_matrix_errors():
    XS = np.ones((10, 4))
    with pytest.raises(AssertionError):
        GLM().add_design_matrix(XS, dims=6, df=4, smooth='cr', is_projected=True)
    with pytest.raises(ValueError, match='smooth'):
        GLM().add_design_matrix(XS, dims=6, df=4, is_design_matrix=True, is_projected=True)
    with pytest.raises(ValueError, match='No spline basis'):
        GLM().add_design_matrix(XS, dims=6, df=4, smooth='cr', is_design_matrix=True, is_projected=True, kind='dev')


def test_projected_design_matrix_on_device_is_kept_on_device():
    XS = jnp.ones((10, 4))
    model = GLM()
    model.add_design_matrix(XS, dims=6, df=4, smooth='cr', is_design_matrix=True, is_projected=True, burn_in=2)
    assert isinstance(model.XS['train']['stimulus'], jax.Array)
    assert model.XS['train']['stimulus'].shape == (8, 4)


def test_share_design_matrices_shares_arrays():
    X, XS, S, ys, (ref, other) = _projected_models()
    assert other.XS['train']['stimulus'] is ref.XS['train']['stimulus']
    assert other.filter_names == ref.filter_names and other.filter_names is not ref.filter_names
    assert other.burn_in == ref.burn_in


def test_predict_projected_matches_predict():
    X, XS, S, ys, (model,) = _projected_models(n_models=1)
    model.initialize(y=ys[0], method='mle', compute_ci=False)
    model.fit(y=ys[0], **_fit_kwargs(num_iters=25, tolerance=0))
    y1 = np.asarray(model.predict_projected({'stimulus': jnp.asarray(XS)}))
    y2 = np.asarray(model.predict(XS, is_projected=True))
    np.testing.assert_allclose(y1, y2, rtol=1e-10)
    np.testing.assert_allclose(y1, np.asarray(model.forwardpass(model.p['opt'], 'train')), rtol=1e-10)


@pytest.mark.parametrize('return_model', ['best_train_cost', 'best_train_metric'])
def test_optimize_many_matches_single_optimization(return_model):
    X, XS, S, ys, models = _projected_models(n_models=2)
    singles = []
    for y in ys:
        m = GLM(distr='gaussian')
        m.share_design_matrices(models[0])
        singles.append(m)
    for m, y in zip(models + singles, ys + ys):
        m.initialize(y=y, method='random', random_seed=5, compute_ci=False)
    kw = _fit_kwargs(num_iters=60, step_size=0.05, tolerance=4, min_iters=30, return_model=return_model)
    rfest_glm.fit_many(models, ys, **kw)
    for m, y in zip(singles, ys):
        m.fit(y=y, **kw)
    for m_many, m_single in zip(models, singles):
        assert m_many.best_iteration == m_single.best_iteration
        assert m_many.train_stop == m_single.train_stop
        assert m_many.all_params is None
        np.testing.assert_allclose(np.asarray(m_many.p['opt']['stimulus']),
                                   np.asarray(m_single.p['opt']['stimulus']), rtol=1e-8, atol=1e-10)


def test_optimize_many_with_dev_and_early_stop_matches_single():
    X, XS, S, ys, models = _projected_models(n=140, n_models=2, n_train=100)
    singles = []
    for _ in ys:
        m = GLM(distr='gaussian')
        m.share_design_matrices(models[0])
        singles.append(m)
    y_dicts = [{'train': y[:100], 'dev': y[100:]} for y in ys]
    for m, y in zip(models + singles, y_dicts + y_dicts):
        # Random init: at the MLE the gradient is ~0 and Adam's first step direction is decided by round-off.
        m.initialize(y=y, method='random', random_seed=5, compute_ci=False)
    kw = _fit_kwargs(num_iters=100, step_size=0.1, tolerance=3, min_iters=5, early_stopping=True,
                     return_model='best_dev_metric', metric='r2')
    rfest_glm.fit_many(models, y_dicts, **kw)
    for m, y in zip(singles, y_dicts):
        m.fit(y=y, **kw)
    for m_many, m_single in zip(models, singles):
        assert m_many.best_iteration == m_single.best_iteration
        assert m_many.train_stop == m_single.train_stop
        assert m_many.metric_dev_opt == pytest.approx(m_single.metric_dev_opt)
        np.testing.assert_allclose(np.asarray(m_many.p['opt']['stimulus']),
                                   np.asarray(m_single.p['opt']['stimulus']), rtol=1e-8, atol=1e-10)


def test_fit_hps_many_returns_metrics_per_model():
    X, XS, S, ys, models = _projected_models(n=140, n_models=2, n_train=100)
    y_dicts = [{'train': y[:100], 'dev': y[100:]} for y in ys]
    for m, y in zip(models, y_dicts):
        m.initialize(y=y, method='mle', compute_ci=False)
    metrics = rfest_glm.fit_hps_many(models, y_dicts, num_iters=25, metric='corrcoef', tolerance=0, min_iters=5,
                                     alphas=(0.5,), betas=(0., 1.), verbose=1)
    assert metrics.shape == (2, 2)
    for k, m in enumerate(models):
        assert m.metric_dev_opt == metrics[k].max()


def test_optimize_many_rejects_last_and_unshared_inputs():
    X, XS, S, ys, models = _projected_models(n_models=2)
    for m, y in zip(models, ys):
        m.initialize(y=y, method='mle', compute_ci=False)
        m.y['train'] = y
        m.alpha, m.beta = 0., 0.
    kw = dict(num_iters=25, metric='corrcoef', step_size=0.01, tolerance=0, verbose=0)
    with pytest.raises(NotImplementedError):
        optimize_many(models, [m.p0 for m in models], return_model='last', **kw)
    with pytest.raises(AssertionError):
        optimize_many(models, [m.p0 for m in models], return_model='best_dev_cost', **kw)
    models[1].XS['train'] = {'stimulus': jnp.array(models[0].XS['train']['stimulus'])}
    with pytest.raises(AssertionError, match='share their design matrices'):
        optimize_many(models, [m.p0 for m in models], return_model=None, **kw)


# Confidence intervals (compute_ci) ----------------------------------------------------------------------------------

def _spline_glm(X, **kwargs):
    model = GLM(distr='gaussian')
    model.add_design_matrix(X, dims=X.shape[1], df=4, smooth='cr', is_design_matrix=True, burn_in=0, **kwargs)
    return model


def test_compute_ci_prediction_bounds_enclose_prediction():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 6))
    y = X @ rng.normal(size=6) + 1. + 0.3 * rng.normal(size=120)
    model = _spline_glm(X)
    model.initialize(y=y, method='mle', compute_ci=True)
    model.fit(y=y, **_fit_kwargs(num_iters=25, tolerance=0))
    y_pred = np.asarray(model.y_pred['opt']['train'])
    np.testing.assert_allclose(y_pred, np.asarray(model.forwardpass(model.p['opt'], 'train')), rtol=1e-8)
    assert np.all(np.asarray(model.y_pred_lower['opt']['train']) <= y_pred + 1e-12)
    assert np.all(np.asarray(model.y_pred_upper['opt']['train']) >= y_pred - 1e-12)


@pytest.mark.xfail(strict=True, reason="BUG: _get_response_variance overwrites y_pred without the fitted gain R")
def test_compute_ci_prediction_includes_fitted_gain():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 6))
    y = 3. * X @ rng.normal(size=6) + 1.
    model = _spline_glm(X)
    model.initialize(method='random', compute_ci=True, fit_R=True)
    model.fit(y=y, **_fit_kwargs(num_iters=200, tolerance=0))
    assert abs(float(model.R['opt']['global']) - 1.) > 0.1
    np.testing.assert_allclose(np.asarray(model.y_pred['opt']['train']),
                               np.asarray(model.forwardpass(model.p['opt'], 'train')), rtol=1e-8)


@pytest.mark.xfail(strict=True, reason="BUG: _get_response_variance uses the unprojected design matrix, which is "
                                       "None for projected design matrices (TypeError)")
def test_compute_ci_with_projected_design_matrix():
    X, XS, S, ys, (model,) = _projected_models(n_models=1)
    model.initialize(method='random', compute_ci=True)
    model.fit(y=ys[0], **_fit_kwargs(num_iters=25, tolerance=0))
    np.testing.assert_allclose(np.asarray(model.y_pred['opt']['train']),
                               np.asarray(model.forwardpass(model.p['opt'], 'train')), rtol=1e-8)
    assert np.all(np.asarray(model.y_pred_lower['opt']['train']) <= np.asarray(model.y_pred['opt']['train']) + 1e-12)
