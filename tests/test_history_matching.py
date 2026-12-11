"""History matching over an emulator, via autoemulate's HistoryMatchingWorkflow.

The unit tests pin how obs_data becomes autoemulate observations -- the part CA owns. The
integration test runs the real workflow over a real Gaussian process against an analytic
"truth model" whose two parameters sit ~17 decades apart (1e-9 and 1e7), the spread that
makes the scaled-coordinate seam necessary: if any of the parameter box, the observations or
the simulations were left unscaled, the NROY region would not contain the truth.
"""
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from libcuflynx.emulators.emulator_bundle import EmulatorBundle
from libcuflynx.emulators.history_matching import (hm_observations, implausibility_matrix,
                                                   kde_implausibility, observation_specs)


def _obs_info(means, stds, weights, cost_types=None, prob_params=None, cost_kwargs=None):
    """A constant-only obs_info. With cost_types given it carries the per-data_item fields
    (indexed through const_idx_to_obs_idx, here the identity) the way the parser writes them."""
    info = {'ground_truth_const': np.asarray(means, dtype=float),
            'std_const_vec': np.asarray(stds, dtype=float),
            'weight_const_vec': np.asarray(weights, dtype=float)}
    if cost_types is not None:
        n = len(cost_types)
        info.update({'const_idx_to_obs_idx': list(range(n)), 'cost_type': list(cost_types),
                     'ground_truth_prob_dist_params': prob_params or [None] * n,
                     'cost_kwargs': cost_kwargs or [{}] * n})
    return info


def _specs(*args, **kwargs):
    return observation_specs(_obs_info(*args), [f'f{i}' for i in range(len(args[0]))],
                             **kwargs)


@pytest.mark.unit
def test_observations_are_scaled_like_the_emulator_outputs():
    y_scale = {'shift': [10.0, -1.0], 'span': [4.0, 0.5]}
    specs = _specs([12.0, -0.5], [2.0, 0.1], [1, 1])
    obs = hm_observations(specs, ['a', 'b'], y_scale)
    assert list(obs) == ['a', 'b']
    assert obs['a'] == pytest.approx(((12.0 - 10.0) / 4.0, 2.0 ** 2 / 4.0 ** 2))
    assert obs['b'] == pytest.approx(((-0.5 + 1.0) / 0.5, 0.1 ** 2 / 0.5 ** 2))


@pytest.mark.unit
def test_gaussian_implausibility_is_the_standard_formula():
    specs = _specs([2.0], [0.5], [1])
    impl = implausibility_matrix(specs, [[2.0], [3.0], [4.0]], [[0.0], [0.0], [0.75]])
    assert impl[:, 0] == pytest.approx([0.0, 2.0, 2.0])


@pytest.mark.unit
def test_zero_weight_items_never_rule_anything_out():
    specs = _specs([1.0, 2.0], [0.1, 0.1], [1, 0])
    assert [spec['kind'] for spec in specs] == ['gaussian', 'ignored']
    impl = implausibility_matrix(specs, [[1.0, 1e6]], [[0.0, 0.0]])
    assert impl[0, 1] == 0.0


@pytest.mark.unit
def test_model_discrepancy_adds_to_the_observation_variance():
    assert _specs([10.0], [1.0], [1], model_discrepancy_frac=0.2)[0]['var'] == \
        pytest.approx(1.0 + (0.2 * 10.0) ** 2)


@pytest.mark.unit
def test_zero_std_without_discrepancy_is_refused():
    with pytest.raises(ValueError, match='std 0'):
        _specs([1.0], [0.0], [1])
    # ...and accepted once a discrepancy gives the denominator something to work with.
    _specs([1.0], [0.0], [1], model_discrepancy_frac=0.1)


@pytest.mark.unit
def test_mismatched_feature_count_is_refused():
    with pytest.raises(ValueError, match='retrain'):
        observation_specs(_obs_info([1.0], [0.1], [1]), ['a', 'b'])


@pytest.mark.unit
@pytest.mark.parametrize('cost_type, params', [
    ('poisson_MLE', {'k': 4}),
    ('multimodal_gaussian', {'means': [0, 1], 'stds': [0.1, 0.1], 'weights': [0.5, 0.5]}),
])
def test_unsupported_distribution_items_are_refused_not_silently_nan(cost_type, params):
    """These items carry NaN value/std. Before the check, NaN reached the implausibility and
    NaN is never below the threshold: every candidate was ruled out, with no error."""
    info = _obs_info([np.nan], [np.nan], [1], cost_types=[cost_type], prob_params=[params])
    with pytest.raises(ValueError, match=f"cost_type '{cost_type}'.*weight 0"):
        observation_specs(info, ['counts'])
    # Weight 0 is the documented way out, and is then ignored.
    info['weight_const_vec'] = np.array([0.0])
    assert observation_specs(info, ['counts'])[0]['kind'] == 'ignored'


@pytest.mark.unit
def test_missing_value_or_std_is_refused():
    with pytest.raises(ValueError, match='value and std'):
        _specs([np.nan], [0.1], [1])


@pytest.mark.unit
def test_kde_item_uses_the_costs_own_bandwidth():
    from scipy.stats import gaussian_kde

    points = np.random.default_rng(0).normal(5.0, 1.0, 50)
    info = _obs_info([np.nan], [np.nan], [1], cost_types=['kernel_density_estimation'],
                     prob_params=[{'data_points': points.tolist()}],
                     cost_kwargs=[{'bandwidth': 0.3}])
    spec = observation_specs(info, ['hr'])[0]
    assert spec['kind'] == 'kde' and spec['method'] == 'hdr'
    assert spec['h2'] == pytest.approx(
        float(gaussian_kde(points, bw_method=0.3).covariance[0, 0]))
    with pytest.raises(ValueError, match='kde_implausibility'):
        observation_specs(info, ['hr'], kde_method='nonsense')


@pytest.mark.unit
@pytest.mark.parametrize('method', ['hdr', 'likelihood_ratio'])
def test_kde_of_one_point_is_the_standard_implausibility(method):
    """One kernel of variance h2 is N(x, h2): both rules must give |x - mu| / sqrt(h2 + var)."""
    mu = np.array([2.0, 2.5, 3.0, 3.5, 5.0, 8.0])
    var = np.array([0.0, 0.25, 0.5, 0.0, 1.0, 0.0])
    exact = np.abs(mu - 2.0) / np.sqrt(0.25 + var)
    assert kde_implausibility(mu, var, [2.0], 0.25, method) == \
        pytest.approx(exact, rel=0.02, abs=0.02)


@pytest.mark.unit
def test_hdr_keeps_a_minor_mode_and_rules_out_the_gap():
    from scipy.stats import gaussian_kde

    rng = np.random.default_rng(0)
    points = np.r_[rng.normal(0.0, 0.1, 700), rng.normal(2.0, 0.1, 300)]
    h2 = float(gaussian_kde(points).covariance[0, 0])
    major, minor, gap, far = kde_implausibility([0.0, 2.0, 1.0, 4.0], 0.0, points, h2, 'hdr')
    assert major < 0.5 and minor < 1.5          # 30% of the data: plausible
    assert gap > 3.0 and far > 3.0              # between and beyond the modes: not
    # The data's mean sits in the gap -- a mean/std treatment would call it the best fit.
    assert np.mean(points) == pytest.approx(0.6, abs=0.05)


@pytest.mark.unit
def test_emulator_uncertainty_widens_a_kde_rather_than_ruling_out():
    points = np.random.default_rng(1).normal(0.0, 0.1, 200)
    sure, unsure = kde_implausibility([1.0, 1.0], [0.0, 1.0], points, 0.001)
    assert sure > 3.0 > unsure


# ---------------------------------------------------------------------- end to end

MINS = np.array([1e-9, 1e7])
MAXS = np.array([5e-9, 1e8])
TRUTH = np.array([2e-9, 5e7])


def _features(theta):
    a, b = theta[:, 0] * 1e9, theta[:, 1] * 1e-8
    return np.column_stack([a, a * b])


class _StubTrainer:
    """The slice of EmulatorTrainer history matching uses, over an analytic model."""

    def __init__(self, output_dir):
        y_true = _features(TRUTH[None, :])[0]
        self.pid = SimpleNamespace(
            param_id_info={'param_mins': MINS, 'param_maxs': MAXS,
                           'param_names': [['aortic_root/C'], ['aortic_root/R']]},
            obs_info=_obs_info(y_true, [0.1, 0.1], [1, 1]),
            protocol_info={}, model_path=None)
        self._output_dir = output_dir
        print(f"StubTrainer output_dir {output_dir}")
        self.n_evaluated = 0

    def evaluate(self, theta):
        self.n_evaluated += len(theta)
        return np.asarray(theta, dtype=float), _features(np.asarray(theta, dtype=float))

    def output_directory(self):
        return self._output_dir


def _bundle(model_name='GaussianProcessRBF', n=80):
    """A bundle around an emulator fitted the way CA fits one: through AutoEmulate, on the
    scaled design. 80 points and n_iter=3 give a GP whose variance is honest about its error
    here; with fewer tuning iterations it is uncertain enough to rule out nothing, and with
    more it can come out overconfident -- which would rule out the truth.
    """
    import torch
    from libcuflynx.emulators.emulator_trainer import _load_autoemulate

    rng = np.random.default_rng(0)
    x = MINS + rng.random((n, 2)) * (MAXS - MINS)
    y = _features(x)
    x_scale, y_scale = EmulatorBundle.make_scale(x), EmulatorBundle.make_scale(y)
    meta = {'param_entry_labels': ['aortic_root/C', 'aortic_root/R'], 'param_mins': MINS.tolist(),
            'param_maxs': MAXS.tolist(), 'param_names': [['C'], ['R']],
            'feature_labels': ['a', 'product'], 'feature_r2': [1.0, 1.0],
            'x_scale': x_scale, 'y_scale': y_scale, 'model_name': model_name,
            'fingerprint': 'stub'}
    bundle = EmulatorBundle(None, meta, x_train=x, y_train=y)
    emulation = _load_autoemulate()(
        torch.as_tensor(bundle.scale_x(x), dtype=torch.float32),
        torch.as_tensor(bundle.scale_y(y), dtype=torch.float32),
        models=[model_name], n_iter=3, n_splits=2, random_seed=0)
    bundle.model = emulation.best_result().model
    return bundle


@pytest.mark.integration
def test_history_matching_narrows_the_box_around_the_truth(tmp_path):
    pytest.importorskip('autoemulate')
    from libcuflynx.emulators.history_matching import (nroy_theta, run_history_matching,
                                                       save_results)

    trainer = _StubTrainer(str(tmp_path))
    bundle = _bundle()
    settings = {'n_waves': 3, 'n_simulations': 15, 'n_test_samples': 2000,
                'frac_nroy_stop': 0.95, 'random_seed': 0}
    import torch
    truth_scaled = torch.as_tensor(bundle.scale_x(TRUTH[None, :]), dtype=torch.float32)
    _, var_before = bundle.model.predict_mean_and_variance(truth_scaled)
    workflow = run_history_matching(trainer, bundle, settings, comm=None)
    _, var_after = workflow.emulator.predict_mean_and_variance(truth_scaled)
    # The waves' simulations were used: the refitted emulator is surer at the truth.
    assert torch.all(var_after < var_before), (var_before, var_after)

    assert workflow.wave_results, 'no wave completed'
    assert trainer.n_evaluated > 0, 'the truth model was never simulated'
    nroy = nroy_theta(workflow, bundle)
    assert len(nroy) > 0
    lo, hi = nroy.min(axis=0), nroy.max(axis=0)
    # The truth survives, and the plausible box is a real narrowing of the prior one.
    assert np.all(lo <= TRUTH) and np.all(TRUTH <= hi), (lo, hi)
    assert np.all((hi - lo) < 0.8 * (MAXS - MINS)), (lo, hi)

    # A params_for_id file with one row per entry is narrowed to the NROY box.
    params_csv = tmp_path / 'demo_params_for_id.csv'
    params_csv.write_text('vessel_name, param_name, param_type, min, max, name_for_plotting\n'
                          'aortic_root, C, const, 1e-9, 5e-9, C\n'
                          'aortic_root, R, const, 1e7, 1e8, R\n')
    out = tmp_path / 'history_matching'
    summary = save_results(workflow, bundle, trainer, settings, str(out),
                           params_for_id_path=str(params_csv))
    scaled_before = [test_x.clone() for test_x, _ in workflow.wave_results]
    for name in ('summary.json', 'waves.npz', 'simulations.npz', 'nroy_samples.csv',
                 'nroy_bounds.csv', 'demo_params_for_id_nroy.csv',
                 # autoemulate's plots; the '/' in a CA label must not become a path.
                 'wave1_nroy.png', 'aortic_root.C_wave_evolution.png',
                 'aortic_root.R_wave_evolution.png'):
        assert (out / name).is_file(), name
    assert json.loads((out / 'summary.json').read_text())['waves'] == summary['waves']
    from libcuflynx.emulators.history_matching_diagnostics import FIGURES
    # Per-wave pair plots, one wave-evolution plot per parameter, and the diagnostics figures.
    assert len(summary['plots']) == len(workflow.wave_results) + 2 + len(FIGURES)
    # Plotting drew from a model-unit copy; the workflow's own candidates stay scaled.
    for before, (after, _) in zip(scaled_before, workflow.wave_results):
        assert torch.equal(before, after)
    assert not list(tmp_path.glob('*_wave_evolution.png')), 'a plot escaped output_dir'
    import pandas as pd
    narrowed = pd.read_csv(out / 'demo_params_for_id_nroy.csv')
    assert np.allclose(narrowed['min'], lo) and np.allclose(narrowed['max'], hi)
    # Every simulation is kept in model units, the emulator's own design included.
    with np.load(out / 'simulations.npz') as sims:
        # Fitted-on plus held-out: every run, the emulator's own design included.
        assert (len(sims['theta']) + len(sims['validation_theta'])
                == len(bundle.x_train) + trainer.n_evaluated)
        n_held_out = len(sims['validation_theta'])
        assert n_held_out > 0
        for theta, features in ((sims['theta'], sims['features']),
                                (sims['validation_theta'], sims['validation_features'])):
            assert np.allclose(features, _features(theta), rtol=1e-4, atol=1e-4)

    # Held-out validation: both emulators scored on the same NROY runs, per wave and pooled.
    validation = summary['validation']
    assert len(validation['per_wave']) == len(workflow.wave_results)
    pooled = validation['pooled']
    assert pooled['n_held_out'] == n_held_out
    for key in ('r2_original', 'r2_refitted', 'rmse_original', 'rmse_refitted'):
        assert len(pooled[key]) == 2 and np.all(np.isfinite(pooled[key])), key
    # The refit was trained where these points are; it should not be worse there.
    assert np.all(np.asarray(pooled['rmse_refitted']) <= np.asarray(pooled['rmse_original']))

    # The refitted emulator is a normal bundle: valid on the NROY box, validated on the
    # held-out runs, and matching a run whose params_for_id is the narrowed file.
    from libcuflynx.emulators.emulator_bundle import fingerprint
    refitted = EmulatorBundle.load(summary['refitted_emulator_dir'])
    assert np.allclose(refitted.param_mins, lo) and np.allclose(refitted.param_maxs, hi)
    assert refitted.meta['feature_r2'] == pytest.approx(pooled['r2_refitted'])
    assert refitted.meta['design']['source'] == 'history_matching'
    narrowed_info = dict(trainer.pid.param_id_info, param_mins=lo, param_maxs=hi)
    refitted.check_matches(fingerprint(narrowed_info, trainer.pid.obs_info,
                                       trainer.pid.protocol_info, trainer.pid.model_path))
    assert refitted.meta['x_scale'] == bundle.meta['x_scale']      # refitted in these coords
    prediction = refitted.predict(TRUTH[None, :])
    assert np.allclose(prediction, _features(TRUTH[None, :]), rtol=0.05)

    # It carries its NROY region, so a calibration on it can be kept inside: the truth is
    # valid, a corner of the NROY box far from the data is not, and outside the box neither.
    domain = refitted.validity_domain
    assert domain['kind'] == 'nroy' and domain['threshold'] == settings.get('threshold', 3.0)
    valid, features = refitted.evaluate_in_domain(
        np.array([TRUTH, [lo[0], hi[1]], MAXS]))
    assert valid.tolist()[0] is True and valid.tolist()[2] is False
    assert np.allclose(features[0], _features(TRUTH[None, :])[0], rtol=0.05)

    # Across-wave diagnostics: written, consistent, and drawn.
    diagnostics = json.loads((out / 'diagnostics.json').read_text())
    assert summary['diagnostics_file'] == str(out / 'diagnostics.json')
    reference = diagnostics['reference']
    assert [row['wave'] for row in reference] == list(range(len(workflow.wave_results) + 1))
    cumulative = [row['nroy_fraction_cumulative'] for row in reference]
    assert all(b <= a + 1e-12 for a, b in zip(cumulative, cumulative[1:])), \
        'the cumulative NROY region can only shrink'
    # The truth's neighbourhood is a few % of the box (C within ~2+-0.3 of [1, 5], R loose).
    assert 0.0 < cumulative[-1] < 0.3
    assert all(0.0 < f <= 1.0 for f in reference[-1]['range_fraction'])
    for wave in diagnostics['waves']:
        assert (wave['n_fit'] + wave['n_held_out'] + wave['n_failed']
                + wave['n_out_of_feature_bounds'] == wave['n_requested'])
        decisions = wave['decisions_refitted']
        assert sum(decisions.values()) == wave['n_held_out']
        assert set(wave['coverage_refitted']) == {'1', '2', '3'}
    assert len(diagnostics['drivers']) == len(workflow.wave_results)

    # Final vs original: paired on the same unseen runs, and favouring the refit here.
    comparison = diagnostics['final_comparison']
    held = comparison['all_held_out']
    assert held['n_points'] == pooled['n_held_out']
    assert len(comparison['points']['abs_error_over_sigma_final']) == held['n_points']
    lo_ci, hi_ci = (np.asarray(v) for v in held['rmse_ratio_ci'])
    assert np.all(lo_ci <= np.asarray(held['rmse_ratio']) + 1e-9)
    assert np.all(np.asarray(held['rmse_ratio']) <= hi_ci + 1e-9)
    assert held['rmse_ratio_median'] < 1.0 and 0.0 <= held['win_rate'] <= 1.0
    assert np.nanmedian(held['final']['nlpd']) < np.nanmedian(held['original']['nlpd'])
    assert comparison['truly_plausible']['n_points'] <= held['n_points']
    assert (out / 'hm_emulator_comparison.png').is_file()
    for name in ('hm_summary.png', 'diag_error_trend.png', 'diag_coverage.png',
                 'diag_decisions.png', 'diag_nroy_volume.png', 'diag_shrinkage.png',
                 'diag_rule_out_drivers.png'):
        assert (out / name).is_file(), name


@pytest.mark.integration
def test_an_emulator_without_variance_is_refused(tmp_path, monkeypatch):
    pytest.importorskip('autoemulate')
    from libcuflynx.emulators import history_matching

    bundle = _bundle('RandomForest')
    monkeypatch.setattr(history_matching.EmulatorBundle, 'load',
                        classmethod(lambda cls, directory: bundle))
    monkeypatch.setattr(EmulatorBundle, 'check_matches', lambda self, *a, **k: None)
    monkeypatch.setattr(history_matching, 'fingerprint', lambda *a, **k: 'stub')
    monkeypatch.setattr(history_matching, '_param_labels', lambda pid: ['aortic_root/C', 'aortic_root/R'])
    trainer = _StubTrainer(str(tmp_path))
    trainer.feature_labels = ['a', 'product']
    with pytest.raises(ValueError, match='predicts a variance'):
        history_matching.load_bundle_for(trainer)


@pytest.mark.integration
@pytest.mark.parametrize('method', ['hdr', 'likelihood_ratio'])
def test_history_matching_with_a_kde_data_item(tmp_path, method):
    """Feature ``a`` known only as measurements (a kernel_density_estimation item) and the
    product as value/std: both rules run inside the real workflow, the truth survives and C
    -- which ``a`` pins -- narrows."""
    pytest.importorskip('autoemulate')
    from libcuflynx.emulators.history_matching import nroy_theta, run_history_matching

    trainer = _StubTrainer(str(tmp_path))
    y_true = _features(TRUTH[None, :])[0]
    points = np.random.default_rng(3).normal(y_true[0], 0.1, 100)
    trainer.pid.obs_info = _obs_info(
        [np.nan, y_true[1]], [np.nan, 0.1], [1, 1],
        cost_types=['kernel_density_estimation', 'gaussian_MLE'],
        prob_params=[{'data_points': points.tolist()}, None])
    bundle = _bundle()
    workflow = run_history_matching(
        trainer, bundle, {'n_waves': 2, 'n_simulations': 15, 'n_test_samples': 2000,
                          'frac_nroy_stop': 0.99, 'kde_implausibility': method}, comm=None)

    assert workflow.wave_results
    first_impl = workflow.wave_results[0][1]
    assert torch_isfinite_all(first_impl), 'a KDE item produced NaN implausibility'
    nroy = nroy_theta(workflow, bundle)
    lo, hi = nroy.min(axis=0), nroy.max(axis=0)
    assert np.all(lo <= TRUTH) and np.all(TRUTH <= hi), (lo, hi)
    assert (hi[0] - lo[0]) < 0.5 * (MAXS[0] - MINS[0]), (lo, hi)


def torch_isfinite_all(tensor):
    import torch
    return bool(torch.isfinite(tensor).all())


@pytest.mark.unit
@pytest.mark.parametrize('fixture', ['Simple_ODE_Benchmark_KDE_obs_data.json',
                                     'Simple_ODE_Benchmark_bimodal_obs_data.json'])
def test_kde_items_from_the_real_parser(tmp_path, fixture):
    """The per-data_item fields are indexed by data_item and the constants by const index;
    this pins that observation_specs reads the parser's obs_info through the same map."""
    from libcuflynx.param_id.paramID import emulated_feature_labels
    from libcuflynx.parsers.PrimitiveParsers import ObsAndParamDataParser

    path = os.path.join(os.path.dirname(__file__), 'test_inputs', fixture)
    parser = ObsAndParamDataParser()
    parsed = parser.parse_obs_data_json(param_id_obs_path=path, pre_time=0.0, sim_time=1.0,
                                        model_type='cellml')
    obs_info = parser.process_obs_info(gt_df=parsed['gt_df'], output_dir=str(tmp_path),
                                       dt=0.01)
    with open(path) as file:
        items = json.load(file)['data_items']

    specs = observation_specs(obs_info, emulated_feature_labels(obs_info))
    assert [spec['kind'] for spec in specs] == ['kde'] * len(items)
    for spec, item in zip(specs, items):
        assert np.allclose(spec['data_points'], item['prob_dist_params']['data_points'])
    from scipy.stats import gaussian_kde
    # At each KDE's densest data point: plausible, and finite (not the NaN it used to be).
    modes = [s['data_points'][np.argmax(gaussian_kde(s['data_points'])(s['data_points']))]
             for s in specs]
    impl = implausibility_matrix(specs, np.array([modes]), np.zeros((1, len(specs))))
    assert np.all(np.isfinite(impl)) and np.all(impl < 1.0)
    if 'bimodal' in fixture:
        # The median of two separated modes lies in the gap between them. A value/std
        # treatment would call it the best fit; the HDR rule rules it out.
        medians = [np.median(s['data_points']) for s in specs]
        impl = implausibility_matrix(specs, np.array([medians]), np.zeros((1, len(specs))))
        assert np.any(impl > 3.0), impl


@pytest.mark.unit
def test_prior_box_stats_are_the_exact_quantiles():
    from scipy.stats import norm, truncnorm
    from libcuflynx.emulators.history_matching import prior_box_stats

    grid = np.linspace(1.0, 5.0, 1001)
    uniform = prior_box_stats(grid, np.full_like(grid, 0.25))
    assert (uniform['q1'], uniform['med'], uniform['q3']) == pytest.approx((2.0, 3.0, 4.0))
    # Whiskers clipped to the support: nothing lies beyond [min, max].
    assert (uniform['whislo'], uniform['whishi']) == pytest.approx((1.0, 5.0))

    # A normal truncated to the box, off-centre so the truncation shows in the quartiles.
    a, b = (1.0 - 3.5) / 1.0, (5.0 - 3.5) / 1.0
    stats = prior_box_stats(grid, norm.pdf(grid, 3.5, 1.0))
    expected = truncnorm.ppf([0.25, 0.5, 0.75], a, b, loc=3.5, scale=1.0)
    assert (stats['q1'], stats['med'], stats['q3']) == pytest.approx(expected, abs=1e-3)


@pytest.mark.unit
def test_prior_densities_come_from_the_engines_own_log_prior():
    from scipy.stats import truncnorm
    from libcuflynx.emulators.history_matching import prior_densities

    mins, maxs = np.array([0.0, 10.0]), np.array([1.0, 20.0])

    def lnprior(values):
        if np.any(values < mins) or np.any(values > maxs):
            return -np.inf
        return -0.5 * ((values[1] - 12.0) / 2.0) ** 2         # normal on the second only

    pid = SimpleNamespace(param_id_info={'param_mins': mins, 'param_maxs': maxs,
                                         'param_prior_types': ['uniform', 'normal']},
                          get_lnprior_from_params=lnprior)
    flat, normal = prior_densities(pid)
    assert flat['type'] == 'uniform' and normal['type'] == 'normal'
    assert np.allclose(flat['pdf'], 1.0)                    # normalised on [0, 1]
    expected = truncnorm.pdf(normal['grid'], (10 - 12) / 2, (20 - 12) / 2, loc=12, scale=2)
    assert np.allclose(normal['pdf'], expected, rtol=1e-3)
    # An engine with no log prior (built by hand) falls back to CA's default: uniform.
    bare = prior_densities(SimpleNamespace(param_id_info={'param_mins': mins,
                                                          'param_maxs': maxs}))
    assert [p['type'] for p in bare] == ['uniform', 'uniform']
    assert np.allclose(bare[1]['pdf'], 0.1)


@pytest.mark.integration
def test_history_matching_applies_the_emulators_feature_bounds(tmp_path):
    """The bounds the emulator was trained with (its saved settings) filter the seed design
    and every wave's runs, so no refit takes back a run the fit was made without."""
    pytest.importorskip('autoemulate')
    import torch
    from libcuflynx.emulators.history_matching import make_simulator, run_history_matching

    trainer = _StubTrainer(str(tmp_path))
    bundle = _bundle()
    bundle.meta['settings'] = {'feature_bounds': {'a': [None, 4.0]}}     # a = C * 1e9
    assert np.any(bundle.y_train[:, 0] > 4.0), 'the design should have runs to drop'

    workflow = run_history_matching(
        trainer, bundle, {'n_waves': 1, 'n_simulations': 10, 'n_test_samples': 1000,
                          'validation_fraction': 0.0}, comm=None)
    fitted_a = bundle.unscale_y(workflow.train_y.detach().cpu().numpy())[:, 0]
    assert np.all(fitted_a <= 4.0 + 1e-6)

    # Directly: a batch straddling the bound comes back with the out-of-bound runs removed.
    simulator = make_simulator(trainer, bundle, feature_bounds={'a': (None, 4.0)})
    theta = np.array([[2e-9, 5e7], [4.5e-9, 5e7], [3e-9, 2e7]])
    y, x = simulator.forward_batch(torch.as_tensor(bundle.scale_x(theta),
                                                   dtype=torch.float32))
    assert len(y) == 2 and simulator.n_out_of_feature_bounds == 1
    assert np.allclose(bundle.unscale_y(y.numpy())[:, 0], [2.0, 3.0], rtol=1e-4)


# ---------------------------------------------------------------------- diagnostics

@pytest.mark.unit
def test_observation_sigma_per_kind():
    from libcuflynx.emulators.history_matching_diagnostics import observation_sigma

    points = np.array([1.0, 2.0, 3.0, 4.0])
    sigma = observation_sigma([
        {'kind': 'gaussian', 'mean': 1.0, 'var': 0.25},
        {'kind': 'kde', 'data_points': points, 'h2': 0.1, 'disc_var': 0.0},
        {'kind': 'ignored'}])
    assert sigma[0] == pytest.approx(0.5)
    assert sigma[1] == pytest.approx(np.std(points))
    assert np.isnan(sigma[2])


@pytest.mark.unit
def test_coverage_and_rmse_interval():
    from libcuflynx.emulators.history_matching_diagnostics import (_coverage,
                                                                   _rmse_with_interval)
    error = np.array([[0.5, 10.0], [1.5, -10.0], [2.5, 10.0], [-0.5, -10.0]])
    var = np.ones_like(error)
    # Feature 0: |z| = 0.5, 1.5, 2.5, 0.5 -> within 1: 2/4, 2: 3/4, 3: 4/4. Feature 1 inactive.
    cov = _coverage(error, var, np.array([True, False]))
    assert cov == {1: 0.5, 2: 0.75, 3: 1.0}
    rmse, lo, hi = _rmse_with_interval(error, np.array([2.0, 10.0]),
                                       np.random.default_rng(0))
    assert rmse == pytest.approx([np.sqrt(np.mean(error[:, 0] ** 2)) / 2.0, 1.0])
    assert np.all(lo <= rmse + 1e-12) and np.all(rmse <= hi + 1e-12)


@pytest.mark.unit
def test_rule_out_drivers_name_the_deciding_feature():
    from libcuflynx.emulators.history_matching_diagnostics import rule_out_drivers

    def mask(impl):
        import torch
        ordered = torch.sort(impl, dim=1, descending=True).values
        return ordered[:, workflow.rank - 1] <= workflow.threshold

    workflow = SimpleNamespace(threshold=3.0, rank=1, _create_nroy_mask=mask)
    impl = np.array([[5.0, 1.0, 0.0],      # ruled out by feature 0
                     [4.0, 6.0, 0.0],      # by feature 1 (its max)
                     [1.0, 1.0, 1.0],      # kept
                     [0.0, 0.0, 9.0]])     # by feature 2
    shares, n_out = rule_out_drivers(workflow, impl)
    assert n_out == 3 and shares == pytest.approx([1 / 3, 1 / 3, 1 / 3])
    # With rank 2 the second-largest decides: only row 1 is ruled out, and by feature 0.
    workflow.rank = 2
    shares, n_out = rule_out_drivers(workflow, impl)
    assert n_out == 1 and shares == pytest.approx([1.0, 0.0, 0.0])


@pytest.mark.unit
def test_comparison_metrics_on_known_errors():
    from scipy.stats import norm
    from libcuflynx.emulators.history_matching_diagnostics import (CALIBRATION_LEVELS,
                                                                   _decision_rates, _metrics)

    error = np.array([[1.0, 4.0], [-1.0, -4.0], [3.0, 4.0], [-3.0, -4.0]])
    var = np.full_like(error, 4.0)                       # predicted sigma 2
    out = _metrics(error, var, np.array([2.0, 1.0]), np.array([True, False]))
    assert out['rmse_over_sigma'] == pytest.approx([np.sqrt(5.0) / 2.0])
    assert out['mae_over_sigma'] == pytest.approx([1.0])
    assert out['bias_over_sigma'] == pytest.approx([0.0])
    expected_nlpd = np.mean([-norm.logpdf(e, scale=2.0) for e in (1.0, -1.0, 3.0, -3.0)])
    assert out['nlpd'] == pytest.approx([expected_nlpd])
    # |z| = 0.5, 0.5, 1.5, 1.5: half inside any interval narrower than 1.5 sigma.
    assert len(out['calibration_observed']) == len(CALIBRATION_LEVELS)

    rates = _decision_rates({'kept_correctly': 6, 'ruled_out_correctly': 1,
                             'wrongly_ruled_out': 2, 'wrongly_kept': 1})
    assert rates['wrongly_ruled_out_rate'] == pytest.approx(2 / 8)
    assert rates['wrongly_kept_rate'] == pytest.approx(1 / 2)
    assert rates['accuracy'] == pytest.approx(7 / 10)
    assert np.isnan(_decision_rates({'kept_correctly': 0, 'ruled_out_correctly': 3,
                                     'wrongly_ruled_out': 0, 'wrongly_kept': 0})
                    ['wrongly_ruled_out_rate'])


@pytest.mark.unit
def test_feature_bounds_are_found_in_an_emulator_saved_before_the_settings_kept_dicts():
    """Such a bundle has the bounds only under design.feature_bounds; history matching must
    still apply them rather than filter nothing."""
    from libcuflynx.emulators.history_matching import bundle_feature_bounds

    meta = {'param_entry_labels': ['p'], 'param_mins': [0.0], 'param_maxs': [1.0],
            'feature_labels': ['hr', 'sbp'], 'feature_r2': [1.0, 1.0],
            'x_scale': {'shift': [0.0], 'span': [1.0]},
            'y_scale': {'shift': [0.0, 0.0], 'span': [1.0, 1.0]}, 'fingerprint': 'x',
            'settings': {'min_r2': 0.9},                       # feature_bounds dropped
            'design': {'feature_bounds': {'hr': [30.0, 120.0]}}}
    assert bundle_feature_bounds(EmulatorBundle(None, meta)) == {'hr': (30.0, 120.0)}
    meta['settings']['feature_bounds'] = {'sbp': [None, 200.0]}   # settings win when present
    assert bundle_feature_bounds(EmulatorBundle(None, meta)) == {'sbp': (None, 200.0)}


@pytest.mark.unit
def test_jsonable_settings_keep_nested_values_and_drop_only_what_cannot_serialise():
    from libcuflynx.emulators.emulator_trainer import _jsonable_settings

    settings = {'feature_bounds': {'hr': [30, None], 'sbp': (np.float64(1.0), 2)},
                'models': ['GaussianProcessRBF'], 'min_r2': np.float32(0.5),
                'callback': print, 'nested': {'ok': 1, 'bad': object()}}
    out = _jsonable_settings(settings)
    assert out == {'feature_bounds': {'hr': [30, None], 'sbp': [1.0, 2]},
                   'models': ['GaussianProcessRBF'], 'min_r2': pytest.approx(0.5),
                   'nested': {'ok': 1}}
    json.dumps(out)


# ---------------------------------------------------------------------- BC inputs and hooks

U_RANGE = (0.5, 1.5)
TRUTH_B = np.array([3.0e-9, 3.0e7])          # a second subject, measured at u = 1.4


def _bc_features(rows):
    """theta (C, R) plus one BC input u: a = C*1e9*u, product = a * R*1e-8."""
    a = rows[:, 0] * 1e9 * rows[:, 2]
    return np.column_stack([a, a * rows[:, 1] * 1e-8])


BC_INPUT = {'label': 'comp/u', 'key': 'comp/u', 'kind': 'value', 'shape': None, 'event': None,
            'field': None, 'min': U_RANGE[0], 'max': U_RANGE[1], 'at': None, 'refs': None,
            'clone': None}


class _BCStubTrainer(_StubTrainer):
    """A trainer whose emulator takes (C, R, u); the run's own obs_data is at u = ``u_run``."""

    def __init__(self, output_dir, u_run=1.0, truth=TRUTH):
        super().__init__(output_dir)
        y_true = _bc_features(np.array([[*truth, u_run]]))[0]
        self.pid.obs_info = _obs_info(y_true, [0.1, 0.1], [1, 1])
        self.pid.protocol_info = {'params_to_change': {'comp/u': [[u_run]]}}
        self.rows = []

    def evaluate(self, theta):
        rows = np.asarray(theta, dtype=float)
        assert rows.shape[1] == 3, 'history matching must simulate full (theta, u) rows'
        self.rows.append(rows)
        self.n_evaluated += len(rows)
        return rows, _bc_features(rows)


def _bc_bundle(n=150):
    import torch
    from libcuflynx.emulators.emulator_trainer import _load_autoemulate

    rng = np.random.default_rng(0)
    lo = np.r_[MINS, U_RANGE[0]]
    hi = np.r_[MAXS, U_RANGE[1]]
    x = lo + rng.random((n, 3)) * (hi - lo)
    y = _bc_features(x)
    meta = {'param_entry_labels': ['aortic_root/C', 'aortic_root/R', 'comp/u'],
            'param_mins': lo.tolist(), 'param_maxs': hi.tolist(),
            'param_names': [['C'], ['R']], 'feature_labels': ['a', 'product'],
            'feature_r2': [1.0, 1.0], 'x_scale': EmulatorBundle.make_scale(x),
            'y_scale': EmulatorBundle.make_scale(y), 'model_name': 'GaussianProcessRBF',
            'fingerprint': 'stub', 'bc_inputs': [dict(BC_INPUT)]}
    bundle = EmulatorBundle(None, meta, x_train=x, y_train=y)
    emulation = _load_autoemulate()(
        torch.as_tensor(bundle.scale_x(x), dtype=torch.float32),
        torch.as_tensor(bundle.scale_y(y), dtype=torch.float32),
        models=['GaussianProcessRBF'], n_iter=3, n_splits=2, random_seed=0)
    bundle.model = emulation.best_result().model
    return bundle


@pytest.mark.integration
def test_history_matching_a_bc_emulator_holds_the_run_bc_fixed(tmp_path):
    """Without hooks, a BC emulator is judged and simulated at the run's own BCs, and the
    refitted emulator's region records them."""
    pytest.importorskip('autoemulate')
    from libcuflynx.emulators.history_matching import (nroy_theta, run_history_matching,
                                                       save_results)

    trainer = _BCStubTrainer(str(tmp_path))
    bundle = _bc_bundle()
    settings = {'n_waves': 2, 'n_simulations': 15, 'n_test_samples': 2000,
                'frac_nroy_stop': 0.99, 'n_reference_samples': 2000, 'plot': False}
    workflow = run_history_matching(trainer, bundle, settings, comm=None)

    assert trainer.rows, 'no simulation ran'
    assert np.allclose(np.vstack(trainer.rows)[:, 2], 1.0)    # every run at the run's u
    nroy = nroy_theta(workflow, bundle)
    assert nroy.shape[1] == 2                                  # candidates are theta only
    lo, hi = nroy.min(axis=0), nroy.max(axis=0)
    assert np.all(lo <= TRUTH) and np.all(TRUTH <= hi), (lo, hi)

    out = tmp_path / 'hm'
    summary = save_results(workflow, bundle, trainer, settings, str(out))
    refitted = EmulatorBundle.load(summary['refitted_emulator_dir'])
    assert refitted.validity_domain['bc_values'] == [1.0]
    assert refitted.param_mins[2:] .tolist() == [U_RANGE[0]]   # the BC keeps its trained range
    assert np.allclose(refitted.param_mins[:2], lo) and np.allclose(refitted.param_maxs[:2], hi)
    valid, _ = refitted.evaluate_in_domain(np.array([[*TRUTH, 1.0], [*TRUTH, 0.7]]))
    # Judged at the BC the region was found at, whatever u the point carries.
    assert valid.tolist() == [True, True]
    with np.load(out / 'simulations.npz') as sims:
        assert list(sims['param_labels']) == ['aortic_root/C', 'aortic_root/R', 'comp/u']


HOOKS_FILE = """
import numpy as np
from libcuflynx.emulators.history_matching_hooks import (SubjectObservations, hm_allocation,
                                                         hm_implausibility, hm_setup)

SUBJECTS = {subjects!r}      # [(u, [value_a, value_product]), ...] -- one per subject


@hm_setup
def load_subjects(ctx):
    out = []
    for u, values in SUBJECTS:
        specs = [{{'kind': 'gaussian', 'mean': v, 'var': 0.1 ** 2}} for v in values]
        out.append(SubjectObservations(f'subject_u{{u}}', specs, [u], None))
    return out


@hm_implausibility
def union(ctx, theta):
    per_subject = np.array([ctx.default_implausibility(theta, s.bc_values, s.specs)
                            for s in ctx.state])
    return per_subject.min(axis=0), {{'owner': per_subject.argmin(axis=0)}}


@hm_allocation
def at_owner(ctx, theta_nroy, n):
    _, info = ctx.implausibility(theta_nroy)
    picks = np.random.default_rng(0).permutation(len(theta_nroy))[:n]
    bcs = np.array([ctx.state[o].bc_values for o in info['owner'][picks]])
    return theta_nroy[picks], bcs
"""


@pytest.mark.integration
def test_population_hooks_judge_against_every_subject_and_simulate_at_owner_bcs(tmp_path):
    """A user population rule -- min over subjects, each at its own BC -- run entirely from a
    hooks file: the region covers both subjects, and runs happen at both BCs."""
    pytest.importorskip('autoemulate')
    from libcuflynx.emulators.history_matching import (nroy_theta, run_history_matching,
                                                       save_results)

    subjects = [(1.0, _bc_features(np.array([[*TRUTH, 1.0]]))[0].tolist()),
                (1.4, _bc_features(np.array([[*TRUTH_B, 1.4]]))[0].tolist())]
    hooks = tmp_path / 'population_hooks.py'
    hooks.write_text(HOOKS_FILE.format(subjects=subjects))

    trainer = _BCStubTrainer(str(tmp_path))
    bundle = _bc_bundle()
    settings = {'n_waves': 2, 'n_simulations': 20, 'n_test_samples': 3000,
                'frac_nroy_stop': 0.99, 'n_reference_samples': 2000, 'rank': 1,
                'hooks_external_path': str(hooks), 'plot': True}
    workflow = run_history_matching(trainer, bundle, settings, comm=None)

    simulated_u = set(np.round(np.vstack(trainer.rows)[:, 2], 6))
    assert simulated_u == {1.0, 1.4}, simulated_u               # each subject's own BC
    nroy = nroy_theta(workflow, bundle)
    span = MAXS - MINS
    for truth in (TRUTH, TRUTH_B):
        nearest = np.min(np.max(np.abs(nroy - truth) / span, axis=1))
        assert nearest < 0.05, (truth, nearest)                 # both subjects covered

    out = tmp_path / 'hm'
    summary = save_results(workflow, bundle, trainer, settings, str(out))
    refitted = EmulatorBundle.load(summary['refitted_emulator_dir'])
    assert refitted.validity_domain is None          # the user's rule cannot be re-run later
    diagnostics = json.loads((out / 'diagnostics.json').read_text())
    assert diagnostics['judged_by_hook'] is True
    assert all('decisions_refitted' not in w for w in diagnostics['waves'])
    assert diagnostics['driver_labels'] == ['implausibility (user hook)']
    assert (out / 'hm_summary.png').is_file() and (out / 'hm_emulator_comparison.png').is_file()
    assert not (out / 'diag_decisions.png').exists()


@pytest.mark.unit
def test_hooks_file_is_checked(tmp_path):
    from libcuflynx.emulators.history_matching_hooks import load_hooks
    assert load_hooks(None) == {}
    with pytest.raises(FileNotFoundError):
        load_hooks(str(tmp_path / 'missing.py'))
    empty = tmp_path / 'empty.py'
    empty.write_text('def implausibility(ctx, theta):\n    return theta[:, 0]\n')
    with pytest.raises(ValueError, match='defines no history-matching hook'):
        load_hooks(str(empty))
    twice = tmp_path / 'twice.py'
    twice.write_text('from libcuflynx.emulators.history_matching_hooks import hm_implausibility\n'
                     '@hm_implausibility\ndef a(ctx, t): return t[:, 0]\n'
                     '@hm_implausibility\ndef b(ctx, t): return t[:, 0]\n')
    with pytest.raises(ValueError, match='marks two'):
        load_hooks(str(twice))
    good = tmp_path / 'good.py'
    good.write_text('from libcuflynx.emulators.history_matching_hooks import hm_allocation\n'
                    '@hm_allocation\ndef pick(ctx, t, n): return t[:n]\n')
    assert set(load_hooks(str(good))) == {'allocation'}


@pytest.mark.unit
def test_allocation_output_becomes_full_rows():
    from libcuflynx.emulators.history_matching_hooks import as_rows
    ctx = SimpleNamespace(theta_labels=['C', 'R'], bc_labels=['u'], bc_values=np.array([1.0]))

    def full_inputs(theta, bc_values=None):
        theta = np.atleast_2d(theta)
        bcs = np.broadcast_to(np.atleast_2d(ctx.bc_values if bc_values is None else bc_values),
                              (len(theta), 1))
        return np.concatenate([theta, bcs], axis=1)
    ctx.full_inputs = full_inputs
    theta = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert as_rows(ctx, theta)[:, 2].tolist() == [1.0, 1.0]              # theta -> run's BCs
    assert as_rows(ctx, (theta, [[0.7], [1.3]]))[:, 2].tolist() == [0.7, 1.3]
    assert as_rows(ctx, np.array([[1.0, 2.0, 0.9]])).tolist() == [[1.0, 2.0, 0.9]]
    with pytest.raises(ValueError, match='width'):
        as_rows(ctx, np.ones((2, 4)))
