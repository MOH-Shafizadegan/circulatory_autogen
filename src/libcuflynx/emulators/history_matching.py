"""History matching over a trained emulator, with autoemulate's built-in workflow.

History matching rules parameter space *out* rather than looking for a best fit. For each
candidate theta the emulator's mean and variance give, per scalar feature,

    I_i(theta) = |z_i - E[f_i(theta)]| / sqrt(Var_emulator + Var_discrepancy + Var_obs)

and theta is ruled out once the ``rank``-th largest I_i exceeds ``threshold``. What survives
is "not ruled out yet" (NROY). Each wave simulates the truth model at some NROY points,
refits the emulator on them, and scores a fresh cloud of candidates around the last NROY
set, so the emulator gets sharper exactly where the plausible region is.

All of that -- the implausibility, the NROY mask, the cloud sampling, the refit and the
stopping rule -- is autoemulate's ``HistoryMatchingWorkflow``. What lives here is the seam:

* **Scaled coordinates.** A CA emulator is fitted on affinely scaled x and y (see
  ``EmulatorBundle.make_scale``), and the workflow calls and refits that emulator directly,
  so the whole workflow runs in the same scaled space. The parameter box, the observations
  and every truth simulation are mapped in, and results are mapped back out before they are
  saved. Implausibility is a ratio, so it is unchanged by the scaling.
* **The truth model.** :class:`CASimulator` is an autoemulate ``Simulator`` whose batch
  forward is :meth:`EmulatorTrainer.evaluate` -- the same function the emulator was trained
  on, spread across MPI ranks the same way.
* **Observations.** Built from obs_data (:func:`observation_specs`): the ``value`` and
  ``std`` of each emulated data_item, or -- for a ``kernel_density_estimation`` item -- a KDE
  of its ``data_points``, judged by highest-density-region probability
  (:func:`kde_implausibility`). A zero-weight item is carried but never rules anything out,
  matching how the cost ignores it. autoemulate's implausibility is overridden to dispatch
  per feature, in model units.
* **Model discrepancy.** autoemulate takes one scalar for every output, which in scaled
  units would mean something different per feature. ``model_discrepancy_frac`` instead adds
  ``(frac * |z_i|)^2`` to each feature's observation variance -- the same denominator.
"""
import json
import os

import numpy as np

from libcuflynx.emulators.emulator_bundle import EmulatorBundle, fingerprint
from libcuflynx.emulators.emulator_trainer import _param_labels

#: Where the results go, beside the emulator the run started from.
HISTORY_MATCHING_SUBDIR = 'history_matching'


#: The cost_type whose data_items are history-matched against a KDE of their data_points.
KDE_COST_TYPE = 'kernel_density_estimation'

#: How a KDE item's density is turned into a sigma-equivalent implausibility.
KDE_METHODS = ('hdr', 'likelihood_ratio')

#: Grid points per candidate when integrating a KDE item's widened density.
KDE_GRID_POINTS = 512

#: Kernel-widths beyond the data (and the prediction) that the grid extends.
KDE_GRID_PAD = 8.0


def observation_specs(obs_info, feature_labels, model_discrepancy_frac=0.0, kde_method='hdr'):
    """How each emulated feature is judged, in emulator output order and in model units.

    One dict per feature, with ``kind``:

    * ``'gaussian'`` -- ``mean`` (the data_item's ``value``) and ``var`` (``std**2`` plus the
      discrepancy variance): the standard implausibility.
    * ``'kde'`` -- a ``kernel_density_estimation`` item: its ``data_points``, the squared
      kernel width ``h2`` scipy's ``gaussian_kde`` uses for the item's ``cost_kwargs.bandwidth``
      (so calibration and history matching read the data the same way), ``disc_var`` and
      ``method`` (``kde_method``).
    * ``'ignored'`` -- weight 0: carried, never rules anything out.

    Raises for a weighted item history matching cannot judge: a distribution-valued ground
    truth other than a KDE (``poisson_MLE``, ``com_poisson_MLE``, ``multimodal_gaussian``), or
    one with no usable ``value``/``std``. Before this was checked, such an item reached the
    implausibility as NaN, and NaN is never below the threshold -- every candidate was ruled
    out, with no error.
    """
    if kde_method not in KDE_METHODS:
        raise ValueError(f'history_matching_settings.kde_implausibility is {kde_method!r}; '
                         f'expected one of {", ".join(KDE_METHODS)}.')
    means = np.asarray(obs_info['ground_truth_const'], dtype=float)
    stds = np.asarray(obs_info['std_const_vec'], dtype=float)
    weights = np.asarray(obs_info['weight_const_vec'], dtype=float)
    if not (len(means) == len(stds) == len(weights) == len(feature_labels)):
        raise ValueError(
            f'obs_data has {len(means)} constant data_item(s) but the emulator predicts '
            f'{len(feature_labels)} feature(s); retrain the emulator for this obs_data.')
    frac = float(model_discrepancy_frac)
    # Per-data_item fields, looked up through the const -> data_item index map. An obs_info
    # without them (a hand-built one) describes value/std items only.
    to_obs = obs_info.get('const_idx_to_obs_idx')
    cost_types = obs_info.get('cost_type')
    prob_params = obs_info.get('ground_truth_prob_dist_params')
    cost_kwargs = obs_info.get('cost_kwargs')

    specs, zero_std, unsupported = [], [], []
    for const_idx, label in enumerate(feature_labels):
        obs_idx = to_obs[const_idx] if to_obs is not None else None
        cost_type = cost_types[obs_idx] if cost_types is not None and obs_idx is not None \
            else None
        params = prob_params[obs_idx] if prob_params is not None and obs_idx is not None \
            else None
        if weights[const_idx] == 0:
            specs.append({'kind': 'ignored'})
            continue
        if cost_type == KDE_COST_TYPE:
            kwargs = (cost_kwargs[obs_idx] if cost_kwargs is not None else None) or {}
            specs.append(_kde_spec(label, params, kwargs.get('bandwidth', 'scott'),
                                   frac, kde_method))
            continue
        if isinstance(params, dict) or not (np.isfinite(means[const_idx])
                                            and np.isfinite(stds[const_idx])):
            unsupported.append(f'{label!r} (cost_type {cost_type!r})')
            continue
        var = stds[const_idx] ** 2 + (frac * abs(means[const_idx])) ** 2
        if var == 0:
            zero_std.append(str(label))
        specs.append({'kind': 'gaussian', 'mean': float(means[const_idx]), 'var': float(var)})

    if unsupported:
        raise ValueError(
            f'history matching cannot judge data_item(s) {", ".join(unsupported)}: it needs '
            f'a value and std, or a {KDE_COST_TYPE} ground truth ("prob_dist_params": '
            f'{{"data_points": [...]}}). Other distribution-valued ground truths (poisson_MLE, '
            f'com_poisson_MLE, multimodal_gaussian) are not supported yet -- give those items '
            f'weight 0 in the obs_data used for history matching.')
    if zero_std:
        raise ValueError(
            f'data_item(s) {zero_std} have std 0 and there is no model discrepancy, so any '
            f'emulator error at all would rule a parameter set out. Give them a std, or set '
            f'history_matching_settings.model_discrepancy_frac above 0.')
    return specs


def _kde_spec(label, params, bandwidth, frac, method):
    from scipy.stats import gaussian_kde

    if not isinstance(params, dict) or 'data_points' not in params:
        raise ValueError(f'data_item {label!r} uses {KDE_COST_TYPE} but has no '
                         f'"prob_dist_params": {{"data_points": [...]}}.')
    points = np.ravel(np.asarray(params['data_points'], dtype=float))
    if points.size < 2 or np.ptp(points) == 0:
        raise ValueError(f'data_item {label!r}: a KDE needs at least two distinct '
                         f'data_points, got {points.size}.')
    # The kernel variance gaussian_kde itself uses: factor^2 times the data variance.
    h2 = float(np.ravel(gaussian_kde(points, bw_method=bandwidth).covariance)[0])
    return {'kind': 'kde', 'data_points': points, 'h2': h2,
            'disc_var': float((frac * abs(points.mean())) ** 2), 'method': method}


def kde_implausibility(mu, var, data_points, h2, method='hdr'):
    """Sigma-equivalent implausibility of predictions ``mu`` against a KDE of ``data_points``.

    The emulator's prediction at a candidate is ``N(mu, var)`` and the KDE is a mixture of
    Gaussian kernels of variance ``h2``, so averaging the density over the emulator's
    uncertainty only widens every kernel -- exactly, with no sampling:

        p(y) = mean_j N(y; x_j, h2 + var)

    (``var`` here should already include any discrepancy variance.) Then, per candidate:

    * ``'hdr'`` -- ``q`` is the probability of the region where ``p`` is higher than
      ``p(mu)``, and ``I = Phi^-1((1 + q) / 2)``: ``mu`` is outside the densest region holding
      99.7% of the data exactly when ``I > 3``, whatever the shape. A minor mode carrying real
      mass stays plausible.
    * ``'likelihood_ratio'`` -- ``I = sqrt(2 (log p_max - log p(mu)))``, the density relative
      to the tallest mode.

    For a single data point both reduce to ``|x - mu| / sqrt(h2 + var)``, the standard
    implausibility. ``mu`` and ``var`` are 1-D arrays over candidates, in model units.
    """
    from scipy.special import logsumexp, ndtr, ndtri

    mu = np.asarray(mu, dtype=float).ravel()
    var = np.broadcast_to(np.asarray(var, dtype=float), mu.shape).ravel()
    x = np.asarray(data_points, dtype=float).ravel()
    n = x.size
    out = np.empty(mu.size)
    unit = np.linspace(0.0, 1.0, KDE_GRID_POINTS)
    # Candidates per chunk, so the (candidates, grid, data) block stays around 32 MB.
    chunk = max(1, int(4e6 // (KDE_GRID_POINTS * n)))

    for start in range(0, mu.size, chunk):
        m = mu[start:start + chunk]
        s = np.sqrt(h2 + np.maximum(var[start:start + chunk], 0.0))

        # p(mu) in log space: far out in the tail it underflows, and the comparisons below
        # still need to know how far.
        z_mu = (m[:, None] - x) / s[:, None]
        log_norm = np.log(n * s * np.sqrt(2 * np.pi))
        log_p_mu = logsumexp(-0.5 * z_mu ** 2, axis=1) - log_norm

        # A grid symmetric about the data: the region below p(mu) lies on both sides, so it
        # must reach as far past the data on the far side as mu is on its own.
        beyond = np.maximum.reduce([m - x.max(), x.min() - m, np.zeros_like(m)])
        lo = x.min() - beyond - KDE_GRID_PAD * s
        hi = x.max() + beyond + KDE_GRID_PAD * s
        grid = lo[:, None] + (hi - lo)[:, None] * unit
        # Plain exponentials on the grid (the expensive part): wherever they underflow the
        # density is far below anything a comparison or an integral can see.
        z = (grid[:, :, None] - x) / s[:, None, None]
        p = np.exp(-0.5 * z * z).sum(axis=2) / np.exp(log_norm)[:, None]

        if method == 'likelihood_ratio':
            out[start:start + chunk] = np.sqrt(
                2.0 * np.maximum(np.log(p.max(axis=1)) - log_p_mu, 0.0))
            continue

        # 1 - q: the mass where the density is at or below p(mu), plus the mass beyond the
        # grid, which is lower still. Trapezoid weights on the grid.
        step = ((hi - lo) / (KDE_GRID_POINTS - 1))[:, None]
        weight = np.full(KDE_GRID_POINTS, 1.0)
        weight[[0, -1]] = 0.5
        low = np.where(p <= np.exp(log_p_mu)[:, None], p * weight * step, 0.0).sum(axis=1)
        inside = np.mean(ndtr((hi[:, None] - x) / s[:, None])
                         - ndtr((lo[:, None] - x) / s[:, None]), axis=1)
        tail = np.clip(low + (1.0 - inside), 1e-300, 1.0)
        out[start:start + chunk] = np.maximum(-ndtri(tail / 2.0), 0.0)
    return out


def implausibility_matrix(specs, means, variances):
    """``(n_candidates, n_features)`` implausibility, in model units, one column per spec."""
    means = np.asarray(means, dtype=float)
    variances = np.asarray(variances, dtype=float)
    impl = np.zeros_like(means)
    for i, spec in enumerate(specs):
        if spec['kind'] == 'gaussian':
            impl[:, i] = np.abs(spec['mean'] - means[:, i]) / np.sqrt(spec['var']
                                                                      + variances[:, i])
        elif spec['kind'] == 'kde':
            impl[:, i] = kde_implausibility(means[:, i], variances[:, i] + spec['disc_var'],
                                            spec['data_points'], spec['h2'], spec['method'])
    return impl


def hm_observations(specs, feature_labels, y_scale):
    """``{feature_label: (mean, variance)}`` in scaled units, for autoemulate's constructor.

    autoemulate requires an observation per output, ordered like its outputs. Only the
    Gaussian entries mean anything to it: the workflow's implausibility is replaced by
    :func:`implausibility_matrix`, so a KDE item's entry (its sample mean and variance plus the
    kernel variance) and an ignored item's (infinite variance) are placeholders.
    """
    shift = np.asarray(y_scale['shift'], dtype=float)
    span = np.asarray(y_scale['span'], dtype=float)
    observations = {}
    for i, (label, spec) in enumerate(zip(feature_labels, specs)):
        if spec['kind'] == 'gaussian':
            mean, var = spec['mean'], spec['var']
        elif spec['kind'] == 'kde':
            mean = float(spec['data_points'].mean())
            var = float(spec['data_points'].var() + spec['h2'] + spec['disc_var'])
        else:
            mean, var = float(shift[i]), np.inf
        observations[str(label)] = (float((mean - shift[i]) / span[i]),
                                    float(var / span[i] ** 2))
    return observations


def _workflow_class():
    """autoemulate's HistoryMatchingWorkflow, with CA's per-feature implausibility.

    ``calculate_implausibility`` is the one seam autoemulate offers: it is handed the
    emulator's scaled means and variances for every candidate. The override maps them to
    model units and dispatches each feature to its own rule (:func:`implausibility_matrix`);
    everything else -- the NROY mask, rank, cloud sampling, refits, plots -- is unchanged.
    """
    import torch
    from autoemulate.calibration.history_matching import HistoryMatchingWorkflow

    class CAHistoryMatchingWorkflow(HistoryMatchingWorkflow):
        def calculate_implausibility(self, pred_means, pred_vars):
            span = self.ca_y_span
            means = pred_means.detach().cpu().numpy() * span + self.ca_y_shift
            variances = pred_vars.detach().cpu().numpy() * span ** 2
            impl = implausibility_matrix(self.ca_specs, means, variances)
            return torch.as_tensor(impl, dtype=torch.float32, device=pred_means.device)

    return CAHistoryMatchingWorkflow


def _simulator_base():
    from autoemulate.simulations.base import Simulator
    return Simulator


def make_simulator(trainer, bundle, comm=None):
    """An autoemulate ``Simulator`` over the truth model, in the bundle's scaled units."""
    import torch

    Simulator = _simulator_base()
    x_shift, x_span = (np.asarray(bundle.meta['x_scale'][k], dtype=float)
                       for k in ('shift', 'span'))
    mins = bundle.scale_x(trainer.pid.param_id_info['param_mins'])
    maxs = bundle.scale_x(trainer.pid.param_id_info['param_maxs'])
    labels = [str(label) for label in bundle.meta['param_entry_labels']]

    class CASimulator(Simulator):
        """Truth-model features at scaled theta. Batches run across every MPI rank."""

        def _forward(self, x):
            y, _ = self.forward_batch(x)
            return y if len(y) else None

        def forward_batch(self, x, allow_failures=True):
            theta = np.asarray(x.detach().cpu().numpy(), dtype=float) * x_span + x_shift
            if comm is not None:
                comm.bcast(theta, root=0)
            theta_ok, features = trainer.evaluate(theta)
            if features is None or len(features) == 0:
                return (torch.empty((0, self.out_dim)), torch.empty((0, self.in_dim)))
            y = torch.as_tensor(bundle.scale_y(features), dtype=torch.float32)
            x_ok = torch.as_tensor(bundle.scale_x(theta_ok), dtype=torch.float32)
            return y, x_ok

    return CASimulator(
        parameters_range={label: (float(lo), float(hi))
                          for label, lo, hi in zip(labels, mins, maxs)},
        output_names=list(bundle.feature_labels),
        show_progress_bar=False)


def _worker_loop(trainer, comm):
    """Non-root ranks: evaluate each batch rank 0 broadcasts, until it sends ``None``."""
    while True:
        theta = comm.bcast(None, root=0)
        if theta is None:
            return
        trainer.evaluate(theta)


def load_bundle_for(trainer, min_r2=None):
    """The trained emulator this run matches against, refused if it no longer fits the run."""
    directory = trainer.output_directory()
    bundle = EmulatorBundle.load(directory)
    bundle.check_matches(
        fingerprint(trainer.pid.param_id_info, trainer.pid.obs_info,
                    trainer.pid.protocol_info, trainer.pid.model_path),
        param_entry_labels=[str(label) for label in _param_labels(trainer.pid)],
        feature_labels=trainer.feature_labels)
    bundle.check_quality(min_r2)
    if not getattr(bundle.model, 'supports_uq', False) \
            or not hasattr(bundle.model, 'predict_mean_and_variance'):
        raise ValueError(
            f'history matching needs an emulator that predicts a variance, but the one in '
            f'{directory} ({bundle.meta.get("model_name")}) does not. Retrain with '
            f'emulator_settings.models set to a probabilistic autoemulate emulator, e.g. '
            f'GaussianProcessRBF.')
    return bundle


def run_history_matching(trainer, bundle, settings, comm=None):
    """Run the waves. Returns the ``HistoryMatchingWorkflow`` on rank 0, ``None`` elsewhere.

    Every rank must call this: rank 0 drives the workflow while the others evaluate the
    truth-model batches it broadcasts.
    """
    rank = comm.Get_rank() if comm is not None else 0
    if rank != 0:
        _worker_loop(trainer, comm)
        return None

    import torch

    settings = dict(settings or {})
    try:
        simulator = make_simulator(trainer, bundle, comm=comm)
        specs = observation_specs(trainer.pid.obs_info, bundle.feature_labels,
                                  settings.get('model_discrepancy_frac', 0.0),
                                  settings.get('kde_implausibility', 'hdr'))
        observations = hm_observations(specs, bundle.feature_labels, bundle.meta['y_scale'])
        train_x = train_y = None
        if bundle.x_train is not None and bundle.y_train is not None:
            # The emulator's own design, so refit_on_all_data really is all the data.
            train_x = torch.as_tensor(bundle.scale_x(bundle.x_train), dtype=torch.float32)
            train_y = torch.as_tensor(bundle.scale_y(bundle.y_train), dtype=torch.float32)
        workflow = _workflow_class()(
            simulator=simulator,
            observations=observations,
            emulator=bundle.model,
            threshold=float(settings.get('threshold', 3.0)),
            model_discrepancy=0.0,
            rank=int(settings.get('rank', 1)),
            train_x=train_x,
            train_y=train_y,
            random_seed=int(settings.get('random_seed', 0)))
        workflow.ca_specs = specs
        workflow.ca_y_shift = np.asarray(bundle.meta['y_scale']['shift'], dtype=float)
        workflow.ca_y_span = np.asarray(bundle.meta['y_scale']['span'], dtype=float)
        n_kde = sum(spec['kind'] == 'kde' for spec in specs)
        if n_kde:
            print(f'[history matching] {n_kde} feature(s) judged against a KDE of their '
                  f'data_points ({settings.get("kde_implausibility", "hdr")})')

        print(f'[history matching] up to {settings.get("n_waves", 5)} waves of '
              f'{settings.get("n_simulations", 50)} simulations over '
              f'{simulator.in_dim} parameter(s) and {simulator.out_dim} feature(s)')
        workflow.stop_reason = 'n_waves reached'
        try:
            workflow.run_waves(
                n_waves=int(settings.get('n_waves', 5)),
                frac_nroy_stop=float(settings.get('frac_nroy_stop', 0.9)),
                n_simulations=int(settings.get('n_simulations', 50)),
                n_test_samples=int(settings.get('n_test_samples', 10000)),
                max_retries=int(settings.get('max_retries', 3)),
                scaling_factor=float(settings.get('scaling_factor', 0.1)),
                refit_emulator_on_last_wave=bool(
                    settings.get('refit_emulator_on_last_wave', True)),
                refit_on_all_data=bool(settings.get('refit_on_all_data', True)))
        except Warning as warning:
            # run() reports "too few NROY candidates" by *raising* Warning. The waves that
            # completed are already in workflow.wave_results, and are still the answer.
            workflow.stop_reason = f'too few NROY candidates: {warning}'
            print(f'[history matching] stopped early: {warning}')
    finally:
        # Always release the workers, or a failure on rank 0 leaves them in a collective.
        if comm is not None:
            comm.bcast(None, root=0)
    return workflow


def wave_summary(workflow):
    """Per wave: candidates scored, how many were NROY, and the NROY fraction."""
    rows = []
    for index, (test_x, impl) in enumerate(workflow.wave_results):
        n_nroy = int(len(workflow.get_nroy(impl)))
        rows.append({'wave': index + 1, 'n_candidates': int(len(test_x)),
                     'n_nroy': n_nroy, 'nroy_fraction': n_nroy / max(len(test_x), 1)})
    return rows


def nroy_theta(workflow, bundle, wave=-1):
    """The NROY candidates of one wave (default the last), in model units."""
    if not workflow.wave_results:
        return np.empty((0, len(bundle.meta['param_entry_labels'])))
    test_x, impl = workflow.wave_results[wave]
    nroy = workflow.get_nroy(impl, test_x)
    return _unscale_x(bundle, nroy)


def _unscale_x(bundle, x_scaled):
    x = np.asarray(x_scaled.detach().cpu().numpy() if hasattr(x_scaled, 'detach')
                   else x_scaled, dtype=float)
    return (x * np.asarray(bundle.meta['x_scale']['span'], dtype=float)
            + np.asarray(bundle.meta['x_scale']['shift'], dtype=float))


def _plot_label(label):
    """A parameter label that is safe in a filename -- autoemulate names files after it."""
    return str(label).replace('/', '.').replace(os.sep, '.')


def _plotting_view(workflow, bundle, trainer):
    """A shallow copy of the workflow that autoemulate's own plot methods draw in model units.

    The workflow itself holds scaled candidates and scaled parameter ranges, so plotting it
    directly would put every axis on [0, 1]. The copy swaps in the candidates mapped back to
    model units, the params_for_id box as the axis limits, and filename-safe labels; the
    implausibilities, threshold and rank -- and so the NROY mask -- are the workflow's own.
    """
    import copy
    from types import SimpleNamespace

    import torch

    labels = [_plot_label(label) for label in bundle.meta['param_entry_labels']]
    mins = np.asarray(trainer.pid.param_id_info['param_mins'], dtype=float)
    maxs = np.asarray(trainer.pid.param_id_info['param_maxs'], dtype=float)
    view = copy.copy(workflow)
    view.simulator = SimpleNamespace(parameters_range={
        label: (float(lo), float(hi)) for label, lo, hi in zip(labels, mins, maxs)})
    view.calibration_params = labels
    view.parameter_idx = list(range(len(labels)))
    view.wave_results = [(torch.as_tensor(_unscale_x(bundle, test_x)), impl)
                         for test_x, impl in workflow.wave_results]
    return view


class _matplotlib_compat:
    """autoemulate 2.1's plot_run calls ``plt.cm.get_cmap``, which matplotlib 3.9 removed.
    Restore it for the duration of the plotting only, and only when it is missing."""

    def __enter__(self):
        import matplotlib
        import matplotlib.pyplot as plt
        self._added = not hasattr(plt.cm, 'get_cmap')
        if self._added:
            plt.cm.get_cmap = matplotlib.colormaps.get_cmap
        return self

    def __exit__(self, *exc):
        import matplotlib.pyplot as plt
        if self._added:
            del plt.cm.get_cmap
        plt.close('all')
        return False


def _wave_evolution_plot(view, label, ref_val, path):
    """autoemulate's ``plot_wave_evolution``, with a violin under each wave's box plot.

    The same data -- each wave's NROY candidates of one parameter -- and the same title,
    axes and true-value line as autoemulate's; its box plot alone hides the shape (a
    bimodal NROY set and a flat one can share a box), so the density is drawn beneath it.
    Written here rather than called because autoemulate's draws a box plot only, and saves
    to the working directory whatever ``fname`` says. Waves are numbered from 1, as in
    ``wave<N>_nroy.png``. Returns False, drawing nothing, when no wave has NROY points.
    """
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns

    column = view.calibration_params.index(label)
    frames = []
    for index, (test_x, impl) in enumerate(view.wave_results):
        values = np.asarray(view.get_nroy(impl, test_x)[:, column], dtype=float)
        frames.append(pd.DataFrame({'Wave': index + 1, label: values}))
    data = pd.concat(frames, ignore_index=True)
    if data.empty:
        return False
    order = list(range(1, len(view.wave_results) + 1))

    fig, ax = plt.subplots(figsize=(8, 5))
    # cut=0 keeps each violin inside the values actually seen: the NROY set is bounded, and
    # a density drawn past its extremes would suggest plausible values nobody sampled.
    sns.violinplot(data=data, x='Wave', y=label, order=order, inner=None, cut=0,
                   density_norm='width', color='lightsteelblue', linewidth=0.8, ax=ax)
    sns.boxplot(data=data, x='Wave', y=label, order=order, width=0.15, showfliers=False,
                boxprops={'facecolor': 'white', 'zorder': 3},
                whiskerprops={'zorder': 3}, capprops={'zorder': 3},
                medianprops={'color': 'black', 'zorder': 4}, ax=ax)
    if ref_val is not None and label in ref_val:
        ax.axhline(ref_val[label], color='red', linestyle='--', linewidth=2,
                   label='True value')
        ax.legend(loc='upper right', frameon=True)
    ax.set_title(f'Distribution of {label} by Wave')
    ax.set_xlabel('Wave')
    ax.set_ylabel(label)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return True


def plot_results(workflow, bundle, trainer, output_dir, ref_val=None):
    """Save autoemulate's history-matching plots to ``output_dir``; returns the paths.

    * ``wave<N>_nroy.png`` -- ``plot_run``: pair plot of each wave's NROY candidates,
      coloured by mean implausibility, on the params_for_id box.
    * ``<param>_wave_evolution.png`` -- the NROY distribution of one parameter across
      waves, as a violin with a box plot overlaid (see :func:`_wave_evolution_plot`).

    ``ref_val`` is an optional ``{param_label: value}`` marked on both (e.g. a known truth
    or a calibrated best fit).
    """
    import matplotlib.pyplot as plt

    os.makedirs(output_dir, exist_ok=True)
    view = _plotting_view(workflow, bundle, trainer)
    ref = None if ref_val is None else {_plot_label(k): float(v) for k, v in ref_val.items()}
    written = []
    with _matplotlib_compat():
        for index, (test_x, impl) in enumerate(view.wave_results):
            # A pair plot of nothing fails inside seaborn; an empty wave has nothing to show.
            if len(view.get_nroy(impl)) == 0:
                print(f'[history matching] wave {index + 1} has no NROY candidates to plot')
                continue
            path = os.path.join(output_dir, f'wave{index + 1}_nroy.png')
            view.plot_run(test_x, impl, ref_val=ref,
                          title=f'History matching wave {index + 1}: NROY', fname=path)
            plt.close('all')
            written.append(path)

        for label in (view.calibration_params if view.wave_results else []):
            path = os.path.join(output_dir, f'{label}_wave_evolution.png')
            if _wave_evolution_plot(view, label, ref, path):
                written.append(path)
            plt.close('all')
    return written


def save_results(workflow, bundle, trainer, settings, output_dir, params_for_id_path=None):
    """Write the waves, the final NROY set and its bounding box to ``output_dir``.

    * ``summary.json`` -- settings, why it stopped, and the NROY fraction per wave.
    * ``waves.npz`` -- every wave's candidates (model units), implausibilities and NROY mask.
    * ``nroy_samples.csv`` -- the last wave's NROY candidates.
    * ``simulations.npz`` -- every truth simulation, the emulator's design included.
    * ``nroy_bounds.csv`` -- original and NROY min/max per params_for_id entry.
    * ``<params_for_id>_nroy.csv`` -- the params_for_id file with min/max narrowed to the
      NROY box, ready to point a follow-up calibration or emulator run at.
    * the plots of :func:`plot_results`, unless ``settings['plot']`` is false.
    """
    import pandas as pd

    os.makedirs(output_dir, exist_ok=True)
    labels = [str(label) for label in bundle.meta['param_entry_labels']]
    mins = np.asarray(trainer.pid.param_id_info['param_mins'], dtype=float)
    maxs = np.asarray(trainer.pid.param_id_info['param_maxs'], dtype=float)

    arrays = {}
    for index, (test_x, impl) in enumerate(workflow.wave_results):
        arrays[f'wave{index + 1}_theta'] = _unscale_x(bundle, test_x)
        arrays[f'wave{index + 1}_implausibility'] = impl.detach().cpu().numpy()
        arrays[f'wave{index + 1}_nroy_mask'] = (
            workflow._create_nroy_mask(impl).detach().cpu().numpy())
    np.savez(os.path.join(output_dir, 'waves.npz'), param_labels=np.array(labels),
             feature_labels=np.array(bundle.feature_labels), **arrays)

    np.savez(os.path.join(output_dir, 'simulations.npz'),
             theta=_unscale_x(bundle, workflow.train_x),
             features=bundle.unscale_y(workflow.train_y.detach().cpu().numpy()),
             param_labels=np.array(labels), feature_labels=np.array(bundle.feature_labels))

    nroy = nroy_theta(workflow, bundle)
    pd.DataFrame(nroy, columns=labels).to_csv(
        os.path.join(output_dir, 'nroy_samples.csv'), index=False)

    if len(nroy):
        nroy_mins = np.clip(nroy.min(axis=0), mins, maxs)
        nroy_maxs = np.clip(nroy.max(axis=0), mins, maxs)
    else:
        nroy_mins = nroy_maxs = np.full(len(labels), np.nan)
    pd.DataFrame({'param': labels, 'min': mins, 'max': maxs,
                  'nroy_min': nroy_mins, 'nroy_max': nroy_maxs}).to_csv(
        os.path.join(output_dir, 'nroy_bounds.csv'), index=False)

    narrowed = None
    if params_for_id_path and os.path.isfile(params_for_id_path) and len(nroy):
        table = pd.read_csv(params_for_id_path, skipinitialspace=True)
        table.columns = [c.strip() for c in table.columns]
        if len(table) == len(labels) and {'min', 'max'} <= set(table.columns):
            table['min'], table['max'] = nroy_mins, nroy_maxs
            stem = os.path.splitext(os.path.basename(params_for_id_path))[0]
            narrowed = os.path.join(output_dir, f'{stem}_nroy.csv')
            table.to_csv(narrowed, index=False)
        else:
            print(f'[history matching] not writing a narrowed params_for_id: '
                  f'{params_for_id_path} has {len(table)} row(s) for {len(labels)} '
                  f'calibrated entr(ies); use nroy_bounds.csv instead.')

    plots = []
    if settings.get('plot', True):
        plots = plot_results(workflow, bundle, trainer, output_dir)

    summary = {'settings': {k: v for k, v in settings.items()},
               'stop_reason': getattr(workflow, 'stop_reason', None),
               'waves': wave_summary(workflow),
               'n_simulations_total': int(len(workflow.train_x)),
               'emulator_dir': trainer.output_directory(),
               'narrowed_params_for_id': narrowed,
               'plots': plots}
    with open(os.path.join(output_dir, 'summary.json'), 'w') as file:
        json.dump(summary, file, indent=2)
    return summary
