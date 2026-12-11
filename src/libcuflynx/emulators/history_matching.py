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
from libcuflynx.emulators.emulator_trainer import (_param_labels, feature_bounds_mask,
                                                   parse_feature_bounds)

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

        # ---------------------------------------------------------- candidates
        # Candidates live in theta (the params_for_id parameters). The emulator's inputs are
        # theta *and* its BC inputs, so every prediction and simulation goes through full rows
        # (theta, then the BCs) -- at the run's own BCs unless a hook chooses others.

        def generate_samples(self, n, scaling_factor=0.1):
            """autoemulate's candidate draw, scored by the rule in force (hook or standard)."""
            if self.nroy_samples is None:
                test_x = self.simulator.sample_inputs(n).to(self.device)
            else:
                test_x = self.cloud_sample(n, scaling_factor).to(self.device)
            return test_x, self.ca_candidate_implausibility(test_x)

        def ca_candidate_implausibility(self, theta_scaled):
            """Implausibility of scaled theta candidates, as the matrix the NROY mask reads.

            Per feature at the run's own BCs ``(n, n_features)`` by default; one column
            ``(n, 1)`` from an implausibility hook (the mask then reads it at rank 1).
            """
            theta = self.ca_theta_model(theta_scaled)
            if self.ca_hooks.get('implausibility'):
                values, _ = self.ca_hook_implausibility(theta)
                return torch.as_tensor(values[:, None], dtype=torch.float32)
            mean, var = self.ca_evaluate_full(self.ca_context.full_inputs(theta))
            return torch.as_tensor(implausibility_matrix(self.ca_specs, mean, var),
                                   dtype=torch.float32)

        def ca_hook_implausibility(self, theta):
            """``(I, info)`` for model-unit theta: the user's hook, or the standard rule."""
            hook = self.ca_hooks.get('implausibility')
            if hook is None:
                return self.ca_context.default_implausibility(theta), {}
            out = hook(self.ca_context, np.asarray(theta, dtype=float))
            values, info = (out if isinstance(out, tuple) else (out, {}))
            values = np.asarray(values, dtype=float).reshape(-1)
            if len(values) != len(theta):
                raise ValueError(f'the implausibility hook returned {len(values)} value(s) for '
                                 f'{len(theta)} candidate(s); return one per candidate.')
            return values, dict(info or {})

        def ca_theta_model(self, theta_scaled):
            return _unscale_scaled_x(self, theta_scaled)

        def ca_scale_full(self, rows):
            shift = np.asarray(self.ca_x_scale['shift'], dtype=float)
            span = np.asarray(self.ca_x_scale['span'], dtype=float)
            return torch.as_tensor((np.asarray(rows, dtype=float) - shift) / span,
                                   dtype=torch.float32)

        def ca_evaluate_full(self, rows):
            """The current emulator's mean and variance at full model-unit input rows."""
            return self.ca_predict(self.emulator, self.ca_scale_full(rows))

        # ---------------------------------------------------------- simulations

        def sample_tensor(self, n, x):
            """Which NROY candidates to simulate, and at which BCs: the allocation hook.

            autoemulate asks for theta rows; the full rows (with the BCs to simulate them at)
            are kept for :meth:`simulate`, which runs them.
            """
            from libcuflynx.emulators.history_matching_hooks import (as_rows,
                                                                     default_allocation)
            theta = self.ca_theta_model(x)
            hook = self.ca_hooks.get('allocation')
            rows = (as_rows(self.ca_context, hook(self.ca_context, theta, int(n)))
                    if hook is not None else
                    default_allocation(self.ca_context, theta, int(n), self.ca_rng))
            self.ca_pending_rows = rows
            return self.ca_scale_full(rows)[:, :self.ca_n_theta]

        def simulate(self, x):
            """autoemulate's simulate, on full rows, holding ``validation_fraction`` out.

            The held-out runs are never added to the training data, so they can score the
            refitted emulator honestly; they are real simulations at NROY points, which is
            exactly the region the refit is meant to improve.
            """
            rows = self.ca_pending_rows
            self.ca_pending_rows = None
            if rows is None or len(rows) != len(x):
                rows = self.ca_context.full_inputs(self.ca_theta_model(x))
            x = self.ca_scale_full(rows)
            out_of_bounds_before = getattr(self.simulator, 'n_out_of_feature_bounds', 0)
            y, x_ok = self.simulator.forward_batch(x)
            y, x_ok = y.to(self.device), x_ok.to(self.device)
            n_hold = int(round(self.ca_validation_fraction * len(x_ok)))
            n_hold = min(n_hold, len(x_ok) - 2)          # keep something to refit on
            held = np.zeros(len(x_ok), dtype=bool)
            if n_hold > 0:
                held[self.ca_rng.permutation(len(x_ok))[:n_hold]] = True
            keep = torch.as_tensor(~held, device=self.device)
            self.ca_pending_validation = (x_ok[~keep], y[~keep])
            self.ca_pending_counts = {
                'n_requested': int(len(x)),
                'n_out_of_feature_bounds': int(getattr(self.simulator,
                                                       'n_out_of_feature_bounds', 0)
                                               - out_of_bounds_before),
                'n_fit': int(keep.sum()), 'n_held_out': int((~keep).sum())}
            # Failed = asked for but neither returned nor dropped for its bounds.
            self.ca_pending_counts['n_failed'] = (
                self.ca_pending_counts['n_requested'] - int(len(x_ok))
                - self.ca_pending_counts['n_out_of_feature_bounds'])
            self.train_y = torch.cat([self.train_y, y[keep]], dim=0)
            self.train_x = torch.cat([self.train_x, x_ok[keep]], dim=0)
            self.ca_last_fit_x = x_ok[keep]
            return x_ok[keep], y[keep]

        def refit_emulator(self, x, y):
            """Refit on full rows. autoemulate slices the training inputs to the theta columns
            it knows about; with BC inputs the emulator needs every column back."""
            if x.shape[1] != self.train_x.shape[1]:
                x = self.train_x if len(x) == len(self.train_x) else self.ca_last_fit_x
            super().refit_emulator(x, y)

        def run(self, *args, **kwargs):
            """One wave, then the diagnostics: both emulators on the held-out runs, and the
            fixed reference sample scored with the refitted one."""
            self.ca_pending_validation, self.ca_pending_counts = None, {}
            self.ca_wave_index += 1
            scoring_emulator = self.emulator          # the one this wave's candidates meet
            result = super().run(*args, **kwargs)
            record = {'wave': self.ca_wave_index, **self.ca_pending_counts}
            pending = self.ca_pending_validation
            if pending is not None and len(pending[0]):
                self.ca_validation.append(pending)
                self.ca_wave_scores.append(
                    {'wave': self.ca_wave_index, 'n_held_out': int(len(pending[0])),
                     **score_emulators(self, *pending)})
                if self.ca_diagnostics:
                    x_held, y_held = pending
                    record['held_out'] = {
                        'theta': _unscale_scaled_x(self, x_held),
                        'y_true': y_held.detach().cpu().numpy() * self.ca_y_span
                        + self.ca_y_shift}
                    for name, model in (('original', self.ca_original_emulator),
                                        ('scoring', scoring_emulator),
                                        ('refitted', self.emulator)):
                        mean, var = self.ca_predict(model, x_held)
                        record['held_out'][f'mean_{name}'] = mean
                        record['held_out'][f'var_{name}'] = var
            self.ca_wave_records.append(record)
            if self.ca_diagnostics:
                self.ca_record_reference(self.ca_wave_index)
            return result

        def ca_predict(self, model, x_scaled):
            """Emulator mean and variance at scaled ``x``, in model units (variance NaN when
            the emulator gives none)."""
            with torch.no_grad():
                mean, var = model.predict_mean_and_variance(x_scaled.float())
            mean = mean.detach().cpu().numpy() * self.ca_y_span + self.ca_y_shift
            var = (np.full_like(mean, np.nan) if var is None
                   else var.detach().cpu().numpy() * self.ca_y_span ** 2)
            return mean, var

        def ca_record_reference(self, wave):
            """Score the fixed reference sample with the current emulator.

            The sample is uniform over the *original* box and the same every wave, so its
            NROY share is comparable across waves -- unlike a wave's own NROY fraction, which
            is relative to the cloud it drew its candidates from. Kept both per emulator and
            cumulatively (a point ruled out by any wave's emulator stays out), which is the
            standard definition of the NROY region after k waves.
            """
            reference = self.ca_reference_x
            impl = self.ca_candidate_implausibility(reference)
            mask = self._create_nroy_mask(impl).cpu().numpy()
            self.ca_reference_cumulative = (mask if self.ca_reference_cumulative is None
                                            else self.ca_reference_cumulative & mask)
            theta = _unscale_scaled_x(self, reference)
            cumulative = theta[self.ca_reference_cumulative]
            self.ca_reference_records.append({
                'wave': int(wave),
                'nroy_fraction_emulator': float(mask.mean()),
                'nroy_fraction_cumulative': float(self.ca_reference_cumulative.mean()),
                'n_nroy_cumulative': int(self.ca_reference_cumulative.sum()),
                'q05': (np.quantile(cumulative, 0.05, axis=0).tolist() if len(cumulative)
                        else [float('nan')] * theta.shape[1]),
                'q95': (np.quantile(cumulative, 0.95, axis=0).tolist() if len(cumulative)
                        else [float('nan')] * theta.shape[1])})

    return CAHistoryMatchingWorkflow


def _unscale_scaled_x(workflow, x_scaled):
    """Scaled inputs to model units. Theta columns come first, so a theta-only array uses the
    first columns of the scaling and a full (theta + BC) array uses all of it."""
    x = np.asarray(x_scaled.detach().cpu().numpy() if hasattr(x_scaled, 'detach')
                   else x_scaled, dtype=float)
    width = x.shape[-1]
    scale = workflow.ca_x_scale
    return (x * np.asarray(scale['span'], dtype=float)[:width]
            + np.asarray(scale['shift'], dtype=float)[:width])


def _report(model, x_scaled, y_scaled, x_scale, y_scale):
    from libcuflynx.emulators.emulator_trainer import _validation_report
    return _validation_report(model, np.asarray(x_scaled, dtype=float),
                              np.asarray(y_scaled, dtype=float), x_scale, y_scale)


def score_emulators(workflow, x_scaled, y_scaled):
    """Per-feature R2 and RMSE of the original and the refitted emulator on held-out runs.

    Both are scored on the same points, in model units, so the difference is the refit's
    effect alone. The points are NROY candidates -- the region history matching cares
    about, and where the refit is meant to help; they say nothing about the ruled-out rest
    of the box. R2 there is relative to the spread of the features *within* NROY, which is
    small, so it is a stricter score than the original box-wide R2.
    """
    x = x_scaled.detach().cpu().numpy() if hasattr(x_scaled, 'detach') else x_scaled
    y = y_scaled.detach().cpu().numpy() if hasattr(y_scaled, 'detach') else y_scaled
    scores = {}
    for name, model in (('original', workflow.ca_original_emulator),
                        ('refitted', workflow.emulator)):
        report = _report(model, x, y, workflow.ca_x_scale, workflow.ca_y_scale)
        scores[f'r2_{name}'] = [float(v) for v in report['r2']]
        scores[f'rmse_{name}'] = [float(v) for v in report['rmse']]
    return scores


def pooled_validation(workflow):
    """Both emulators on every wave's held-out runs together; ``None`` without any."""
    import torch

    held = getattr(workflow, 'ca_validation', None) or []
    if not held:
        return None
    x = torch.cat([pair[0] for pair in held]).detach().cpu().numpy()
    y = torch.cat([pair[1] for pair in held]).detach().cpu().numpy()
    return {'n_held_out': int(len(x)), **score_emulators(workflow, x, y)}


def _simulator_base():
    from autoemulate.simulations.base import Simulator
    return Simulator


def bundle_feature_bounds(bundle):
    """The ``feature_bounds`` the emulator was trained with.

    Read from its saved settings, falling back to ``design.feature_bounds`` -- where an
    emulator saved before the settings kept dicts still has them (they used to be dropped
    from the settings on save, so history matching silently filtered nothing).
    """
    bounds = (bundle.meta.get('settings') or {}).get('feature_bounds')
    if not bounds:
        bounds = (bundle.meta.get('design') or {}).get('feature_bounds')
    return parse_feature_bounds(bounds, bundle.feature_labels)


def make_simulator(trainer, bundle, comm=None, feature_bounds=None):
    """An autoemulate ``Simulator`` over the truth model, in the bundle's scaled units."""
    import torch

    Simulator = _simulator_base()
    x_shift, x_span = (np.asarray(bundle.meta['x_scale'][k], dtype=float)
                       for k in ('shift', 'span'))
    theta_mins = np.asarray(trainer.pid.param_id_info['param_mins'], dtype=float)
    theta_maxs = np.asarray(trainer.pid.param_id_info['param_maxs'], dtype=float)
    n_theta = len(theta_mins)
    # The candidate box is theta's; simulations take full rows (theta then BCs).
    mins = (theta_mins - x_shift[:n_theta]) / x_span[:n_theta]
    maxs = (theta_maxs - x_shift[:n_theta]) / x_span[:n_theta]
    labels = [str(label) for label in bundle.meta['param_entry_labels']][:n_theta]

    class CASimulator(Simulator):
        """Truth-model features at scaled theta. Batches run across every MPI rank."""

        def _forward(self, x):
            y, _ = self.forward_batch(x)
            return y if len(y) else None

        def forward_batch(self, x, allow_failures=True):
            width = x.shape[1]
            theta = (np.asarray(x.detach().cpu().numpy(), dtype=float) * x_span[:width]
                     + x_shift[:width])
            if comm is not None:
                comm.bcast(theta, root=0)
            theta_ok, features = trainer.evaluate(theta)
            if features is not None and len(features) and feature_bounds:
                # The training run's feature_bounds apply to every wave's runs too, or the
                # refits would take back exactly the runs the emulator was fitted without.
                keep, _ = feature_bounds_mask(features, bundle.feature_labels, feature_bounds)
                self.n_out_of_feature_bounds += int(np.sum(~keep))
                theta_ok, features = theta_ok[keep], features[keep]
            if features is None or len(features) == 0:
                return (torch.empty((0, self.out_dim)), torch.empty((0, self.in_dim)))
            y = torch.as_tensor(bundle.scale_y(features), dtype=torch.float32)
            x_ok = torch.as_tensor((np.asarray(theta_ok, dtype=float) - x_shift[:width])
                                   / x_span[:width], dtype=torch.float32)
            return y, x_ok

    simulator = CASimulator(
        parameters_range={label: (float(lo), float(hi))
                          for label, lo, hi in zip(labels, mins, maxs)},
        output_names=list(bundle.feature_labels),
        show_progress_bar=False)
    simulator.n_out_of_feature_bounds = 0
    return simulator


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
    # The emulator's own BC inputs: their values in this run's obs_data are inputs, not part of
    # what the emulator was trained at, so the fingerprint masks them the way training did.
    bc_inputs = getattr(bundle, 'bc_inputs', None) or []
    bundle.check_matches(
        fingerprint(trainer.pid.param_id_info, trainer.pid.obs_info,
                    trainer.pid.protocol_info, trainer.pid.model_path, bc_inputs=bc_inputs),
        param_entry_labels=([str(label) for label in _param_labels(trainer.pid)]
                            + [item['label'] for item in bc_inputs]),
        # the data_item features: prediction features, if any, follow them
        feature_labels=getattr(trainer, 'data_feature_labels', trainer.feature_labels))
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
        feature_bounds = bundle_feature_bounds(bundle)
        simulator = make_simulator(trainer, bundle, comm=comm, feature_bounds=feature_bounds)
        specs = observation_specs(trainer.pid.obs_info, bundle.feature_labels,
                                  settings.get('model_discrepancy_frac', 0.0),
                                  settings.get('kde_implausibility', 'hdr'))
        observations = hm_observations(specs, bundle.feature_labels, bundle.meta['y_scale'])
        train_x = train_y = None
        if bundle.x_train is not None and bundle.y_train is not None:
            # The emulator's own design, so refit_on_all_data really is all the data -- less
            # the runs its feature_bounds left out of the fit, which training_data.npz keeps.
            seed_x, seed_y = bundle.x_train, bundle.y_train
            if feature_bounds:
                keep, _ = feature_bounds_mask(seed_y, bundle.feature_labels, feature_bounds)
                seed_x, seed_y = seed_x[keep], seed_y[keep]
            train_x = torch.as_tensor(bundle.scale_x(seed_x), dtype=torch.float32)
            train_y = torch.as_tensor(bundle.scale_y(seed_y), dtype=torch.float32)
        else:
            # Full width (theta and BCs): autoemulate would size it from the theta-only box.
            n_inputs = len(bundle.meta['param_entry_labels'])
            train_x = torch.empty((0, n_inputs), dtype=torch.float32)
            train_y = torch.empty((0, len(bundle.feature_labels)), dtype=torch.float32)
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
        # Held-out validation of the refit (see simulate/run on the class).
        workflow.ca_original_emulator = bundle.model
        workflow.ca_x_scale = bundle.meta['x_scale']
        workflow.ca_y_scale = bundle.meta['y_scale']
        workflow.ca_validation_fraction = float(settings.get('validation_fraction', 0.2))
        if not 0.0 <= workflow.ca_validation_fraction < 1.0:
            raise ValueError(f'history_matching_settings.validation_fraction is '
                             f'{workflow.ca_validation_fraction}; it must be in [0, 1).')
        workflow.ca_rng = np.random.default_rng(int(settings.get('random_seed', 0)))
        workflow.ca_validation, workflow.ca_wave_scores = [], []
        # Theta comes first in every input row; any BC inputs follow it, read from this run's
        # own obs_data unless a hook simulates at others.
        workflow.ca_n_theta = len(trainer.pid.param_id_info['param_mins'])
        workflow.ca_pending_rows, workflow.ca_last_fit_x = None, None
        workflow.ca_hooks = _load_and_check_hooks(settings)
        from libcuflynx.emulators.history_matching_hooks import HookContext
        workflow.ca_context = HookContext(workflow, trainer, bundle, settings, specs,
                                          _run_bc_values(trainer, bundle))
        if workflow.ca_hooks.get('implausibility'):
            # The hook returns one implausibility per candidate; the mask then reads that one
            # column (the user's rank is still on ctx.rank for the hook to use).
            workflow.rank = 1
        if workflow.ca_hooks.get('setup'):
            workflow.ca_context.state = workflow.ca_hooks['setup'](workflow.ca_context)
        # Diagnostics across waves (history_matching_diagnostics): per-wave counts and
        # held-out predictions, and a fixed reference sample over the original box scored
        # with each wave's emulator -- wave 0 being the emulator the run started from.
        workflow.ca_wave_index, workflow.ca_wave_records = 0, []
        workflow.ca_diagnostics = bool(settings.get('diagnostics', True))
        workflow.ca_reference_records, workflow.ca_reference_cumulative = [], None
        if workflow.ca_diagnostics:
            n_reference = int(settings.get('n_reference_samples', 20000))
            lows = np.array([lo for lo, _ in simulator.parameters_range.values()])
            highs = np.array([hi for _, hi in simulator.parameters_range.values()])
            unit = np.random.default_rng(int(settings.get('random_seed', 0)) + 1).random(
                (n_reference, len(lows)))
            workflow.ca_reference_x = torch.as_tensor(lows + unit * (highs - lows),
                                                      dtype=torch.float32)
            workflow.ca_record_reference(0)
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


def _load_and_check_hooks(settings):
    """The user's hooks from ``hooks_external_path``, announced so a run says what judged it."""
    from libcuflynx.emulators.history_matching_hooks import load_hooks
    hooks = load_hooks(settings.get('hooks_external_path'))
    if hooks:
        print(f'[history matching] user hooks from {settings["hooks_external_path"]}: '
              + ', '.join(f'{kind}={func.__name__}' for kind, func in sorted(hooks.items())))
    return hooks


def _run_bc_values(trainer, bundle):
    """The run's own values of the emulator's BC inputs (empty without BC inputs)."""
    inputs = getattr(bundle, 'bc_inputs', None) or []
    if not inputs:
        return np.zeros(0)
    from libcuflynx.emulators.bc_inputs import bc_values
    return bc_values(trainer.pid.protocol_info, inputs)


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
        return np.empty((0, _n_theta(workflow, bundle)))
    test_x, impl = workflow.wave_results[wave]
    nroy = workflow.get_nroy(impl, test_x)
    return _unscale_x(bundle, nroy)


def _unscale_x(bundle, x_scaled):
    """Scaled inputs to model units, theta-only or full (theta columns come first)."""
    x = np.asarray(x_scaled.detach().cpu().numpy() if hasattr(x_scaled, 'detach')
                   else x_scaled, dtype=float)
    width = x.shape[-1]
    return (x * np.asarray(bundle.meta['x_scale']['span'], dtype=float)[:width]
            + np.asarray(bundle.meta['x_scale']['shift'], dtype=float)[:width])


def _n_theta(workflow, bundle):
    """How many of the emulator's inputs are theta (the rest are BC inputs)."""
    n = getattr(workflow, 'ca_n_theta', None)
    if n is None:
        n = len(bundle.meta['param_entry_labels']) - len(getattr(bundle, 'bc_inputs', []) or [])
    return int(n)


def _theta_labels(workflow, bundle):
    return [str(label) for label in bundle.meta['param_entry_labels']][
        :_n_theta(workflow, bundle)]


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

    labels = [_plot_label(label) for label in _theta_labels(workflow, bundle)]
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


#: Points on which a prior's analytical density is evaluated for plotting.
PRIOR_GRID_POINTS = 1001

#: Half-width of a violin at its widest, in x-axis units: seaborn's default width (0.8) with
#: density_norm='width', so the analytical prior and the waves' violins are drawn alike.
VIOLIN_HALF_WIDTH = 0.4


def prior_densities(pid):
    """Each calibrated parameter's prior as ``{'type', 'grid', 'pdf'}``, in model units.

    The density is CA's own: ``get_lnprior_from_params`` evaluated along one parameter with
    the rest held at the centre of the box -- the priors are independent, so that is the
    parameter's marginal up to a constant, which normalisation removes. So the prior plotted
    is exactly the one calibration and MCMC use (uniform / exponential / normal, the
    params_for_id ``prior_*`` hyper-parameters and their defaults, truncation to [min, max]),
    not a restatement of it. An engine without that method -- one built by hand -- gets the
    uniform prior on its box, which is what CA uses when no prior is given.
    """
    mins = np.asarray(pid.param_id_info['param_mins'], dtype=float)
    maxs = np.asarray(pid.param_id_info['param_maxs'], dtype=float)
    types = pid.param_id_info.get('param_prior_types')
    lnprior = getattr(pid, 'get_lnprior_from_params', None)
    centre = 0.5 * (mins + maxs)
    priors = []
    for idx, (lo, hi) in enumerate(zip(mins, maxs)):
        grid = np.linspace(lo, hi, PRIOR_GRID_POINTS)
        prior_type = (types[idx] if types is not None and types[idx] else 'uniform')
        if lnprior is None:
            log_pdf = np.zeros_like(grid)
        else:
            log_pdf = np.empty_like(grid)
            for j, value in enumerate(grid):
                trial = centre.copy()
                trial[idx] = value
                log_pdf[j] = lnprior(trial)
        pdf = np.zeros_like(grid)
        finite = np.isfinite(log_pdf)
        if np.any(finite):
            pdf[finite] = np.exp(log_pdf[finite] - log_pdf[finite].max())
            area = np.trapezoid(pdf, grid) if hasattr(np, 'trapezoid') else np.trapz(pdf, grid)
            if area > 0:
                pdf /= area
        priors.append({'type': str(prior_type), 'grid': grid, 'pdf': pdf})
    return priors


def prior_box_stats(grid, pdf):
    """Box-plot statistics of an analytical density, for ``Axes.bxp``.

    Quartiles and median are read off the CDF exactly rather than estimated from samples.
    Whiskers follow the convention the waves' box plots use (1.5 IQR beyond the quartiles),
    clipped to the prior's support -- there is nothing beyond [min, max] to reach.
    """
    increments = 0.5 * (pdf[1:] + pdf[:-1]) * np.diff(grid)
    cdf = np.concatenate([[0.0], np.cumsum(increments)])
    cdf /= cdf[-1]
    q1, med, q3 = np.interp([0.25, 0.5, 0.75], cdf, grid)
    support = grid[pdf > 0] if np.any(pdf > 0) else grid
    iqr = q3 - q1
    return {'med': med, 'q1': q1, 'q3': q3,
            'whislo': max(q1 - 1.5 * iqr, support.min()),
            'whishi': min(q3 + 1.5 * iqr, support.max()),
            'fliers': []}


def _wave_evolution_plot(view, label, ref_val, path, prior=None):
    """autoemulate's ``plot_wave_evolution``, with a violin under each box, and the prior.

    The same data -- each wave's NROY candidates of one parameter -- and the same title,
    axes and true-value line as autoemulate's; its box plot alone hides the shape (a
    bimodal NROY set and a flat one can share a box), so the density is drawn beneath it.
    Written here rather than called because autoemulate's draws a box plot only, and saves
    to the working directory whatever ``fname`` says. Waves are numbered from 1, as in
    ``wave<N>_nroy.png``.

    ``prior`` (from :func:`prior_densities`) adds a "Prior" slot left of wave 1. The prior is
    a distribution, not a set of samples, so it is drawn from its formula: the violin is the
    density itself and the box its exact quartiles -- sampling it would add noise to the one
    column that has none. Returns False, drawing nothing, when no wave has NROY points.
    """
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns

    column = view.calibration_params.index(label)
    frames = []
    for index, (test_x, impl) in enumerate(view.wave_results):
        values = np.asarray(view.get_nroy(impl, test_x)[:, column], dtype=float)
        frames.append(pd.DataFrame({'Wave': str(index + 1), label: values}))
    data = pd.concat(frames, ignore_index=True)
    if data.empty:
        return False
    waves = [str(index + 1) for index in range(len(view.wave_results))]
    prior_slot = f'Prior\n({prior["type"]})' if prior is not None else None
    # A category with no rows keeps its slot, so the prior sits at x = 0 and wave N at x = N.
    order = ([prior_slot] if prior_slot else []) + waves

    fig, ax = plt.subplots(figsize=(8 + 0.6 * (prior is not None), 5))
    # cut=0 keeps each violin inside the values actually seen: the NROY set is bounded, and
    # a density drawn past its extremes would suggest plausible values nobody sampled.
    sns.violinplot(data=data, x='Wave', y=label, order=order, inner=None, cut=0,
                   density_norm='width', color='lightsteelblue', linewidth=0.8, ax=ax)
    sns.boxplot(data=data, x='Wave', y=label, order=order, width=0.15, showfliers=False,
                boxprops={'facecolor': 'white', 'zorder': 3},
                whiskerprops={'zorder': 3}, capprops={'zorder': 3},
                medianprops={'color': 'black', 'zorder': 4}, ax=ax)

    if prior is not None and np.any(prior['pdf'] > 0):
        grid, pdf = prior['grid'], prior['pdf']
        half = VIOLIN_HALF_WIDTH * pdf / pdf.max()
        ax.fill_betweenx(grid, -half, half, where=pdf > 0, color='wheat',
                         edgecolor='dimgray', linewidth=0.8, zorder=2)
        ax.bxp([prior_box_stats(grid, pdf)], positions=[0], widths=0.15, showfliers=False,
               patch_artist=True, manage_ticks=False,
               boxprops={'facecolor': 'white', 'edgecolor': '#3a3a3a', 'zorder': 3},
               whiskerprops={'color': '#3a3a3a', 'zorder': 3},
               capprops={'color': '#3a3a3a', 'zorder': 3},
               medianprops={'color': 'black', 'zorder': 4})
        ax.axvline(0.5, color='lightgray', linewidth=1, zorder=1)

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
      waves, as a violin with a box plot overlaid, beside the parameter's analytical prior
      from params_for_id (see :func:`_wave_evolution_plot`).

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

        priors = prior_densities(trainer.pid) if view.wave_results else []
        for label, prior in zip(view.calibration_params if view.wave_results else [], priors):
            path = os.path.join(output_dir, f'{label}_wave_evolution.png')
            if _wave_evolution_plot(view, label, ref, path, prior=prior):
                written.append(path)
            plt.close('all')
    return written


#: Where the refitted emulator is saved, inside the history-matching output directory.
REFITTED_EMULATOR_SUBDIR = 'refitted_emulator'


def _print_validation(validation, feature_labels):
    pooled = validation.get('pooled')
    if not pooled:
        print('[history matching] no held-out runs (validation_fraction 0), so the refit is '
              'not scored')
        return
    print(f'[history matching] held-out R2 on {pooled["n_held_out"]} NROY run(s), '
          f'original -> refitted emulator:')
    for label, before, after in zip(feature_labels, pooled['r2_original'],
                                    pooled['r2_refitted']):
        print(f'    {before:8.4f} -> {after:8.4f}   {label}')


def _jsonable_specs(specs):
    out = []
    for spec in specs:
        spec = dict(spec)
        if 'data_points' in spec:
            spec['data_points'] = [float(v) for v in np.asarray(spec['data_points']).ravel()]
        out.append({key: (float(value) if isinstance(value, (np.floating, float)) else value)
                    for key, value in spec.items()})
    return out


def save_refitted_emulator(workflow, bundle, trainer, nroy_mins, nroy_maxs, directory,
                           pooled, settings=None):
    """Save the emulator as the waves left it, as a bundle usable like any other.

    Its box is the **NROY box**, not the original one: it was refitted where the plausible
    region is, and ``out_of_bounds`` should refuse it elsewhere. The fingerprint is computed
    against that box, so the bundle matches a run whose params_for_id is the narrowed file
    written beside it -- point ``params_for_id_file`` there and ``emulator_dir`` here.

    ``feature_r2`` / ``feature_rmse`` (what ``min_r2`` checks at use time) are its scores on
    the held-out NROY runs. With no held-out runs they are NaN, which ``min_r2`` refuses:
    an unvalidated emulator should not pass for a validated one. The scaling is the
    original bundle's -- the emulator was refitted in those coordinates.
    """
    import copy

    info = dict(trainer.pid.param_id_info)
    info['param_mins'] = np.asarray(nroy_mins, dtype=float)
    info['param_maxs'] = np.asarray(nroy_maxs, dtype=float)
    n_features = len(bundle.feature_labels)
    held = getattr(workflow, 'ca_validation', None) or []
    if held:
        import torch
        x = torch.cat([pair[0] for pair in held]).detach().cpu().numpy()
        y = torch.cat([pair[1] for pair in held]).detach().cpu().numpy()
        validation = _report(workflow.emulator, x, y, workflow.ca_x_scale, workflow.ca_y_scale)
    else:
        nan = [float('nan')] * n_features
        validation = {key: nan for key in ('r2', 'rmse', 'mae', 'bias', 'max_abs_error',
                                           'nrmse')}
        print('[history matching] the refitted emulator has no held-out runs to be scored '
              'on; its feature_r2 is NaN, so min_r2 will refuse it. Set validation_fraction '
              'above 0 to validate it.')

    # Theta's box is the NROY box; BC inputs keep the full range they were trained over.
    n_theta = _n_theta(workflow, bundle)
    box_mins = list(nroy_mins) + [float(v) for v in bundle.param_mins[n_theta:]]
    box_maxs = list(nroy_maxs) + [float(v) for v in bundle.param_maxs[n_theta:]]
    bc_inputs = getattr(bundle, 'bc_inputs', None) or []
    domain = None
    if getattr(workflow, 'ca_hooks', {}).get('implausibility'):
        # The region was judged by the user's rule, which cannot be re-run when the emulator
        # is used later; carrying a different (standard) region would misdescribe it.
        print('[history matching] the run was judged by a user implausibility hook, so the '
              'refitted emulator carries no NROY region (validity_domain): its use is limited '
              'to its box only.')
    else:
        domain = {
            'kind': 'nroy',
            'threshold': float(workflow.threshold),
            'rank': int(workflow.rank),
            'specs': _jsonable_specs(workflow.ca_specs),
            'note': ('Valid where the emulator\'s own implausibility is within threshold at '
                     'this rank, inside param_mins/param_maxs (the NROY box).')}
        if bc_inputs:
            # The region was found at this run's BCs, and is defined there.
            domain['bc_values'] = [float(v) for v in workflow.ca_context.bc_values]
            domain['note'] += ' Judged at the BC values in bc_values.'

    meta = copy.deepcopy(bundle.meta)
    meta.update({
        'param_mins': [float(v) for v in box_mins],
        'param_maxs': [float(v) for v in box_maxs],
        'feature_r2': [float(v) for v in validation['r2']],
        'feature_rmse': [float(v) for v in validation['rmse']],
        'feature_mae': [float(v) for v in validation['mae']],
        'feature_bias': [float(v) for v in validation['bias']],
        'feature_max_abs_error': [float(v) for v in validation['max_abs_error']],
        'feature_nrmse': [float(v) for v in validation['nrmse']],
        'fingerprint': fingerprint(info, trainer.pid.obs_info, trainer.pid.protocol_info,
                                   trainer.pid.model_path, bc_inputs=bc_inputs),
        # Where this emulator may be used: it was refitted around the NROY samples, so a
        # calibration on it must stay inside the NROY region (see
        # EmulatorBundle.evaluate_in_domain and emulator_settings.validity_domain).
        'validity_domain': domain,
        'design': {'source': 'history_matching',
                   'refitted_from': trainer.output_directory(),
                   'num_waves': len(workflow.wave_results),
                   'num_used': int(len(workflow.train_x)),
                   'num_held_out': int(sum(len(pair[0]) for pair in held)),
                   'history_matching_settings': dict(settings or {})},
    })
    refitted = EmulatorBundle(
        workflow.emulator, meta,
        x_train=_unscale_x(bundle, workflow.train_x),
        y_train=bundle.unscale_y(workflow.train_y.detach().cpu().numpy()),
        validation=validation if held else None)
    refitted.save(directory)
    print(f'[history matching] refitted emulator saved to {directory} (valid on the NROY box)')
    return directory


def save_results(workflow, bundle, trainer, settings, output_dir, params_for_id_path=None):
    """Write the waves, the final NROY set and its bounding box to ``output_dir``.

    * ``summary.json`` -- settings, why it stopped, and the NROY fraction per wave.
    * ``waves.npz`` -- every wave's candidates (model units), implausibilities and NROY mask.
    * ``nroy_samples.csv`` -- the last wave's NROY candidates.
    * ``simulations.npz`` -- every truth simulation, the emulator's design included.
    * ``nroy_bounds.csv`` -- original and NROY min/max per params_for_id entry.
    * ``<params_for_id>_nroy.csv`` -- the params_for_id file with min/max narrowed to the
      NROY box, ready to point a follow-up calibration or emulator run at.
    * ``refitted_emulator/`` -- the emulator as the waves left it, as a normal bundle whose
      box is the NROY box (see :func:`save_refitted_emulator`), unless
      ``settings['save_refitted_emulator']`` is false.
    * the plots of :func:`plot_results`, unless ``settings['plot']`` is false.
    * ``diagnostics.json`` and the across-wave figures (``hm_summary.png``, ``diag_*.png``) of
      :mod:`history_matching_diagnostics`, unless ``settings['diagnostics']`` is false.

    ``summary.json`` also records the held-out validation: per wave and pooled, the R2 and
    RMSE of the original and the refitted emulator on the same held-out NROY runs.
    """
    import pandas as pd

    os.makedirs(output_dir, exist_ok=True)
    # Candidates and the NROY set are theta; simulations are full rows (theta then BCs).
    labels = _theta_labels(workflow, bundle)
    input_labels = [str(label) for label in bundle.meta['param_entry_labels']]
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

    held = getattr(workflow, 'ca_validation', None) or []
    held_x = (np.vstack([_unscale_x(bundle, pair[0]) for pair in held]) if held
              else np.empty((0, len(input_labels))))
    held_y = (np.vstack([bundle.unscale_y(pair[1].detach().cpu().numpy()) for pair in held])
              if held else np.empty((0, len(bundle.feature_labels))))
    # theta/features are what the emulator was fitted on; the validation_* runs were held out.
    np.savez(os.path.join(output_dir, 'simulations.npz'),
             theta=_unscale_x(bundle, workflow.train_x),
             features=bundle.unscale_y(workflow.train_y.detach().cpu().numpy()),
             validation_theta=held_x, validation_features=held_y,
             param_labels=np.array(input_labels), feature_labels=np.array(bundle.feature_labels))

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

    validation = {'per_wave': list(getattr(workflow, 'ca_wave_scores', []) or []),
                  'pooled': pooled_validation(workflow)}
    _print_validation(validation, bundle.feature_labels)

    refitted_dir = None
    if settings.get('save_refitted_emulator', True) and len(nroy):
        refitted_dir = save_refitted_emulator(
            workflow, bundle, trainer, nroy_mins, nroy_maxs,
            os.path.join(output_dir, REFITTED_EMULATOR_SUBDIR), validation['pooled'], settings)

    plots = []
    if settings.get('plot', True):
        plots = plot_results(workflow, bundle, trainer, output_dir)

    diagnostics_file = None
    if getattr(workflow, 'ca_diagnostics', False):
        from libcuflynx.emulators import history_matching_diagnostics as diag
        diagnostics = diag.compute_diagnostics(workflow, bundle, mins, maxs,
                                               seed=int(settings.get('random_seed', 0)))
        diagnostics_file = os.path.join(output_dir, 'diagnostics.json')
        diag.save_diagnostics(diagnostics, diagnostics_file)
        if settings.get('plot', True):
            plots += diag.plot_diagnostics(diagnostics, output_dir)

    summary = {'settings': {k: v for k, v in settings.items()},
               'stop_reason': getattr(workflow, 'stop_reason', None),
               'waves': wave_summary(workflow),
               'n_simulations_total': int(len(workflow.train_x)),
               'n_out_of_feature_bounds': int(getattr(workflow.simulator,
                                                       'n_out_of_feature_bounds', 0)),
               'emulator_dir': trainer.output_directory(),
               'narrowed_params_for_id': narrowed,
               'validation': validation,
               'refitted_emulator_dir': refitted_dir,
               'diagnostics_file': diagnostics_file,
               'plots': plots}
    with open(os.path.join(output_dir, 'summary.json'), 'w') as file:
        json.dump(summary, file, indent=2)
    return summary
