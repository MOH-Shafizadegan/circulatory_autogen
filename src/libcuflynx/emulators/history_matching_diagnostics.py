"""Diagnostics of a history-matching run across waves: metrics and figures.

Three questions, each answered from data the workflow records as it goes (see
``history_matching._workflow_class``):

* **Is the emulator getting better?** On every wave's held-out runs: the RMSE of the original
  and the refitted emulator divided by the observation std (``RMSE/sigma_obs``, comparable
  across features and waves, unlike R2 inside a shrinking region), with bootstrap intervals;
  the coverage of the emulator's own uncertainty (the share of held-out runs within 1, 2 and
  3 predicted sigma, against 68/95/99.7%); and its decisions -- each held-out run's true
  implausibility is known from its simulated outputs, so the emulator's verdict can be
  checked, wrongly-ruled-out (the dangerous kind) separately from wrongly-kept.
* **How much is the parameter space shrinking?** A fixed reference sample, uniform over the
  original box, is scored with each wave's emulator. Its NROY share estimates the NROY volume
  as a fraction of the prior box -- the comparison a wave's own NROY fraction cannot make,
  since each wave draws its candidates from a cloud around the last. Cumulative (ruled out by
  any wave stays out) is the standard definition. Per parameter, the 5-95% range of the
  cumulative NROY reference points as a fraction of the prior range.
* **What is doing the ruling out?** Per wave, the share of ruled-out candidates each feature
  is responsible for (the feature whose implausibility decided it).

Held-out runs are drawn from the NROY region of the emulator that scored that wave, so the
decision counts for *that* emulator only have "kept" outcomes; the original's and the
refitted emulator's verdicts on them can go either way and are the ones reported.
"""
import json
import os

import numpy as np

#: Bootstrap resamples behind each RMSE interval.
BOOTSTRAP_RESAMPLES = 1000

#: The sigma multiples coverage is checked at, and the share a calibrated Gaussian puts there.
COVERAGE_LEVELS = (1, 2, 3)
COVERAGE_IDEAL = {1: 0.6827, 2: 0.9545, 3: 0.9973}

ORIGINAL_COLOUR = '#7f7f7f'
REFITTED_COLOUR = '#1f77b4'
DECISION_COLOURS = {'kept_correctly': '#4c9f70', 'ruled_out_correctly': '#a6d8b5',
                    'wrongly_ruled_out': '#d1495b', 'wrongly_kept': '#f2a541'}


def observation_sigma(specs):
    """Per feature, the std a model error is measured against: the observation std (with
    discrepancy) for a value/std item, the data's std for a KDE item, NaN for an ignored one."""
    sigma = []
    for spec in specs:
        if spec['kind'] == 'gaussian':
            sigma.append(float(np.sqrt(spec['var'])))
        elif spec['kind'] == 'kde':
            sigma.append(float(np.sqrt(np.var(spec['data_points']) + spec['disc_var'])))
        else:
            sigma.append(float('nan'))
    return np.asarray(sigma)


def _rmse_with_interval(error, sigma, rng):
    """RMSE/sigma per feature, with a 95% bootstrap interval over the held-out runs."""
    error = np.asarray(error, dtype=float)
    rmse = np.sqrt(np.mean(error ** 2, axis=0)) / sigma
    picks = rng.integers(0, len(error), size=(BOOTSTRAP_RESAMPLES, len(error)))
    boot = np.sqrt(np.mean(error[picks] ** 2, axis=1)) / sigma
    return rmse, np.quantile(boot, 0.025, axis=0), np.quantile(boot, 0.975, axis=0)


def _coverage(error, var, active):
    """Share of held-out (run, feature) pairs within k predicted sigma, features pooled."""
    error, var = np.asarray(error)[:, active], np.asarray(var)[:, active]
    valid = np.isfinite(var) & (var > 0)
    if not np.any(valid):
        return {k: float('nan') for k in COVERAGE_LEVELS}
    z = np.abs(error[valid]) / np.sqrt(var[valid])
    return {k: float(np.mean(z < k)) for k in COVERAGE_LEVELS}


def _decisions(workflow, specs, y_true, mean, var):
    """The emulator's NROY verdict on each held-out run against the run's true verdict."""
    import torch
    from libcuflynx.emulators.history_matching import implausibility_matrix

    truth = workflow._create_nroy_mask(torch.as_tensor(
        implausibility_matrix(specs, y_true, np.zeros_like(y_true)))).cpu().numpy()
    var = np.where(np.isfinite(var), var, 0.0)
    verdict = workflow._create_nroy_mask(torch.as_tensor(
        implausibility_matrix(specs, mean, var))).cpu().numpy()
    return {'kept_correctly': int(np.sum(truth & verdict)),
            'ruled_out_correctly': int(np.sum(~truth & ~verdict)),
            'wrongly_ruled_out': int(np.sum(truth & ~verdict)),
            'wrongly_kept': int(np.sum(~truth & verdict))}


def rule_out_drivers(workflow, impl):
    """Per feature, the share of a wave's ruled-out candidates it decided.

    The deciding feature is the one whose implausibility is the ``rank``-th largest -- the
    value actually compared to the threshold.
    """
    impl = impl.detach().cpu().numpy() if hasattr(impl, 'detach') else np.asarray(impl)
    import torch
    ruled_out = ~workflow._create_nroy_mask(torch.as_tensor(impl)).cpu().numpy()
    counts = np.zeros(impl.shape[1])
    if np.any(ruled_out):
        order = np.argsort(-impl[ruled_out], axis=1)
        deciding = order[:, min(workflow.rank, impl.shape[1]) - 1]
        counts = np.bincount(deciding, minlength=impl.shape[1]).astype(float)
    total = counts.sum()
    return (counts / total).tolist() if total else counts.tolist(), int(np.sum(ruled_out))


def compute_diagnostics(workflow, bundle, prior_mins, prior_maxs, seed=0):
    """Everything the figures draw, as plain lists (and so JSON-able)."""
    specs = workflow.ca_specs
    feature_labels = [str(label) for label in bundle.feature_labels]
    sigma = observation_sigma(specs)
    active = np.isfinite(sigma) & (sigma > 0)
    rng = np.random.default_rng(seed)

    waves = []
    for record in getattr(workflow, 'ca_wave_records', []):
        entry = {key: value for key, value in record.items() if key != 'held_out'}
        held = record.get('held_out')
        if held is not None and len(held['y_true']):
            y_true = np.asarray(held['y_true'])
            entry['n_held_out'] = int(len(y_true))
            for name in ('original', 'refitted'):
                error = np.asarray(held[f'mean_{name}']) - y_true
                rmse, lo, hi = _rmse_with_interval(error, np.where(active, sigma, np.nan), rng)
                entry[f'rmse_over_sigma_{name}'] = rmse.tolist()
                entry[f'rmse_over_sigma_{name}_ci'] = [lo.tolist(), hi.tolist()]
                entry[f'coverage_{name}'] = {
                    str(k): v for k, v in _coverage(error, held[f'var_{name}'],
                                                    active).items()}
                entry[f'decisions_{name}'] = _decisions(
                    workflow, specs, y_true, np.asarray(held[f'mean_{name}']),
                    np.asarray(held[f'var_{name}']))
        waves.append(entry)

    drivers = []
    for index, (_, impl) in enumerate(workflow.wave_results):
        shares, n_ruled_out = rule_out_drivers(workflow, impl)
        drivers.append({'wave': index + 1, 'shares': shares, 'n_ruled_out': n_ruled_out})

    reference = list(getattr(workflow, 'ca_reference_records', []))
    span = np.asarray(prior_maxs, dtype=float) - np.asarray(prior_mins, dtype=float)
    for row in reference:
        row['range_fraction'] = ((np.asarray(row['q95']) - np.asarray(row['q05']))
                                 / span).tolist()
    return {'feature_labels': feature_labels,
            'param_labels': [str(label) for label in bundle.meta['param_entry_labels']],
            'sigma_obs': sigma.tolist(),
            'threshold': float(workflow.threshold), 'rank': int(workflow.rank),
            'n_reference_samples': (int(len(workflow.ca_reference_x))
                                    if getattr(workflow, 'ca_reference_x', None) is not None
                                    else 0),
            'waves': waves, 'drivers': drivers, 'reference': reference}


def save_diagnostics(diagnostics, path):
    with open(path, 'w') as file:
        json.dump(diagnostics, file, indent=2, default=float)


# ---------------------------------------------------------------------- figures

def _scored(diagnostics):
    return [w for w in diagnostics['waves'] if 'rmse_over_sigma_refitted' in w]


def _grid(n):
    import matplotlib.pyplot as plt
    ncols = min(4, max(1, n))
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 2.9 * nrows), squeeze=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, axes.flat


def plot_error_trend(diagnostics, path):
    """RMSE/sigma_obs per feature against wave, original vs refitted, 95% bootstrap bars."""
    scored = _scored(diagnostics)
    if not scored:
        return False
    labels = diagnostics['feature_labels']
    waves = [w['wave'] for w in scored]
    fig, axes = _grid(len(labels))
    for i, (ax, label) in enumerate(zip(axes, labels)):
        for name, colour, offset in (('original', ORIGINAL_COLOUR, -0.08),
                                     ('refitted', REFITTED_COLOUR, 0.08)):
            value = np.array([w[f'rmse_over_sigma_{name}'][i] for w in scored])
            lo = np.array([w[f'rmse_over_sigma_{name}_ci'][0][i] for w in scored])
            hi = np.array([w[f'rmse_over_sigma_{name}_ci'][1][i] for w in scored])
            ax.errorbar(np.array(waves) + offset, value,
                        yerr=[np.maximum(value - lo, 0), np.maximum(hi - value, 0)],
                        marker='o', ms=4, capsize=3, color=colour, label=name)
        ax.axhline(1.0, color='black', linestyle=':', linewidth=1)
        ax.set_title(label, fontsize=9)
        ax.set_xticks(waves)
        ax.set_xlabel('wave')
        ax.set_ylabel('RMSE / σ_obs')
    axes[0].legend(fontsize=8)
    fig.suptitle('Held-out emulator error relative to the observation std '
                 '(below 1: error smaller than the data noise)', fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    return True


def plot_coverage(diagnostics, path):
    """Share of held-out runs within 1/2/3 predicted sigma against wave."""
    import matplotlib.pyplot as plt
    scored = _scored(diagnostics)
    if not scored:
        return False
    waves = [w['wave'] for w in scored]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    shades = {1: '#9ecae1', 2: '#4292c6', 3: '#08519c'}
    for k in COVERAGE_LEVELS:
        ax.axhline(COVERAGE_IDEAL[k], color=shades[k], linestyle=':', linewidth=1)
        for name, style in (('original', '--'), ('refitted', '-')):
            ax.plot(waves, [w[f'coverage_{name}'][str(k)] for w in scored], style,
                    marker='o', ms=4, color=shades[k],
                    label=f'{k}σ {name}' if name == 'refitted' or k == 1 else None)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(waves)
    ax.set_xlabel('wave')
    ax.set_ylabel('share of held-out runs within kσ')
    ax.set_title('Emulator uncertainty calibration (dotted: ideal; below it = overconfident)',
                 fontsize=10)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    return True


def plot_decisions(diagnostics, path):
    """The emulators' NROY verdicts on the held-out runs against the true verdicts."""
    import matplotlib.pyplot as plt
    scored = _scored(diagnostics)
    if not scored:
        return False
    fig, ax = plt.subplots(figsize=(1.6 + 1.3 * len(scored), 4))
    positions, ticks = [], []
    for j, wave in enumerate(scored):
        for k, name in enumerate(('original', 'refitted')):
            x = j * 2.6 + k
            bottom = 0
            for outcome, colour in DECISION_COLOURS.items():
                count = wave[f'decisions_{name}'][outcome]
                ax.bar(x, count, bottom=bottom, color=colour, width=0.85,
                       label=outcome.replace('_', ' ') if j == 0 and k == 0 else None)
                bottom += count
            positions.append(x)
            ticks.append(f'w{wave["wave"]}\n{name[:4]}')
    ax.set_xticks(positions)
    ax.set_xticklabels(ticks, fontsize=8)
    ax.set_ylabel('held-out runs')
    ax.set_title('NROY verdicts vs truth on held-out runs', fontsize=10)
    ax.legend(fontsize=8, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    return True


def plot_nroy_volume(diagnostics, path, ax=None):
    """NROY share of the fixed reference sample against wave (0 = the starting emulator)."""
    import matplotlib.pyplot as plt
    reference = diagnostics['reference']
    if not reference:
        return False
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6, 4))
    waves = [r['wave'] for r in reference]
    floor = 1.0 / max(diagnostics['n_reference_samples'], 1)
    ax.semilogy(waves, [max(r['nroy_fraction_cumulative'], floor) for r in reference],
                '-o', color=REFITTED_COLOUR, label='cumulative (NROY after k waves)')
    ax.semilogy(waves, [max(r['nroy_fraction_emulator'], floor) for r in reference],
                '--o', color=ORIGINAL_COLOUR, ms=3, label="that wave's emulator alone")
    ax.set_xticks(waves)
    ax.set_xlabel('wave (0 = before any refit)')
    ax.set_ylabel('NROY share of the prior box')
    ax.set_title('NROY volume', fontsize=10)
    ax.legend(fontsize=8)
    if own:
        fig.tight_layout()
        fig.savefig(path, dpi=200, bbox_inches='tight')
    return True


def plot_shrinkage(diagnostics, path, ax=None):
    """Heatmap: per parameter and wave, the NROY 5-95% range as a share of the prior range."""
    import matplotlib.pyplot as plt
    reference = diagnostics['reference']
    if not reference:
        return False
    own = ax is None
    params = diagnostics['param_labels']
    matrix = np.array([r['range_fraction'] for r in reference]).T
    if own:
        fig, ax = plt.subplots(figsize=(1.2 + 0.9 * len(reference),
                                        0.9 + 0.45 * len(params)))
    image = ax.imshow(matrix, aspect='auto', cmap='viridis', vmin=0, vmax=1)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if np.isfinite(matrix[i, j]):
                ax.text(j, i, f'{matrix[i, j]:.2f}', ha='center', va='center', fontsize=7,
                        color='white' if matrix[i, j] < 0.5 else 'black')
    ax.set_xticks(range(len(reference)))
    ax.set_xticklabels([r['wave'] for r in reference])
    ax.set_yticks(range(len(params)))
    ax.set_yticklabels(params, fontsize=8)
    ax.set_xlabel('wave (0 = before any refit)')
    ax.set_title('NROY 5-95% range / prior range', fontsize=10)
    plt.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    if own:
        fig.tight_layout()
        fig.savefig(path, dpi=200, bbox_inches='tight')
    return True


def plot_drivers(diagnostics, path):
    """Per wave, which features decided the candidates that were ruled out."""
    import matplotlib.pyplot as plt
    drivers = diagnostics['drivers']
    if not drivers:
        return False
    labels = diagnostics['feature_labels']
    fig, ax = plt.subplots(figsize=(1.6 + 0.9 * len(drivers), 4))
    colours = plt.get_cmap('tab10' if len(labels) <= 10 else 'tab20')
    bottom = np.zeros(len(drivers))
    for i, label in enumerate(labels):
        shares = np.array([d['shares'][i] if d['shares'] else 0.0 for d in drivers])
        ax.bar([d['wave'] for d in drivers], shares, bottom=bottom, color=colours(i % 20),
               label=label)
        bottom += shares
    for d in drivers:
        ax.text(d['wave'], 1.01, f'n={d["n_ruled_out"]}', ha='center', fontsize=7)
    ax.set_ylim(0, 1.08)
    ax.set_xticks([d['wave'] for d in drivers])
    ax.set_xlabel('wave')
    ax.set_ylabel('share of ruled-out candidates')
    ax.set_title('Which feature ruled candidates out', fontsize=10)
    ax.legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    return True


def plot_summary(diagnostics, path):
    """One page: NROY volume, shrinkage, error trend (median over features), coverage,
    decisions and simulation counts per wave."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    plot_nroy_volume(diagnostics, None, ax=axes[0, 0])
    if diagnostics['reference']:
        plot_shrinkage(diagnostics, None, ax=axes[0, 1])
    else:
        axes[0, 1].set_visible(False)

    scored = _scored(diagnostics)
    ax = axes[0, 2]
    if scored:
        waves = [w['wave'] for w in scored]
        for name, colour in (('original', ORIGINAL_COLOUR), ('refitted', REFITTED_COLOUR)):
            values = np.array([w[f'rmse_over_sigma_{name}'] for w in scored], dtype=float)
            ax.plot(waves, np.nanmedian(values, axis=1), '-o', color=colour,
                    label=f'{name} (median)')
            ax.fill_between(waves, np.nanmin(values, axis=1), np.nanmax(values, axis=1),
                            color=colour, alpha=0.15)
        ax.axhline(1.0, color='black', linestyle=':', linewidth=1)
        ax.set_xticks(waves)
        ax.legend(fontsize=8)
    ax.set_xlabel('wave')
    ax.set_ylabel('RMSE / σ_obs (band: min-max over features)')
    ax.set_title('Held-out emulator error', fontsize=10)

    ax = axes[1, 0]
    if scored:
        for k, colour in zip(COVERAGE_LEVELS, ('#9ecae1', '#4292c6', '#08519c')):
            ax.axhline(COVERAGE_IDEAL[k], color=colour, linestyle=':', linewidth=1)
            ax.plot(waves, [w['coverage_refitted'][str(k)] for w in scored], '-o',
                    color=colour, label=f'{k}σ refitted')
            ax.plot(waves, [w['coverage_original'][str(k)] for w in scored], '--',
                    color=colour, alpha=0.6)
        ax.set_ylim(0, 1.02)
        ax.set_xticks(waves)
        ax.legend(fontsize=8)
    ax.set_xlabel('wave')
    ax.set_ylabel('share within kσ (dashed: original)')
    ax.set_title('Uncertainty calibration', fontsize=10)

    ax = axes[1, 1]
    if scored:
        for k, name in enumerate(('original', 'refitted')):
            bottom = np.zeros(len(scored))
            for outcome, colour in DECISION_COLOURS.items():
                counts = np.array([w[f'decisions_{name}'][outcome] for w in scored])
                ax.bar(np.array(waves) + (k - 0.5) * 0.4, counts, width=0.38, bottom=bottom,
                       color=colour, label=outcome.replace('_', ' ') if k == 0 else None,
                       hatch='' if name == 'refitted' else '//', edgecolor='white')
                bottom += counts
        ax.set_xticks(waves)
        ax.legend(fontsize=7)
    ax.set_xlabel('wave (hatched: original, plain: refitted)')
    ax.set_ylabel('held-out runs')
    ax.set_title('NROY verdicts vs truth', fontsize=10)

    ax = axes[1, 2]
    counts = [w for w in diagnostics['waves'] if 'n_requested' in w]
    if counts:
        waves_all = [w['wave'] for w in counts]
        bottom = np.zeros(len(counts))
        for key, colour, label in (('n_fit', REFITTED_COLOUR, 'fitted on'),
                                   ('n_held_out', '#9ecae1', 'held out'),
                                   ('n_out_of_feature_bounds', '#f2a541',
                                    'outside feature_bounds'),
                                   ('n_failed', '#d1495b', 'failed')):
            values = np.array([max(w.get(key, 0), 0) for w in counts])
            ax.bar(waves_all, values, bottom=bottom, color=colour, label=label)
            bottom += values
        ax.set_xticks(waves_all)
        ax.legend(fontsize=8)
    ax.set_xlabel('wave')
    ax.set_ylabel('simulations')
    ax.set_title('Simulations per wave', fontsize=10)

    fig.suptitle('History matching across waves', fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    return True


#: The figures, by file name, each a function of (diagnostics, path) returning whether it drew.
FIGURES = {
    'hm_summary.png': plot_summary,
    'diag_error_trend.png': plot_error_trend,
    'diag_coverage.png': plot_coverage,
    'diag_decisions.png': plot_decisions,
    'diag_nroy_volume.png': plot_nroy_volume,
    'diag_shrinkage.png': plot_shrinkage,
    'diag_rule_out_drivers.png': plot_drivers,
}


def plot_diagnostics(diagnostics, output_dir):
    """Draw every figure that has data into ``output_dir``; returns the paths written."""
    import matplotlib
    import matplotlib.pyplot as plt

    written = []
    # usetex off: CA's other plots may turn it on process-wide, and feature names are full of
    # underscores that LaTeX reads as subscripts.
    with matplotlib.rc_context({'text.usetex': False}):
        for name, draw in FIGURES.items():
            path = os.path.join(output_dir, name)
            try:
                if draw(diagnostics, path):
                    written.append(path)
            finally:
                plt.close('all')
    return written

