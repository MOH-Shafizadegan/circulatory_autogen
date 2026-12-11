"""User hooks for history matching: change *what is judged* and *what is simulated*.

History matching's waves, refits, held-out validation, outputs and diagnostics are generic. What
is study-specific is how a candidate is judged and which runs are spent on it -- a population
study judges each candidate against many subjects measured at different boundary conditions, for
instance. Those choices live in the user's own file, given by
``history_matching_settings.hooks_external_path``, and are marked with the decorators below.
Nothing has to patch libcuflynx.

Three hooks, each optional:

``@hm_setup``
    ``setup(ctx) -> state``. Called once before the first wave. Whatever it returns is
    ``ctx.state`` in the other hooks -- e.g. the subjects' observations, loaded with
    :meth:`HookContext.observations`.

``@hm_implausibility``
    ``implausibility(ctx, theta) -> I`` or ``(I, info)``. ``theta`` is ``(n, n_theta)`` in model
    units; ``I`` is one implausibility per candidate, compared with ``threshold`` (a candidate
    is NROY when ``I <= threshold``). ``info`` is an optional dict of per-candidate arrays (an
    owner subject, say) that the allocation hook can ask for again. Without this hook, a
    candidate is judged as always: the rank-th largest per-feature implausibility at the run's
    own boundary conditions.

``@hm_allocation``
    ``allocate(ctx, theta_nroy, n) -> rows``. Chooses which simulations to run from the NROY
    candidates ``theta_nroy`` (``(m, n_theta)``, model units), with a budget of about ``n``.
    Returns full emulator-input rows ``(k, n_theta + n_bc)`` -- the parameters *and* the
    boundary conditions to simulate them at -- or a ``(theta_rows, bc_rows)`` pair. Without
    this hook, ``n`` NROY candidates are drawn at random and simulated at the run's own
    boundary conditions.

Everything the hooks need is on the :class:`HookContext`: the emulator (``evaluate``), the
run's observations and BCs, the threshold and rank, the settings, and a reader for any other
obs_data file (``observations``). Hooks run on MPI rank 0 only; the simulations they ask for are
spread over every rank as usual.
"""
import importlib.util
import os
import tempfile

import numpy as np

#: The hook kinds, by the attribute their decorator sets.
HOOK_KINDS = ('setup', 'implausibility', 'allocation')
_MARK = '_ca_history_matching_hook'


def _mark(kind):
    def decorate(func):
        setattr(func, _MARK, kind)
        return func
    return decorate


#: Mark ``setup(ctx) -> state``.
hm_setup = _mark('setup')
#: Mark ``implausibility(ctx, theta) -> I or (I, info)``.
hm_implausibility = _mark('implausibility')
#: Mark ``allocate(ctx, theta_nroy, n) -> rows or (theta_rows, bc_rows)``.
hm_allocation = _mark('allocation')


def load_hooks(path):
    """``{kind: function}`` for the hooks marked in the file at ``path``; ``{}`` for no path.

    Refuses a missing file, a kind marked twice, and a file that marks nothing -- a hooks file
    that silently changes nothing is the hardest mistake to see.
    """
    if not path:
        return {}
    path = os.path.abspath(os.path.expanduser(str(path)))
    if not os.path.isfile(path):
        raise FileNotFoundError(f'history_matching_settings.hooks_external_path: no file at '
                                f'{path}.')
    spec = importlib.util.spec_from_file_location('ca_history_matching_hooks', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    hooks = {}
    for name in dir(module):
        func = getattr(module, name)
        kind = getattr(func, _MARK, None)
        if kind is None or not callable(func):
            continue
        if kind in hooks:
            raise ValueError(f'{path} marks two history-matching {kind} hooks '
                             f'({hooks[kind].__name__} and {func.__name__}); mark one.')
        hooks[kind] = func
    if not hooks:
        raise ValueError(
            f'{path} defines no history-matching hook. Mark functions with '
            f'@hm_setup, @hm_implausibility or @hm_allocation (from '
            f'libcuflynx.emulators.history_matching_hooks).')
    return hooks


class SubjectObservations:
    """One obs_data file read for history matching: its observations and its BC values.

    ``specs`` are in the emulator's feature order (the form ``implausibility_matrix`` takes);
    ``bc_values`` are the values of the emulator's BC inputs in this obs_data (empty for an
    emulator without BC inputs). ``values``/``stds``/``judged`` are the value/std items as
    arrays, for hooks that want plain numbers: NaN and ``judged=False`` for an item that is
    ignored (weight 0) or judged against a KDE.
    """

    def __init__(self, path, specs, bc_values, protocol_info):
        self.path = path
        self.specs = specs
        self.bc_values = np.asarray(bc_values, dtype=float)
        self.protocol_info = protocol_info
        gaussian = [spec['kind'] == 'gaussian' for spec in specs]
        self.judged = np.asarray(gaussian, dtype=bool)
        self.values = np.array([spec['mean'] if g else np.nan
                                for spec, g in zip(specs, gaussian)])
        self.stds = np.array([np.sqrt(spec['var']) if g else np.nan
                              for spec, g in zip(specs, gaussian)])

    def __repr__(self):
        return f'SubjectObservations({os.path.basename(str(self.path))!r})'


class HookContext:
    """What a hook can see and call. Built by history matching; hooks only read it.

    Attributes:
        threshold, rank: the settings of that name.
        settings: the whole ``history_matching_settings`` block (a hook may read its own keys).
        specs: the run's own observations, in emulator feature order.
        bc_values: the run's own BC values (empty without BC inputs).
        theta_labels, theta_mins, theta_maxs: the calibrated parameters and their box.
        bc_labels, bc_mins, bc_maxs: the emulator's BC inputs and their trained ranges.
        feature_labels: the emulator's outputs.
        state: what the setup hook returned (None without one).
    """

    def __init__(self, workflow, trainer, bundle, settings, specs, obs_bc_values):
        self._workflow = workflow
        self._trainer = trainer
        self._bundle = bundle
        self.settings = dict(settings or {})
        self.threshold = float(self.settings.get('threshold', 3.0))
        self.rank = int(self.settings.get('rank', 1))
        self.specs = specs
        self.bc_values = np.asarray(obs_bc_values, dtype=float)
        n_theta = workflow.ca_n_theta
        labels = [str(label) for label in bundle.meta['param_entry_labels']]
        self.theta_labels, self.bc_labels = labels[:n_theta], labels[n_theta:]
        self.theta_mins = np.asarray(trainer.pid.param_id_info['param_mins'], dtype=float)
        self.theta_maxs = np.asarray(trainer.pid.param_id_info['param_maxs'], dtype=float)
        self.bc_mins = np.asarray(bundle.param_mins[n_theta:], dtype=float)
        self.bc_maxs = np.asarray(bundle.param_maxs[n_theta:], dtype=float)
        self.feature_labels = [str(label) for label in bundle.feature_labels]
        self.state = None

    # ------------------------------------------------------------------ the emulator

    def full_inputs(self, theta, bc_values=None):
        """``theta`` with BC values appended: the emulator's input rows, model units.

        ``bc_values`` may be None (the run's own BCs), one row ``(n_bc,)`` for every candidate,
        or one row per candidate ``(n, n_bc)``.
        """
        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        if not len(self.bc_labels):
            return theta
        bcs = self.bc_values if bc_values is None else np.asarray(bc_values, dtype=float)
        bcs = np.broadcast_to(np.atleast_2d(bcs), (len(theta), len(self.bc_labels)))
        return np.concatenate([theta, bcs], axis=1)

    def evaluate(self, theta, bc_values=None):
        """The current emulator's mean and variance at ``theta`` (and the given BCs).

        Both ``(n, n_features)`` in model units. "Current" is the emulator as refitted so far:
        a hook called in wave k sees wave k's emulator.
        """
        return self._workflow.ca_evaluate_full(self.full_inputs(theta, bc_values))

    @staticmethod
    def implausibility_matrix(specs, means, variances):
        """Per-feature implausibility ``(n, n_features)`` of predictions against ``specs``."""
        from libcuflynx.emulators.history_matching import implausibility_matrix
        return implausibility_matrix(specs, means, variances)

    @staticmethod
    def kth_largest(matrix, k):
        """The k-th largest value of each row (k=1: the maximum), ignoring nothing."""
        matrix = np.asarray(matrix, dtype=float)
        k = min(max(int(k), 1), matrix.shape[-1])
        return -np.sort(-matrix, axis=-1)[..., k - 1]

    def default_implausibility(self, theta, bc_values=None, specs=None):
        """The standard rule: the rank-th largest per-feature implausibility, ``(n,)``.

        Against ``specs`` (the run's own observations by default) at ``bc_values`` (the run's
        own BCs by default) -- so a population hook can apply it to each subject in turn.
        """
        mean, var = self.evaluate(theta, bc_values)
        return self.kth_largest(
            self.implausibility_matrix(self.specs if specs is None else specs, mean, var),
            self.rank)

    def implausibility(self, theta):
        """The rule in force -- the user's hook, or the standard one -- as ``(I, info)``."""
        return self._workflow.ca_hook_implausibility(np.atleast_2d(theta))

    # ------------------------------------------------------------------ other obs_data

    def observations(self, obs_path, allow_missing=False):
        """Read another obs_data file (another subject, say) as :class:`SubjectObservations`.

        Through the same parser the run uses, against the same emulator: refused if its data
        items are not the emulator's features, or if a BC input cannot be read from it. Only
        BC *values* and observed numbers may differ from the run's obs_data.

        With ``allow_missing``, a subject may lack some of the emulator's items (a measurement
        not taken): those are not judged for it (``kind: 'ignored'``), and it is judged on the
        items it has. An item the emulator does not predict is still refused.
        """
        from libcuflynx.emulators.bc_inputs import bc_values
        from libcuflynx.emulators.history_matching import observation_specs
        from libcuflynx.param_id.paramID import emulated_feature_labels
        from libcuflynx.parsers.PrimitiveParsers import ObsAndParamDataParser

        pid = self._trainer.pid
        parser = ObsAndParamDataParser()
        parsed = parser.parse_obs_data_json(
            param_id_obs_path=str(obs_path), pre_time=getattr(pid, 'pre_time', None),
            sim_time=getattr(pid, 'sim_time', None), model_type=getattr(pid, 'model_type', None),
            method=(getattr(pid, 'solver_info', None) or {}).get('method'))
        dt = getattr(pid, 'dt', 0.01)
        with tempfile.TemporaryDirectory() as scratch:
            obs_info = parser.process_obs_info(gt_df=parsed['gt_df'], output_dir=scratch, dt=dt)
        protocol_info = parser.process_protocol_and_weights(
            gt_df=parsed['gt_df'], protocol_info=parsed['protocol_info'], dt=dt)
        labels = emulated_feature_labels(obs_info)
        unknown = [label for label in labels if label not in self.feature_labels]
        missing = [label for label in self.feature_labels if label not in labels]
        if unknown or (missing and not allow_missing) or (
                not missing and labels != self.feature_labels):
            raise ValueError(
                f'{obs_path} does not describe the emulator\'s features: it has {labels}, the '
                f'emulator predicts {self.feature_labels}. Every obs_data history matching '
                f'reads must have the same data items'
                + ('' if allow_missing else ' (allow_missing=True judges a subject only on the '
                                            'items it has)') + '.')
        own = observation_specs(obs_info, labels,
                                self.settings.get('model_discrepancy_frac', 0.0),
                                self.settings.get('kde_implausibility', 'hdr'))
        # In the emulator's feature order; an item this subject lacks is not judged for it.
        by_label = dict(zip(labels, own))
        specs = [by_label.get(label, {'kind': 'ignored'}) for label in self.feature_labels]
        inputs = getattr(self._bundle, 'bc_inputs', None) or []
        values = bc_values(protocol_info, inputs) if inputs else np.zeros(0)
        outside = [f'{label}={v:.6g} (range [{lo:.6g}, {hi:.6g}])'
                   for label, v, lo, hi in zip(self.bc_labels, values, self.bc_mins, self.bc_maxs)
                   if not lo <= v <= hi]
        if outside:
            raise ValueError(f'{obs_path} has BC values outside the ranges the emulator was '
                             f'trained over: {", ".join(outside)}. Retrain over wider ranges.')
        return SubjectObservations(obs_path, specs, values, protocol_info)


def default_allocation(ctx, theta_nroy, n, rng):
    """``n`` NROY candidates at random, at the run's own BCs (history matching's default)."""
    theta_nroy = np.atleast_2d(theta_nroy)
    picks = rng.permutation(len(theta_nroy))[:n]
    return ctx.full_inputs(theta_nroy[picks])


def as_rows(ctx, result):
    """An allocation hook's return value as full input rows ``(k, n_theta + n_bc)``."""
    if isinstance(result, tuple) and len(result) == 2:
        theta, bcs = result
        return ctx.full_inputs(theta, bcs if len(ctx.bc_labels) else None)
    rows = np.atleast_2d(np.asarray(result, dtype=float))
    width = len(ctx.theta_labels) + len(ctx.bc_labels)
    if rows.shape[1] == len(ctx.theta_labels) and width != rows.shape[1]:
        rows = ctx.full_inputs(rows)
    if rows.shape[1] != width:
        raise ValueError(f'the allocation hook returned rows of width {rows.shape[1]}; expected '
                         f'{width} (the parameters {ctx.theta_labels} then the BCs '
                         f'{ctx.bc_labels}), or a (theta_rows, bc_rows) pair.')
    return rows
