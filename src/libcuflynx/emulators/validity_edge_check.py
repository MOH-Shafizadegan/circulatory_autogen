"""Does a calibration's best point sit at the edge of the emulator's NROY region?

A calibration on an emulator refitted by history matching is kept inside the emulator's NROY
region (``validity_domain``): points outside it cost infinity. If the true optimum lies
beyond the region, the optimiser cannot reach it and settles against the edge instead -- and
nothing in the result says so, because where that edge is cannot be seen from the parameter
values alone. This check looks, at the best point:

* **margin** -- the emulator's deciding implausibility there against the threshold. Close to
  the threshold is close to the edge.
* **box edges** -- parameters within :data:`BOX_EDGE_FRACTION` of a bound of the NROY box.
* **probe** -- a step of :data:`PROBE_FRACTION` of the NROY-box width, each way, in every
  parameter: does it leave the region? That says *which* parameters the edge is close in, and
  in which direction.
* **cost beyond the edge** -- for a step that leaves the region but stays in the box, the
  emulator's cost there (the check switched off for that one evaluation). Lower than the best
  cost means the cost is still falling across the edge: the optimum very likely lies beyond
  it. The emulator is extrapolating at that point, so this is a warning sign, not a result.

The probe evaluations go straight to the emulator, so they are not counted among the refusals
the calibration reports.
"""
import json
import os

import numpy as np

#: Share of the NROY-box width a probe steps, each way, in each parameter.
PROBE_FRACTION = 0.05

#: A parameter this close to an NROY-box bound (as a share of the box width) is at the edge.
BOX_EDGE_FRACTION = 0.02

#: Deciding implausibility above this share of the threshold counts as close to the edge.
MARGIN_FRACTION = 0.9

VERDICT_MESSAGES = {
    'interior': ('The best point is well inside the emulator\'s NROY region: the region did not '
                 'constrain the result.'),
    'near_edge': ('The best point is close to the edge of the emulator\'s NROY region. The '
                  'region may be constraining the result; check the best fit with a real '
                  'simulation (use_emulator: false).'),
    'edge_and_cost_falling_outward': (
        'The best point is at the edge of the emulator\'s NROY region AND the emulator\'s cost '
        'keeps falling just beyond it: the optimum very likely lies outside the region. The '
        'emulator is extrapolating there, so do not trust its value -- check with real '
        'simulations, or run another history-matching wave with a wider region (e.g. a larger '
        'threshold or model_discrepancy_frac) before relying on this calibration.'),
}


def check_best_point(engine, best_param_vals):
    """The edge check for ``engine`` (a ParamID on an emulator) at ``best_param_vals``.

    Returns ``None`` when the emulator's validity domain is not active -- an emulator not
    refitted by history matching, or ``validity_domain: none`` -- since there is no edge then.
    """
    helper = getattr(engine, 'sim_helper', None)
    if helper is None or not getattr(helper, 'validity_active', False):
        return None
    bundle = helper.bundle
    domain = bundle.validity_domain
    threshold = float(domain['threshold'])
    # Probe the calibrated parameters only; a BC emulator's BC inputs are the run's own BCs,
    # appended for every question asked of the emulator.
    theta = np.asarray(best_param_vals, dtype=float).reshape(-1)
    n_theta = len(theta)
    labels = [str(label) for label in bundle.param_entry_labels][:n_theta]
    mins, maxs = bundle.param_mins[:n_theta], bundle.param_maxs[:n_theta]
    width = maxs - mins
    full = getattr(helper, '_full_input', lambda rows: rows)

    _, deciding, _ = bundle.domain_implausibility(full(theta[None, :]))
    deciding = float(deciding[0])

    box_edges = []
    for i, label in enumerate(labels):
        for side, gap in (('min', theta[i] - mins[i]), ('max', maxs[i] - theta[i])):
            if width[i] > 0 and gap / width[i] <= BOX_EDGE_FRACTION:
                box_edges.append({'param': label, 'side': side,
                                  'distance_fraction': float(gap / width[i])})

    best_cost = _emulator_cost(engine, helper, theta)
    probes = []
    steps = []
    for i in range(len(theta)):
        for sign in (-1, 1):
            step = theta.copy()
            step[i] += sign * PROBE_FRACTION * width[i]
            steps.append((i, sign, step))
    in_box, probe_deciding, _ = bundle.domain_implausibility(
        full(np.array([s for _, _, s in steps])))
    for (i, sign, step), box_ok, value in zip(steps, in_box, probe_deciding):
        record = {'param': labels[i], 'direction': '+' if sign > 0 else '-',
                  'in_box': bool(box_ok),
                  'implausibility': None if not np.isfinite(value) else float(value),
                  'valid': bool(box_ok and value <= threshold)}
        if box_ok and not record['valid']:
            # Leaves the region but not the box: the emulator can still be asked, and a
            # lower cost there says the cost is falling across the edge.
            cost = _emulator_cost(engine, helper, step)
            record['emulator_cost_beyond_edge'] = cost
            record['cost_lower_than_best'] = bool(np.isfinite(cost) and np.isfinite(best_cost)
                                                  and cost < best_cost)
        probes.append(record)

    leaving = [p for p in probes if not p['valid']]
    falling = [p for p in leaving if p.get('cost_lower_than_best')]
    if falling:
        verdict = 'edge_and_cost_falling_outward'
    elif (leaving or box_edges
          or (np.isfinite(deciding) and deciding >= MARGIN_FRACTION * threshold)):
        verdict = 'near_edge'
    else:
        verdict = 'interior'
    return {'verdict': verdict, 'message': VERDICT_MESSAGES[verdict],
            'best_param_vals': theta.tolist(), 'param_labels': labels,
            'best_cost': best_cost,
            'deciding_implausibility': deciding, 'threshold': threshold,
            'margin_fraction': deciding / threshold if threshold else float('nan'),
            'box_edges': box_edges,
            'probe_fraction': PROBE_FRACTION,
            'edge_directions': [f'{p["param"]} {p["direction"]}' for p in leaving],
            'cost_falling_directions': [f'{p["param"]} {p["direction"]}' for p in falling],
            'probes': probes}


def _emulator_cost(engine, helper, theta):
    """The emulator's cost at ``theta`` with the validity check off, uncounted.

    Switched off for this one evaluation only: the point is to see the cost the emulator
    would give there, which the check would otherwise turn into infinity.
    """
    active = helper.validity_active
    counts = (helper.n_evaluated, helper.n_outside_validity)
    helper.validity_active = False
    # A prediction cached while the check was on is NaN for a refused point; drop it so this
    # evaluation predicts afresh, and drop it again after so the check never reuses ours.
    helper._features, helper._valid = None, None
    try:
        return float(engine.get_cost_from_params(np.asarray(theta, dtype=float)))
    except Exception:                                   # pragma: no cover - backend dependent
        return float('nan')
    finally:
        helper.validity_active = active
        helper.n_evaluated, helper.n_outside_validity = counts
        helper._features, helper._valid = None, None


def report_edge_check(result, output_dir=None):
    """Print the verdict and, given ``output_dir``, write ``validity_edge_check.json``."""
    if result is None:
        return None
    print(f'[emulator] NROY-edge check on the best point: {result["verdict"]}. '
          f'{result["message"]}')
    print(f'    deciding implausibility {result["deciding_implausibility"]:.3g} of threshold '
          f'{result["threshold"]:.3g}')
    if result['box_edges']:
        print('    at the NROY box edge: ' + ', '.join(
            f'{e["param"]} ({e["side"]})' for e in result['box_edges']))
    if result['edge_directions']:
        print(f'    a {100 * result["probe_fraction"]:.0f}% step leaves the region in: '
              + ', '.join(result['edge_directions']))
    if result['cost_falling_directions']:
        print('    and the emulator\'s cost keeps falling beyond the edge in: '
              + ', '.join(result['cost_falling_directions']))
    path = None
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, 'validity_edge_check.json')
        with open(path, 'w') as file:
            json.dump(result, file, indent=2, default=float)
        print(f'    details: {path}')
    return path
