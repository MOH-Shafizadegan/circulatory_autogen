"""Boundary conditions (``params_to_change``) as emulator inputs.

By default an emulator is trained with the protocol held fixed, so every params_to_change
value is a hidden constant of the surrogate -- and the fingerprint refuses the emulator the
moment one of them changes. Listing an entry under ``emulator_settings.emulated_params_to_change``
turns it into an extra emulator input instead: training samples it over the range given there,
and a run that uses the emulator reads its value from that run's own obs_data. One trained
emulator then serves any protocol whose BCs fall inside the trained box.

What becomes an input is the user's choice, never inferred: every BC that is added costs
training samples, and a BC that barely moves the features is pure cost. Two kinds of key:

* a ``params_to_change`` name whose leaves are numbers -- **one** input, shared by every
  (experiment, sub-experiment) it appears in;
* a numeric field of a ``protocol_shapes`` entry: ``<shape>.from`` / ``<shape>.to`` for a
  ramp, ``<shape>.events[<i>].<field>`` (level, start, length, period) for a pacing shape.

A shared input carries one value per evaluation. An obs_data that gives a listed BC different
values in different experiments cannot be represented by it and is refused rather than silently
reduced to one of them -- unless the input says *where* it applies:

    emulated_params_to_change:
      T_resp_spont: {key: lung/T_resp, at: [[0, 0], [0, 1], [1]], range: [3.0, 6.5]}
      T_resp_paced: {key: lung/T_resp, at: [[5, 1]], range: [2.0, 4.0]}
      stim_start:   {key: stim.events[0].start, at: [[2, 0]], range: [80, 140]}

``at`` lists (experiment, sub-experiment) positions; ``[j]`` means every sub-experiment of
experiment ``j``. An input with ``at`` reads and writes only those positions, so one BC can be
several inputs (here, the spontaneous and the paced respiratory period) and the rest of it stays
fixed. ``key`` is what the input varies (the params_to_change name or shape field); it defaults to
the label, which is how an entry without ``key``/``at`` behaves exactly as before.

A shape is referenced *by name* from params_to_change, so the same shape can drive several
experiments. An input on a shape field with ``at`` therefore gets its own copy of the shape --
``<shape>@<positions>`` -- and only the selected positions are pointed at it, so varying a step's
start in one experiment leaves every other experiment on the original. Inputs on different fields
of one shape at the same positions share that copy. The copy is made whenever the protocol is
written or fingerprinted, never stored in an obs_data.

Each input is a dict ``{label, key, kind, shape, event, field, min, max, at, refs, clone}``; the
list of them is stored in the bundle metadata as ``bc_inputs``, so a run that uses the emulator
needs no emulation settings of its own to know which BCs to read.
"""
import copy
import re

import numpy as np

#: The fields of a pacing event that make sense to vary continuously. ``multiplier`` is left
#: out on purpose: it is a repeat count (an integer, and 0 means "unbounded").
EVENT_FIELDS = ('level', 'start', 'length', 'period')
RAMP_FIELDS = ('from', 'to')

_EVENT_KEY = re.compile(r'^(?P<shape>.+)\.events\[(?P<event>\d+)\]\.(?P<field>\w+)$')
_RAMP_KEY = re.compile(r'^(?P<shape>.+)\.(?P<field>from|to)$')

#: What a varied value is replaced with in the fingerprint: the emulator is trained over it,
#: so its value in the obs_data at hand is an input, not part of what was trained against.
EMULATED_MARKER = '<emulated>'


class BCInputError(ValueError):
    """An ``emulated_params_to_change`` entry that cannot be an emulator input."""


# ---------------------------------------------------------------------- leaves

def _leaves(value):
    """``(exp_idx, sub_idx, leaf)`` for every leaf of a params_to_change entry."""
    found = []
    if not isinstance(value, (list, tuple)):
        return [(0, 0, value)]
    for exp_idx, row in enumerate(value):
        if isinstance(row, (list, tuple)):
            found.extend((exp_idx, sub_idx, leaf) for sub_idx, leaf in enumerate(row))
        else:
            found.append((exp_idx, None, row))
    return found


def _is_number(leaf):
    return isinstance(leaf, (int, float, np.integer, np.floating)) and not isinstance(leaf, bool)


def _shape_references(protocol_info):
    """Names of the shapes that some params_to_change entry actually uses."""
    return {leaf for value in (protocol_info.get('params_to_change') or {}).values()
            for _, _, leaf in _leaves(value) if isinstance(leaf, str)}


def _length_key(event):
    # A pacing event's length may be written `length` (.mmt) or `duration` (Myokit's API).
    return 'duration' if 'duration' in event and 'length' not in event else 'length'


# ---------------------------------------------------------------------- spec

def resolve_bc_inputs(protocol_info, emulated):
    """Turn ``emulated_params_to_change`` into the list of BC input dicts, in the order given.

    Every refusal here is a config error that would otherwise surface as a confusing shape or
    key error a hundred simulations into training.
    """
    if not emulated:
        return []
    if not isinstance(emulated, dict):
        raise BCInputError(
            f'emulator_settings.emulated_params_to_change must map each BC to '
            f'{{range: [min, max]}}, got {type(emulated).__name__}.')
    params_to_change = protocol_info.get('params_to_change') or {}
    shapes = protocol_info.get('protocol_shapes') or {}
    referenced = _shape_references(protocol_info)

    inputs = []
    for label, entry in emulated.items():
        label = str(label)
        lo, hi = _range(label, entry)
        key = str(entry.get('key', label))
        at = _parse_at(label, entry.get('at'))
        base = {'label': label, 'key': key, 'shape': None, 'event': None, 'field': None,
                'min': lo, 'max': hi, 'at': None, 'refs': None, 'clone': None}
        if key in params_to_change:
            leaves = _leaves(params_to_change[key])
            traces = sorted({leaf for _, _, leaf in leaves if isinstance(leaf, str)})
            if traces:
                raise BCInputError(
                    f'emulated_params_to_change["{key}"]: that params_to_change entry uses the '
                    f'trace(s)/shape(s) {traces}, so it has no single number to vary. Vary a '
                    f'field of the shape instead (e.g. "<shape>.events[0].level"), or give the '
                    f'entry numeric values.')
            if not leaves or not all(_is_number(leaf) for _, _, leaf in leaves):
                raise BCInputError(
                    f'emulated_params_to_change["{key}"]: params_to_change["{key}"] has no '
                    f'numeric value to vary.')
            positions = None if at is None else _select_positions(
                label, [(j, k) for j, k, _ in leaves], at)
            inputs.append(dict(base, kind='value', at=positions))
            continue

        match = _EVENT_KEY.match(key)
        if match:
            shape_name, event_idx, field = (match['shape'], int(match['event']), match['field'])
            shape = _referenced_shape(key, shape_name, shapes, referenced)
            if shape.get('type') == 'ramp':
                raise BCInputError(f'emulated_params_to_change["{key}"]: "{shape_name}" is a '
                                   f'ramp; vary "{shape_name}.from" or "{shape_name}.to".')
            if field not in EVENT_FIELDS:
                raise BCInputError(
                    f'emulated_params_to_change["{key}"]: "{field}" cannot be varied; an event '
                    f'field must be one of {", ".join(EVENT_FIELDS)}.')
            events = shape.get('events') or []
            if event_idx >= len(events):
                raise BCInputError(
                    f'emulated_params_to_change["{key}"]: "{shape_name}" has {len(events)} '
                    f'event(s), so there is no event {event_idx}.')
            stored = _length_key(events[event_idx]) if field == 'length' else field
            if stored not in events[event_idx]:
                raise BCInputError(
                    f'emulated_params_to_change["{key}"]: event {event_idx} of "{shape_name}" '
                    f'does not set "{field}", so there is no value to vary.')
            inputs.append(_with_shape_at(
                dict(base, kind='event', shape=shape_name, event=event_idx, field=field),
                label, at, params_to_change))
            continue

        match = _RAMP_KEY.match(key)
        if match and match['shape'] in shapes:
            shape_name, field = match['shape'], match['field']
            shape = _referenced_shape(key, shape_name, shapes, referenced)
            if shape.get('type') != 'ramp':
                raise BCInputError(f'emulated_params_to_change["{key}"]: "{shape_name}" is not a '
                                   f'ramp, so it has no "{field}".')
            inputs.append(_with_shape_at(dict(base, kind='ramp', shape=shape_name, field=field),
                                         label, at, params_to_change))
            continue

        raise BCInputError(
            f'emulated_params_to_change["{key}"] names neither a params_to_change entry '
            f'({sorted(params_to_change)}) nor a protocol_shapes field '
            f'("<shape>.events[<i>].<field>" or "<shape>.from/to", shapes: {sorted(shapes)}).')

    labels = [item['label'] for item in inputs]
    if len(set(labels)) != len(labels):
        raise BCInputError(f'emulated_params_to_change lists a BC twice: {labels}')
    _check_no_overlap(inputs)
    # Checked here as well as at use: an obs_data that already gives the BC different values
    # per experiment is telling us one shared input is the wrong model of it.
    bc_values(protocol_info, inputs)
    return inputs


def _range(key, entry):
    if not isinstance(entry, dict) or 'range' not in entry:
        raise BCInputError(f'emulated_params_to_change["{key}"] needs a range: '
                           f'{{range: [min, max]}}.')
    bounds = entry['range']
    extra = sorted(set(entry) - {'range', 'key', 'at'})
    if extra:
        raise BCInputError(f'emulated_params_to_change["{key}"] has unknown setting(s) {extra}; '
                           f'the settings are "range" (required), "key" and "at".')
    try:
        lo, hi = (float(v) for v in bounds)
    except (TypeError, ValueError):
        raise BCInputError(f'emulated_params_to_change["{key}"].range must be [min, max], '
                           f'got {bounds!r}.') from None
    if not (np.isfinite(lo) and np.isfinite(hi)) or lo >= hi:
        raise BCInputError(f'emulated_params_to_change["{key}"].range is [{lo}, {hi}]; it needs '
                           f'finite bounds with min < max.')
    return lo, hi


def _referenced_shape(key, shape_name, shapes, referenced):
    if shape_name not in shapes:
        raise BCInputError(f'emulated_params_to_change["{key}"]: there is no protocol_shapes '
                           f'entry "{shape_name}" (shapes: {sorted(shapes)}).')
    if shape_name not in referenced:
        raise BCInputError(f'emulated_params_to_change["{key}"]: protocol_shapes["{shape_name}"] '
                           f'is not used by any params_to_change entry, so varying it changes '
                           f'nothing.')
    return shapes[shape_name]


def _parse_at(label, at):
    """``at`` as a list of ``(experiment, sub_experiment or None)``; None when not given."""
    if at is None:
        return None
    if not isinstance(at, (list, tuple)) or not at:
        raise BCInputError(f'emulated_params_to_change["{label}"].at must be a non-empty list of '
                           f'[experiment, sub_experiment] (or [experiment]) positions, got {at!r}.')
    out = []
    for item in at:
        item = list(item) if isinstance(item, (list, tuple)) else [item]
        if not 1 <= len(item) <= 2 or not all(
                isinstance(v, (int, np.integer)) and not isinstance(v, bool) and v >= 0
                for v in item):
            raise BCInputError(f'emulated_params_to_change["{label}"].at: {item!r} is not an '
                               f'[experiment, sub_experiment] or [experiment] position.')
        out.append((int(item[0]), int(item[1]) if len(item) == 2 else None))
    return out


def _select_positions(label, available, at):
    """The positions of ``available`` that ``at`` names, sorted, refusing any that do not exist.

    ``available`` is ``(experiment, sub_experiment)`` pairs (sub_experiment is None for an
    experiment given as one scalar). ``(j, None)`` in ``at`` selects every position of
    experiment j.
    """
    chosen = set()
    for j, k in at:
        hits = [(e, s) for e, s in available
                if e == j and (k is None or s == k or (s is None and k == 0))]
        if not hits:
            where = f'experiment {j}' + ('' if k is None else f', sub-experiment {k}')
            raise BCInputError(
                f'emulated_params_to_change["{label}"].at names {where}, where the BC does not '
                f'appear (it does at {sorted(available, key=_position_key)}).')
        chosen.update(hits)
    return [list(position) for position in sorted(chosen, key=_position_key)]


def _position_key(position):
    j, k = position
    return (j, -1 if k is None else k)


def _shape_refs(params_to_change, shape_name):
    """Every ``[key, experiment, sub_experiment]`` where params_to_change uses the shape."""
    return [[key, j, k] for key, value in params_to_change.items()
            for j, k, leaf in _leaves(value) if leaf == shape_name]


def _with_shape_at(item, label, at, params_to_change):
    """Give a shape input with ``at`` the positions it owns and the name of its shape copy."""
    if at is None:
        return item
    refs = _shape_refs(params_to_change, item['shape'])
    positions = _select_positions(label, [(j, k) for _, j, k in refs], at)
    chosen = {tuple(p) for p in positions}
    item['at'] = positions
    item['refs'] = [ref for ref in refs if (ref[1], ref[2]) in chosen]
    tag = '+'.join(f'{j}.{"*" if k is None else k}' for j, k in positions)
    item['clone'] = f'{item["shape"]}@{tag}'
    return item


def _check_no_overlap(inputs):
    """Refuse two inputs that would write the same thing.

    Two inputs on one params_to_change entry may not share a position; two on one shape must
    use the same ``at`` (they share its copy) or disjoint ones, and an input without ``at`` --
    which varies the original shape everywhere -- cannot be mixed with copies of it.
    """
    for a_idx, a in enumerate(inputs):
        for b in inputs[a_idx + 1:]:
            if a['kind'] == 'value' and b['kind'] == 'value' and a['key'] == b['key']:
                if a['at'] is None or b['at'] is None or (
                        {tuple(p) for p in a['at']} & {tuple(p) for p in b['at']}):
                    raise BCInputError(
                        f'emulated_params_to_change "{a["label"]}" and "{b["label"]}" both set '
                        f'params_to_change["{a["key"]}"] at the same position(s). Give them '
                        f'disjoint "at" positions.')
            elif a['kind'] != 'value' and b['kind'] != 'value' and a['shape'] == b['shape']:
                same_field = (a['kind'], a['event'], a['field']) == (b['kind'], b['event'],
                                                                     b['field'])
                if (a['at'] is None) != (b['at'] is None):
                    raise BCInputError(
                        f'emulated_params_to_change "{a["label"]}" and "{b["label"]}" vary '
                        f'protocol_shapes["{a["shape"]}"] one everywhere and one at chosen '
                        f'positions. Give both an "at", or neither.')
                if a['at'] is None:
                    if same_field:
                        raise BCInputError(f'emulated_params_to_change "{a["label"]}" and '
                                           f'"{b["label"]}" vary the same shape field.')
                    continue
                pa, pb = {tuple(p) for p in a['at']}, {tuple(p) for p in b['at']}
                if pa != pb and pa & pb:
                    raise BCInputError(
                        f'emulated_params_to_change "{a["label"]}" and "{b["label"]}" use '
                        f'protocol_shapes["{a["shape"]}"] at overlapping but different "at" '
                        f'positions. Inputs on one shape need the same "at" (they share one '
                        f'copy of it) or disjoint ones.')
                if pa == pb and same_field:
                    raise BCInputError(f'emulated_params_to_change "{a["label"]}" and '
                                       f'"{b["label"]}" vary the same shape field at the same '
                                       f'positions.')


def _ensure_clones(protocol_info, inputs):
    """Make each ``at`` shape input's copy, and point its positions at it. Idempotent.

    The copy is taken from the original shape the first time; afterwards the positions already
    refer to it and nothing changes, so this can run before every write.
    """
    params_to_change = protocol_info.get('params_to_change') or {}
    shapes = protocol_info.get('protocol_shapes') or {}
    for item in inputs or []:
        if item.get('kind') == 'value' or not item.get('clone'):
            continue
        clone = item['clone']
        if clone not in shapes:
            shapes[clone] = copy.deepcopy(shapes[item['shape']])
        for key, j, k in item['refs']:
            params_to_change[key] = _replace_leaves_at(params_to_change[key], [[j, k]], clone,
                                                       only=item['shape'])
    protocol_info['protocol_shapes'] = shapes


def _shape_for(item, protocol_info):
    """The shape an input reads and writes: its copy once made, else the original."""
    shapes = protocol_info.get('protocol_shapes') or {}
    if item.get('clone') and item['clone'] in shapes:
        return shapes[item['clone']]
    return shapes.get(item['shape'])


# ---------------------------------------------------------------------- values

def bc_values(protocol_info, inputs):
    """The value of every BC input in ``protocol_info``, in input order.

    Refuses a ``value`` BC whose leaves differ between experiments: one shared input cannot
    hold two values at once, and picking one would answer about a protocol nobody ran.
    """
    values = []
    params_to_change = protocol_info.get('params_to_change') or {}
    shapes = protocol_info.get('protocol_shapes') or {}
    for item in inputs:
        kind, key = item['kind'], item['key']
        if kind == 'value':
            if key not in params_to_change:
                raise BCInputError(
                    f'the emulator takes the BC "{key}" as an input, but this obs_data has no '
                    f'params_to_change["{key}"] to read it from.')
            leaves = [float(leaf) if _is_number(leaf) else leaf
                      for j, k, leaf in _leaves(params_to_change[key])
                      if item.get('at') is None or [j, k] in item['at']]
            if not leaves or not all(isinstance(leaf, float) for leaf in leaves):
                raise BCInputError(f'params_to_change["{key}"] must be numeric to be read as an '
                                   f'emulator input, got {params_to_change[key]!r}.')
            if not np.allclose(leaves, leaves[0], rtol=1e-12, atol=0.0):
                where = ('across experiments' if item.get('at') is None
                         else f'at the positions {item["at"]} of input "{item["label"]}"')
                raise BCInputError(
                    f'params_to_change["{key}"] takes different values {where} '
                    f'({params_to_change[key]!r}), but one emulator input holds one value. '
                    f'Split it into inputs with an "at" for each group of positions that share '
                    f'a value, e.g. {{label: {{key: "{key}", at: [[0, 0], [1, 0]], '
                    f'range: [...]}}}}.')
            values.append(leaves[0])
            continue
        if item.get('refs'):
            values.append(_shape_value_at_refs(item, params_to_change, shapes))
            continue
        shape = shapes.get(item['shape'])
        if shape is None:
            raise BCInputError(f'the emulator takes the BC "{key}" as an input, but this '
                               f'obs_data has no protocol_shapes["{item["shape"]}"].')
        if kind == 'ramp':
            values.append(float(shape[item['field']]))
        else:
            event = (shape.get('events') or [])[item['event']]
            field = _length_key(event) if item['field'] == 'length' else item['field']
            values.append(float(event[field]))
    return np.asarray(values, dtype=float)


def _read_field(shape, item):
    if item['kind'] == 'ramp':
        return float(shape[item['field']])
    event = (shape.get('events') or [])[item['event']]
    return float(event[_length_key(event) if item['field'] == 'length' else item['field']])


def _shape_value_at_refs(item, params_to_change, shapes):
    """An ``at`` shape input's value: its field, read from the shape at each of its positions.

    The positions must all reference the input's shape (or its copy) and agree on the value.
    """
    found = []
    for key, j, k in item['refs']:
        leaves = {(e, s): leaf for e, s, leaf in _leaves(params_to_change.get(key, []))}
        name = leaves.get((j, k))
        if name not in (item['shape'], item['clone']) or name not in shapes:
            where = f'params_to_change["{key}"] at experiment {j}' + (
                '' if k is None else f', sub-experiment {k}')
            raise BCInputError(
                f'the emulator reads the BC input "{item["label"]}" from protocol_shapes'
                f'["{item["shape"]}"] at {where}, but this obs_data puts {name!r} there.')
        found.append(_read_field(shapes[name], item))
    if not np.allclose(found, found[0], rtol=1e-12, atol=0.0):
        raise BCInputError(
            f'the BC input "{item["label"]}" ({item["key"]}) takes different values at its '
            f'positions {item["at"]}: {found}. One input holds one value; split the positions '
            f'into inputs that each share one.')
    return found[0]


def apply_bc_values(protocol_info, inputs, values):
    """Write ``values`` into ``protocol_info`` in place, and re-expand any shape touched.

    In place because the solver helper holds this very dict (``set_protocol_info`` keeps a
    reference), so a copy would change nothing the simulation sees.
    """
    from libcuflynx.utilities.protocol_shapes import materialise_shapes

    touched = set()
    params_to_change = protocol_info.get('params_to_change') or {}
    _ensure_clones(protocol_info, inputs)
    for item, value in zip(inputs, values):
        value = float(value)
        if item['kind'] == 'value':
            params_to_change[item['key']] = (
                _replace_leaves(params_to_change[item['key']], value) if item.get('at') is None
                else _replace_leaves_at(params_to_change[item['key']], item['at'], value))
            continue
        shape = _shape_for(item, protocol_info)
        if item['kind'] == 'ramp':
            shape[item['field']] = value
        else:
            event = shape['events'][item['event']]
            event[_length_key(event) if item['field'] == 'length' else item['field']] = value
        touched.add(item.get('clone') or item['shape'])
    if touched:
        traces = protocol_info.get('protocol_traces') or {}
        # The expanded trace of the old shape would otherwise "disagree" with the new one.
        for name in touched:
            traces.pop(name, None)
        materialise_shapes(protocol_info)


def _replace_leaves(value, new):
    if not isinstance(value, (list, tuple)):
        return new
    return [[new for _ in row] if isinstance(row, (list, tuple)) else new for row in value]


def _replace_leaves_at(value, positions, new, only=None):
    """``value`` with the leaves at ``positions`` replaced by ``new``.

    With ``only``, a leaf is replaced only if it currently equals it (used to point a shape's
    positions at its copy without touching another shape that happens to share them).
    """
    wanted = {tuple(p) for p in positions}

    def pick(j, k, leaf):
        hit = (j, k) in wanted or (j, None) in wanted
        return new if hit and (only is None or leaf == only) else leaf

    if not isinstance(value, (list, tuple)):
        return pick(0, 0, value)
    out = []
    for j, row in enumerate(value):
        if isinstance(row, (list, tuple)):
            out.append([pick(j, k, leaf) for k, leaf in enumerate(row)])
        else:
            out.append(pick(j, None, row))
    return out


class preserved_protocol:
    """Restore ``protocol_info``'s BC-bearing parts on exit, in place.

    Training writes a different BC into the shared protocol for every sample; without this the
    engine is left holding the last sample's protocol, and anything that reads it afterwards
    (plots, validation, the fingerprint) describes a protocol that was never asked for.
    """

    _KEYS = ('params_to_change', 'protocol_shapes', 'protocol_traces')

    def __init__(self, protocol_info):
        self.protocol_info = protocol_info

    def __enter__(self):
        self._saved = {key: copy.deepcopy(self.protocol_info[key])
                       for key in self._KEYS if key in self.protocol_info}
        return self.protocol_info

    def __exit__(self, *exc):
        for key in self._KEYS:
            current = self.protocol_info.get(key)
            if key not in self._saved:
                self.protocol_info.pop(key, None)
            elif isinstance(current, dict):
                current.clear()
                current.update(self._saved[key])
            else:
                self.protocol_info[key] = self._saved[key]
        return False


# ---------------------------------------------------------------------- fingerprint

def masked_protocol(protocol_info, inputs):
    """params_to_change and protocol_shapes with every emulated value replaced by a marker.

    What the fingerprint hashes instead of the raw values: a BC that is an input may take any
    value in its range, while every other BC is still something the emulator was trained at.
    """
    working = {'params_to_change': copy.deepcopy(protocol_info.get('params_to_change') or {}),
               'protocol_shapes': copy.deepcopy(protocol_info.get('protocol_shapes') or {})}
    # Copies first, as a write would make them: a value at the positions an input owns is an
    # input, while the same shape at every other position is still part of the trained protocol.
    if any(item.get('clone') for item in inputs or []):
        _ensure_clones(working, inputs)
    params_to_change, shapes = working['params_to_change'], working['protocol_shapes']
    for item in inputs or []:
        if item['kind'] == 'value' and item['key'] in params_to_change:
            params_to_change[item['key']] = (
                _replace_leaves(params_to_change[item['key']], EMULATED_MARKER)
                if item.get('at') is None else
                _replace_leaves_at(params_to_change[item['key']], item['at'], EMULATED_MARKER))
        elif (item.get('clone') or item.get('shape')) in shapes:
            shape = shapes[item.get('clone') or item['shape']]
            if item['kind'] == 'ramp':
                shape[item['field']] = EMULATED_MARKER
            else:
                events = shape.get('events') or []
                if item['event'] < len(events):
                    event = events[item['event']]
                    field = _length_key(event) if item['field'] == 'length' else item['field']
                    event[field] = EMULATED_MARKER
    return params_to_change, shapes


def fingerprint_entries(inputs):
    """The part of each BC input that defines the trained box (not the obs_data value)."""
    entries = []
    for item in inputs or []:
        entry = {'label': item['label'], 'kind': item['kind'], 'min': float(item['min']),
                 'max': float(item['max'])}
        # Only when used, so an emulator trained before per-experiment inputs keeps its
        # fingerprint.
        if item.get('key', item['label']) != item['label']:
            entry['key'] = item['key']
        if item.get('at') is not None:
            entry['at'] = [list(p) for p in item['at']]
        entries.append(entry)
    return entries


# ---------------------------------------------------------------------- use

def configure_bc_inputs(helper, protocol_info):
    """Hand an emulator helper the BC values of the run's own protocol.

    Shared by every consumer of an emulator (param id, SA) so they cannot disagree on where a
    BC input's value comes from. A no-op for an emulator trained without BC inputs.
    """
    inputs = getattr(helper.bundle, 'bc_inputs', None) or []
    if not inputs:
        return
    helper.set_bc_values(bc_values(protocol_info, inputs))
