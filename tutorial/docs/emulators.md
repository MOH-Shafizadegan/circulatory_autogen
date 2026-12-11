# Emulators

An **emulator** is one kind of [surrogate](surrogates.md): a fast statistical stand-in for your
model. Circulatory Autogen
fits one that maps the parameters in your `params_for_id.json` to the **scalar features** of your
`obs_data.json` data items — the same numbers the cost function is computed from. Once it is
trained, calibration, sensitivity analysis, UQ/MCMC and identifiability analysis can all evaluate
the emulator instead of running the solver.

!!! warning "The training runs are paid up front"
    Training costs `num_train_samples` simulations. That is only worth it when the downstream use
    is much larger:

    * **Sobol sensitivity analysis** — `num_samples × (2M + 2)` model evaluations. Worth it.
    * **MCMC / UQ** — tens of thousands of evaluations. Worth it.
    * **Identifiability analysis** — a Hessian's worth per parameter pair. Usually worth it.
    * **A single genetic-algorithm calibration** — often *cheaper run directly*. Not worth it.

!!! note "Scope: scalar features, not waveforms"
    The emulator predicts each data item's value **after** its `operation` (`max`, `mean`,
    `max_minus_min`, …). It does not produce simulated traces, so `data_type: series` and
    `frequency` observables, prediction traces and output plots are not available in emulator
    mode — CA refuses them explicitly rather than returning something that looks plausible.
    Emulating full time series is a planned follow-up. Prediction items that reduce to a scalar
    can be emulated: see [Prediction features](#prediction-features).

!!! tip "The workflow at a glance"
    1. **Train** an emulator over the `params_for_id` box (`do_emulation`). Use
       `feature_bounds` to leave out runs a numerical artefact has corrupted.
    2. Optionally, **history match** (`./run_history_matching.sh N`): rule out the parameter
       regions the data excludes, and refit the emulator where the plausible (NROY) region is.
       This leaves a narrowed params_for_id file and a **refitted emulator** valid on that
       region, plus figures showing how much it improved.
    3. **Use** an emulator (`use_emulator`) for calibration, sensitivity analysis, UQ or
       identifiability. On the refitted emulator, parameter sets outside its NROY region are
       refused automatically (`validity_domain`).

## Installation

The emulator backend is [autoemulate](https://pypi.org/project/autoemulate/), an optional
dependency (it pulls in torch, gpytorch and lightgbm — about 750 MB — and needs Python ≥3.10,
<3.13):

```bash
pip install "libcuflynx[emulation]"
```

Everything else in CA works without it; only `do_emulation` / `use_emulator` need it. CA never
imports autoemulate unless one of those flags is set — it checks whether the package exists
without loading it, so a normal run does not pay torch's import time.

!!! tip "Two installation gotchas"
    **Pin a CPU torch.** Left alone, pip installs the CUDA build and its ~2.5 GB of `nvidia-*`
    wheels. On a machine without a GPU:

    ```bash
    pip install torch==2.12.1+cpu --index-url https://download.pytorch.org/whl/cpu
    pip install "autoemulate>=2.1,<3" --extra-index-url https://download.pytorch.org/whl/cpu
    ```

    **autoemulate 2.1.2 cannot sit alongside torch ≥ 2.13.** Its `harmonic` dependency pins
    `setuptools==68.0.0` while torch 2.13 requires `setuptools>=77.0.3`, so pip reports
    `ResolutionImpossible`. Pinning torch to 2.12.x (as above) resolves it. Without a pin, pip
    silently backtracks through several 500 MB torch wheels looking for a combination that works.

## Configuration

Two independent flags, because emulation has two steps:

```yaml
do_emulation: false   # train an emulator against the solver named by `solver`
use_emulator: false   # make the analyses evaluate the trained emulator
```

`solver:` keeps meaning the **truth solver** — the one the emulator is trained against, and the
one you compare it with. That is deliberate: switching to an emulator should not lose track of
what it is approximating.

```yaml
emulator_settings:
  # emulator_dir:            # default <param_id_output_dir>/emulators/<file_prefix>_<obs_prefix>
  models: default            # 'default', 'all', or a comma-separated list of emulator names
  num_train_samples: 128     # simulations run to build the training set
  reuse_samples: false       # refit the samples a previous run saved, instead of simulating
  sample_type: sobol         # sobol | latin_hypercube | random
  log_scale_params: false    # space the design logarithmically (needs every min > 0)
  random_seed: 0
  feature_bounds:            # {data_item_name: [min, max]}: leave runs outside them out of the fit
  test_fraction: 0.2         # held out and never trained on -- what R2/RMSE are measured on
  n_splits: 5                # autoemulate cross-validation folds
  n_iter: 10                 # hyper-parameter settings sampled per emulator
  min_r2: 0.9                # refuse to USE an emulator worse than this
  out_of_bounds: error       # error | warn | clip
  fd_rel_step: 1.0e-3        # step for the finite-difference gradient over the emulator
  include_prediction_items: false  # also emulate prediction items that have an operation
  emulated_params_to_change: null   # boundary conditions to make inputs -- see below
  validity_domain: auto      # auto | nroy | none: refuse points outside a refitted emulator's NROY region
```

The design can also be drawn in several stages (`num_stages`, `method_per_stage`, …), and
history matching has its own block, `history_matching_settings`. See
[History matching](#history-matching).

The available `models` names come from the installed autoemulate and are discoverable in code:

```python
from libcuflynx.emulators.emulator_trainer import emulator_model_names
print(emulator_model_names())   # GaussianProcessRBF, RadialBasisFunctions, LightGBM, ...
```

## Training

```bash
cd user_run_files
./run_emulator_training.sh 8      # 8 MPI processes
```

The design points are spread across MPI ranks, each runs the real solver, and rank 0 fits and
saves the emulator. The script prints the held-out R² per observable:

```
[emulator] training on 64 samples across 8 rank(s)
[emulator] saved to .../emulators/Simple_ODE_Benchmark_Simple_ODE_Benchmark_obs_data
    held-out R2   1.0000   x_{SS} (steady_state_avg benchmark/x)
    held-out R2   1.0000   y_{SS} (steady_state_avg benchmark/y)
```

**Read those numbers before using it.** They are the only thing standing between you and a set
of Sobol indices for a model you did not simulate.

!!! warning "How good an emulator you can get depends on the parameter box"
    Difficulty grows with the width of the `params_for_id` ranges, the number of parameters and
    how rough the feature is. Two worked examples from this repo, at opposite ends:

    * **`Simple_ODE_Benchmark`** — steady states of `dx/dt = -x + p`, `dy/dt = -3y + q`, i.e. a
      smooth monotone response. 64 Sobol samples give held-out R² of **0.99999** and **0.99997**.
      This is what a well-posed emulation problem looks like.
    * **`Lotka_Volterra`** — `max` of each state over the *full* declared ranges (`alpha` 0.1–7,
      `gamma` 0.1–10, the response spanning 20–3900). A 128-sample Gaussian process manages only
      about **0.2 and 0.5**, and 256 samples does not reliably improve it: `max` of an
      oscillation whose period shifts sharply with the parameters is close to discontinuous.

    If your R² is poor, the useful moves are, in order: narrow the parameter ranges to the
    region you actually care about; add samples; set `log_scale_params: true` when a bound spans
    decades; try `models: all`; and consider whether the feature is a smooth function of the
    parameters at all. What you should *not* do is lower `min_r2` to make the run proceed.

The saved directory contains:

| File | What it is |
|---|---|
| `emulator.joblib` | the fitted emulator |
| `emulator_metadata.json` | per-feature R², RMSE, MAE, bias, max abs error and nRMSE; the training box; the design; provenance |
| `training_data.npz` | the design and its simulated targets, so it can be refitted or extended without re-simulating |
| `emulator_validation.npz` | the held-out points: `theta`, the simulator's `y_true` and the emulator's `y_pred`, in real units |

### Leaving corrupted runs out of the fit: `feature_bounds`

Sometimes a few training runs give a feature value that cannot be right. A typical cause is
an artefact in the feature's computation, such as a heart rate of 136 bpm where the rest sit
at 64–75, because a dicrotic notch was counted as a second beat. Even a few such runs pull a
Gaussian process towards them and spoil its predictions for the normal runs: in a parity plot,
predictions spread vertically where the true values are nearly constant.

Give each affected feature its **valid range**, and runs outside it are left out of the fit:

```yaml
emulator_settings:
  feature_bounds:                   # {data_item_name: [min, max]}, null for an open side
    mean_heart_rate_bpm: [30, 120]
    systolic_pressure: [null, 250]
```

* A run is dropped if **any** bounded feature is outside its range. The emulator predicts all
  features together, so whole runs are dropped, and they are left out of the held-out test
  split too.
* Training prints how many runs were dropped and by which feature. The emulator metadata
  records it under `design` (`num_out_of_feature_bounds`, `out_of_feature_bounds_by_feature`,
  `feature_bounds`).
* The dropped runs **stay in `training_data.npz`**. So `reuse_samples: true` can re-fit with
  different bounds without running the simulations again.
* An unknown data item name is refused **before** any simulation runs. Bounds that leave
  fewer than 3 runs are refused too.
* History matching applies the same bounds (read from the emulator's saved settings) to the
  original design and to every wave's new runs, so a refit never takes back a dropped run.

!!! warning "Bound by what is possible, not by what you expect"
    Set the range from physiology or physics (a heart rate cannot be 300 bpm here), **not**
    from the observed data or from where most runs happen to fall. Dropping genuine but
    extreme responses teaches the emulator that they don't exist, and it will then be
    confidently wrong exactly there. If many runs fall outside the range, the model is
    probably doing something real that needs understanding, not filtering.

It is better still to fix the cause where you can. A feature computation that can go wrong
can return `NaN` for a run it cannot trust, and such runs are already dropped as failed
simulations, with no bounds needed. That also protects calibration and MCMC, which use the
same feature.

### Trying another emulator without re-running the simulations

Training is two costs: the `num_train_samples` runs of your model — minutes to hours, and the
whole reason emulators exist — and the fit, which takes seconds. `training_data.npz` above is
what makes the second one repeatable on its own:

```yaml
emulator_settings:
  reuse_samples: true        # refit what emulator_dir already holds; run no new simulations
  models: all                # ... with a different emulator,
  test_fraction: 0.3         # ... or a different split, n_iter, n_splits, min_r2, random_seed
```

```bash
./run_emulator_training.sh 1    # one rank is enough: there is nothing left to parallelise
```

The result is an ordinary emulator bundle, written over the same directory, and its metadata
records `design.reused_samples: true` so the provenance never claims simulations that run did
not perform.

!!! warning "What it does *not* do"
    * It runs **no simulations**, so `num_train_samples`, `sample_type` and `log_scale_params`
      are ignored — the saved design is what gets fitted, however many points it holds. If your
      `num_train_samples` disagrees with what was saved, CA prints the number it is really
      using rather than letting the requested one stand.
    * It needs a previous training run in `emulator_dir`. The first run has to have
      `reuse_samples: false`; that is the run that pays for the simulations.
    * `random_seed` still applies — it seeds the fit and the train/test split — so re-fitting
      with a different seed is a meaningful thing to do.
    * Samples belong to one problem. If the parameter bounds, `obs_data.json`, protocol or the
      model file have changed since they were simulated, CA **refuses** rather than refitting
      them: retrain with `reuse_samples: false` instead. Reusing them would produce an emulator
      that is confidently wrong about a study it was never trained for.

### Analysing the error

The statistics say how wrong the emulator is on average; the held-out points say
**where**, which is what decides whether the region you care about is one of the good
ones. Both are read through the bundle:

```python
from libcuflynx.emulators.emulator_bundle import EmulatorBundle
bundle = EmulatorBundle.load(emulator_dir)

for row in bundle.error_stats():
    print(row['label'], row['r2'], row['bias'], row['nrmse'])

points = bundle.error_points()      # None if the bundle predates this
# points['y_pred'] vs points['y_true']  -> parity plot
# points['residual'] vs points['theta'] -> where in the space it goes wrong
```

`residual` is **prediction minus truth**, fixed here so every consumer agrees on
the sign: positive means the emulator reads high. Why more than R²:

* **`bias`** — a feature can score a good R² and still read systematically high,
  which shifts every downstream cost rather than just adding noise to it.
* **`nrmse`** — RMSE in one feature's units says nothing against another's, so it
  is the only one of these that can rank features against each other.
* **`max_abs_error`** — an emulator that is good almost everywhere still misleads
  a calibration that walks through the one place it is not.

These points are free: training already paid to simulate them and then deliberately
did not fit to them.

## Using it

Set `use_emulator: true` and run any of the usual scripts unchanged:

```bash
./run_param_id.sh 4
./run_sensitivity_analysis.sh 4
./run_identifiability_analysis.sh
```

Nothing else in the configuration changes. To sanity-check a result, run the same analysis with
`use_emulator: false` and compare — that is what keeping `solver:` meaningful is for.

On an emulator, the genetic algorithm and CMA-ES predict each generation, and emcee and zeus
each step's walkers, in one emulator call on rank 0: one prediction of a whole population costs
about what one point does. The other ranks wait during those calls, so a calibration on an
emulator gains nothing from more than one rank.

## Prediction features

With `include_prediction_items: true`, the emulator is also trained on the `prediction_items`
that have an `operation` (see
[Prediction items as scalar features](parameter-identification.md#prediction-items-as-scalar-features)).
This is for a sensitivity analysis with `sa_options.include_prediction_items: true` on the
emulator.

- **Only scalar prediction items with an operation are included**: `data_type: constant`, or
  no data and a reducing operation such as `max`. Series items are never included. The others are skipped, with a warning that names them. An operation that returns
  more than one number is an error.
- They are the last emulator outputs, after the data_item features, named by `data_item_name`.
  The bundle lists them in `emulator_metadata.json` as `prediction_feature_labels`, and
  `EmulatorBundle.prediction_feature_labels` / `data_feature_labels` split `feature_labels`.
- The fingerprint gains a separate `prediction_sha256` covering them. `inputs_sha256` does not
  change, so an emulator trained without the option has the same fingerprint as before.
- A **calibration** (or UQ, or IA) on this emulator still fits only the data_item features. It
  does not check the prediction features, so editing a prediction item does not make the
  emulator stale for calibration, and a poorly emulated prediction feature does not stop it.
- An SA with `include_prediction_items: true` checks both: the same prediction items as at
  training (otherwise stale), and their held-out R² against `min_r2`. On an emulator trained
  without the option it stops, saying to retrain with
  `emulator_settings.include_prediction_items: true`.

To use the emulator **history matching refitted**, point `emulator_dir` at it and
`params_for_id_file` at the narrowed file written next to it. The two match each other (the
refitted emulator's box is the NROY box), and calibration or UQ is then kept inside the NROY
region automatically. See
[Keeping a calibration inside the region the refitted emulator is valid in](#keeping-a-calibration-inside-the-region-the-refitted-emulator-is-valid-in).

```yaml
params_for_id_file: <emulator_dir>/history_matching/<prefix>_params_for_id_nroy.csv
use_emulator: true
emulator_settings:
  emulator_dir: <emulator_dir>/history_matching/refitted_emulator
```

Whatever the emulator, **check the answer with one real simulation**: run the best-fit
parameters with `use_emulator: false`. It is the cheapest safeguard against an optimiser that
found an emulator error rather than a fit.

## Boundary conditions as inputs: `emulated_params_to_change`

By default the protocol is part of what an emulator was trained *at*: every `params_to_change`
value (a terminal resistance, an inflow level, a stimulus amplitude) is a hidden constant of the
surrogate, and changing one in `obs_data.json` makes CA refuse the emulator as stale. That is
right for one study, but it means a new patient or protocol needs a new emulator.

List a boundary condition under `emulated_params_to_change` and it becomes an extra emulator
input instead. Training samples it over the range you give, and a run that uses the emulator
reads its value from that run's own `obs_data.json`:

```yaml
emulator_settings:
  emulated_params_to_change:
    systemic_T/R_T: {range: [0.88e8, 1.54e8]}     # a params_to_change entry
    stim.events[0].level: {range: [0.5, 2.0]}     # a field of a protocol_shapes entry
```

The emulator then serves any obs_data whose listed BCs fall inside those ranges, without
retraining.

**What a key can be**

| Key | Becomes |
|---|---|
| a `params_to_change` name with numeric values | **one** input, shared by every experiment and sub-experiment it appears in |
| `<shape>.events[<i>].<field>` (`level`, `start`, `length`, `period`) | that field of a pacing shape; its trace is regenerated per sample |
| `<shape>.from` / `<shape>.to` | an end of a ramp shape |

Only the BCs you list become inputs, in the order you list them, after the `params_for_id`
parameters. Nothing is varied automatically, because each input costs training samples: list the
BCs that actually move your features, and give each a physically meaningful `range` (required).
Every BC you do not list stays fixed at its trained value and is still checked by the
fingerprint, so changing it still makes the emulator stale. The ranges are part of the trained
box: an obs_data whose BC lies outside its range is handled by `out_of_bounds`, exactly as a
parameter would be.

The run that uses the emulator needs no emulation settings of its own: the trained emulator
records which BCs it takes, and calibration, sensitivity analysis and MCMC append their values
from the obs_data. Those analyses vary θ only; the BCs stay at the obs_data's values.

!!! example "What it buys you"
    Both examples are in `tests/test_emulator_bc_inputs.py`. Each trains two emulators on an
    obs_data with the nominal BC, one with the BC as an input and one without, and compares them
    with simulations at a moved BC:

    | Model | BC moved | Error without the BC input | Error with it |
    |---|---|---|---|
    | `dx/dt = -x + p·u_bc` (`x_ss = p·u_bc`) | `u_bc` 1.0 → 1.8 | 44.5% (max) | 0.8% (max) |
    | `3compartment`, terminal resistance `systemic_T/R_T` | ×1.3 | 8.5% (mean) | 0.6% (mean) |

    At the nominal BC both are accurate. The emulator without the input is refused as stale at
    the new BC, which is what saves you from that 44%.

### One BC, different values per experiment: `key` and `at`

A listed BC is one input, and one input holds one value. When a BC takes different values in
different experiments or sub-experiments of a protocol, for example a respiratory period that
is spontaneous in most sub-experiments and paced in the last, list it once per group of
positions that share a value:

```yaml
emulator_settings:
  emulated_params_to_change:
    T_resp_spont: {key: lung/T_resp, at: [[0], [1], [2], [3], [4], [5, 0]], range: [3.0, 6.5]}
    T_resp_paced: {key: lung/T_resp, at: [[5, 1]],                          range: [2.0, 4.0]}
    stim_start:   {key: stim.events[0].start, at: [[2, 0]],                 range: [80, 140]}
```

* The entry's name (`T_resp_spont`) is the input's label. `key` is what it varies: a
  `params_to_change` name or a `protocol_shapes` field, as in the table above. Without `key`,
  the name is the key, which is how every existing entry keeps working.
* `at` lists the `[experiment, sub_experiment]` positions the input sets, and `[j]` means every
  sub-experiment of experiment *j*. Only those positions are written in training and read at
  use; every other position keeps its fixed value and is still fingerprinted. Without `at`,
  the input sets the BC everywhere it appears (one value for all), as before.
* **Shape fields with `at`.** A `protocol_shapes` entry is used *by name*, so the same step or
  pulse can drive several experiments. An input on one of its fields with an `at` gets **its
  own copy of the shape**, named `<shape>@<positions>`, and only its positions are pointed at
  the copy. Varying a step's `start` in experiment 2 then leaves every other experiment on the
  original step. Inputs on different fields of one shape at the same positions share one copy.
  Copies are made whenever the protocol is written or fingerprinted, never saved into an
  obs_data, and a step's times stay relative to the sub-experiment it starts in.
* Refused, by name: an `at` position where the BC does not appear; positions of one input that
  hold different values in the obs_data being read; two inputs writing the same position; and
  inputs on one shape with overlapping but different `at`, or one with `at` and one without.

Values driven by a tabular `protocol_traces` waveform cannot be listed. Vary a
`protocol_shapes` field instead, or give the entry numeric values.

## History matching

**History matching** rules parameter space *out* instead of searching for one best fit. It is a
good first step when the `params_for_id` box is wide. It finds the region that is still
consistent with the data, and you then calibrate, run UQ, or train a sharper emulator inside
it. CA runs [autoemulate](https://github.com/alan-turing-institute/autoemulate)'s built-in
`HistoryMatchingWorkflow` against your trained emulator.

For a candidate θ, the emulator's mean and variance give each scalar feature *i* an
**implausibility**

```
I_i(θ) = |z_i − E[f_i(θ)]| / sqrt(Var_emulator + Var_discrepancy + Var_obs)
```

where *z<sub>i</sub>* is the observed `value` and Var<sub>obs</sub> is its `std`². θ is
**ruled out** when the `rank`-th largest *I<sub>i</sub>* exceeds `threshold` (default 3, the
3σ rule). Everything else is **NROY**, "not ruled out yet". Each **wave** then:

1. scores `n_test_samples` candidates with the emulator. Wave 1 draws them over the whole box;
   later waves draw a Gaussian cloud around the previous wave's NROY points;
2. runs the **real solver** at `n_simulations` of the NROY candidates, spread across the MPI
   ranks;
3. refits the emulator on those simulations, so it gets sharper exactly where the plausible
   region is.

### Running it

Train an emulator first. It **must be probabilistic**, i.e. it has to predict a variance, so
use a Gaussian process:

```yaml
emulator_settings:
  models: GaussianProcessRBF
```

```bash
./run_emulator_training.sh 8
./run_history_matching.sh 8        # or: mpiexec -n 8 cuflynx-history-matching
```

The emulator is checked the same way as for any other use (`min_r2`, stale model/obs/bounds).
The script prints one line per wave:

```
[history matching] up to 5 waves of 50 simulations over 2 parameter(s) and 2 feature(s)
    wave 1: 465/10000 NROY (4.7%)
    wave 2: 9100/10000 NROY (91.0%)
[history matching] stopped: n_waves reached. Results in .../emulators/<prefix>_<obs>/history_matching
Narrowed params_for_id written to .../history_matching/<prefix>_params_for_id_nroy.csv
```

!!! note "Why the NROY fraction jumps after wave 1"
    Wave 1 samples the whole box, so its NROY fraction is the share of the box that is
    plausible. Later waves sample *around* the NROY set, so most of their candidates survive.
    The workflow stops once that fraction exceeds `frac_nroy_stop`, meaning a further wave would
    rule out little more. The size of the plausible region is best read from `nroy_bounds.csv`
    and the plots, not from the fractions of later waves.

### Settings

All in `history_matching_settings`. Except for `model_discrepancy_frac` and `plot`, each one is
the autoemulate argument of the same name.

| Setting | Default | Meaning |
|---|---|---|
| `n_waves` | 5 | maximum number of waves |
| `n_simulations` | 50 | real-solver runs per wave, used to refit the emulator |
| `n_test_samples` | 10000 | candidates scored with the emulator per wave |
| `max_retries` | 3 | redraws per wave while looking for `n_simulations` NROY candidates |
| `frac_nroy_stop` | 0.9 | stop once a wave's NROY fraction exceeds this |
| `threshold` | 3.0 | implausibility cut-off |
| `rank` | 1 | compare the rank-th largest *I<sub>i</sub>*: 1 = max over features (strictest), 2 tolerates one feature failing, … |
| `model_discrepancy_frac` | 0.0 | model-discrepancy std as a fraction of each observed value |
| `kde_implausibility` | hdr | how a `kernel_density_estimation` data item is judged: `hdr` or `likelihood_ratio` (see below) |
| `scaling_factor` | 0.1 | std of the cloud around NROY points, as a fraction of the NROY range |
| `refit_emulator_on_last_wave` | true | refit after the final wave too |
| `refit_on_all_data` | true | refit on every simulation so far (including the original training design), not just the latest wave |
| `random_seed` | 0 | makes candidate sampling repeatable |
| `validation_fraction` | 0.2 | share of each wave's simulations held out of the refit, to score it (see below) |
| `save_refitted_emulator` | true | save the refitted emulator as a bundle valid on the NROY box |
| `diagnostics` | true | record and plot behaviour across waves (see below) |
| `n_reference_samples` | 20000 | fixed sample used to measure the NROY volume (smallest resolvable volume: 1/this) |
| `hooks_external_path` | none | Python file of user hooks changing what is judged and simulated (see [User hooks](#user-hooks-what-is-judged-and-what-is-simulated)) |
| `plot` | true | save the plots below |

Some details:

* **`model_discrepancy_frac`**: autoemulate takes a single discrepancy value for all outputs.
  CA scales each feature separately, so one number would mean something different for every
  feature. CA instead adds `(frac × |z_i|)²` to each feature's observation variance, which
  gives the same denominator as above.
* **Zero-weight data items** are carried along but never rule anything out (infinite variance),
  matching how the cost ignores them.
* A data item with `std: 0` and no discrepancy is refused, because any emulator error would
  rule every θ out.
* Items whose ground truth is a distribution other than a KDE (`poisson_MLE`,
  `com_poisson_MLE`, `multimodal_gaussian`) are **refused**, with the item named. They have no
  `value`/`std`, and history matching does not support them yet. Give them weight 0 in the
  obs_data used for history matching.
* If a wave cannot find `n_simulations` NROY candidates within `max_retries`, the run **stops
  early and keeps the completed waves**. The reason is recorded in `summary.json`.

### Observations known only as measurements (KDE)

A data item with `cost_type: kernel_density_estimation` gives its ground truth as measured
samples (`"prob_dist_params": {"data_points": [...]}`) rather than a `value` and `std`. History
matching compares the emulator's prediction to a **KDE of those samples**, the same KDE the
calibration cost uses, with the same `cost_kwargs.bandwidth`. It does not reduce the samples to
a mean and std: for a skewed or multimodal data set the mean can fall where there is no data at
all.

The emulator's own uncertainty is included exactly. Its prediction is Gaussian, N(μ, v), and
the KDE is a sum of Gaussian kernels of width h, so averaging over the emulator's uncertainty
just widens every kernel:

```
p(y) = mean_j N(y ; x_j, h² + v + v_discrepancy)
```

An uncertain emulator therefore flattens the density and rules out less, just as it does for a
value/std item. `kde_implausibility` sets how that density becomes an implausibility:

* **`hdr`** (default). Take the probability *q* of the region where the density is higher
  than at the prediction, and set `I = Φ⁻¹((1 + q)/2)`. So `threshold: 3` means "outside the
  densest region holding 99.7% of the data", for **any shape** of data. That region can be
  several separate intervals, so a smaller second peak that holds a real share of the data
  stays plausible, while the gap between peaks is ruled out.
* **`likelihood_ratio`**: `I = sqrt(2·log(peak density / density at the prediction))`. This
  compares against the tallest peak only, so a smaller second peak is penalised for being
  smaller.

For a Gaussian-shaped data set both give the usual `|z − μ|/σ`. KDE items and value/std items
therefore share one scale, and `threshold` and `rank` work across a mix of them.

!!! note "Cost"
    A KDE item costs about 6 s per 10000 candidates for 200 data points (it grows linearly with
    both). This is paid each wave, and on each retry. Value/std items are essentially free.
    With very large data sets, lower `n_test_samples` or thin the data points.

With few data points (roughly 20 or fewer), the tails of the KDE come from the Gaussian kernel
rather than the data. Implausibility far out in the tails then mostly reflects the bandwidth.

### Outputs

Written to `<emulator_dir>/history_matching/`:

| File | What it is |
|---|---|
| `summary.json` | settings, why it stopped, NROY count and fraction per wave, the held-out validation, list of plots |
| `diagnostics.json`, `hm_summary.png`, `diag_*.png` | the across-wave diagnostics (see below) |
| `waves.npz` | per wave: every candidate θ (model units), its per-feature implausibility and the NROY mask |
| `simulations.npz` | every real-solver run: `theta`/`features` the emulator was fitted on (its original design included), `validation_theta`/`validation_features` the held-out runs |
| `nroy_samples.csv` | the last wave's NROY candidates |
| `nroy_bounds.csv` | original and NROY min/max for each `params_for_id` entry |
| `refitted_emulator/` | the emulator as the waves left it, as a normal emulator bundle whose box is the NROY box (see below) |
| `<params_for_id>_nroy.csv` | a copy of your params_for_id file with `min`/`max` narrowed to the NROY box |
| `wave<N>_nroy.png` | autoemulate's `plot_run`: pair plot of wave *N*'s NROY candidates, coloured by implausibility |
| `<param>_wave_evolution.png` | that parameter's NROY distribution per wave, as a violin with a box plot overlaid (autoemulate's `plot_wave_evolution` layout, plus the violin so a multimodal or skewed NROY set is visible), next to its **prior** from params_for_id |

In the wave-evolution plots, the first column, **Prior (uniform / normal / exponential)**, is
the parameter's prior from params_for_id. It is the same prior calibration and MCMC use,
including its `prior_*` values and truncation to [min, max]. The prior is a formula, not a set
of samples, so it is drawn from that formula: the violin is the density itself and the box shows
its exact quartiles. Comparing it with the waves shows how far the data, rather than the prior,
has narrowed or shifted each parameter.

Plots use model units and the `params_for_id` ranges as axis limits. A `/` in a parameter label
becomes `.` in filenames (`aortic_root/C` → `aortic_root.C_wave_evolution.png`).

The narrowed params_for_id file is the hand-off to the next step. Point `params_for_id_file` at
it and retrain the emulator inside the smaller box (usually a big jump in R²), or run
calibration/MCMC there.

### Does the emulator get better? Held-out validation and the refitted emulator

Each wave refits the emulator on new simulations in the plausible region, so it should get
better there. To measure this, `validation_fraction` (default 0.2) of each wave's simulations
are **held out of the refit**. After every wave, both the original and the refitted emulator
are scored on those same held-out runs, and at the end on all of them pooled:

```
[history matching] held-out R2 on 6 NROY run(s), original -> refitted emulator:
      0.9749 ->   0.9946   a
      0.9717 ->   0.9987   product
```

`summary.json` → `validation` holds the per-wave and pooled R² and RMSE for both. Reading them:

* The held-out runs are **NROY points**. They measure the emulator where history matching
  cares about it, and say nothing about the ruled-out rest of the box, where the refit can be
  worse. That is fine, since those regions are already ruled out.
* R² there is relative to how much the features vary *inside* the NROY region, which is small.
  That makes it a stricter test than the box-wide R² from training, so compare original with
  refitted on these numbers, not with the training R².
* The original emulator's own held-out points are not reused for this. They are part of its
  saved design, which goes into the refit.

With `save_refitted_emulator` (default on), the refitted emulator is written to
`history_matching/refitted_emulator/` as a **normal emulator bundle**:

* its box is the **NROY box**, so `out_of_bounds` refuses it outside the region it was
  refitted for;
* its `feature_r2` is the pooled held-out score, so `min_r2` checks the refit, not the
  original training. With `validation_fraction: 0` it is NaN and `min_r2` refuses it: an
  unvalidated emulator does not pass for a validated one;
* its fingerprint matches the narrowed params_for_id file written next to it.

To run calibration, sensitivity analysis or UQ on it:

```yaml
params_for_id_file: <path>/history_matching/<prefix>_params_for_id_nroy.csv
use_emulator: true
emulator_settings:
  emulator_dir: <path>/history_matching/refitted_emulator
```

### Reading a run across waves: the diagnostics

With `diagnostics: true` (the default), the run records how it behaves wave by wave. It writes
`diagnostics.json`, a one-page summary `hm_summary.png` (look at this first), and one figure
per question:

| Figure | Question | How to read it |
|---|---|---|
| `diag_nroy_volume.png` | How much of the prior box is still plausible? | NROY share of a **fixed** uniform sample of the original box, scored by each wave's emulator. Wave 0 is the emulator the run started from. *Cumulative*: a point ruled out by any wave stays out. Expect a drop that flattens; the flattening is the real stopping signal. |
| `diag_shrinkage.png` | Which parameters does the data constrain? | Per parameter and wave, the NROY 5–95% range as a share of the prior range. Values that stay near 1 mark parameters the data cannot pin down. |
| `diag_error_trend.png` | Is the emulator getting better? | Held-out RMSE divided by the observation std, original vs refitted, per feature, with 95% bootstrap intervals. Below 1, emulator error is smaller than the data noise. |
| `diag_coverage.png` | Can its uncertainty be trusted? | Share of held-out runs within 1, 2 and 3 of the emulator's predicted σ, against the ideal 68 / 95 / 99.7% (dotted). **Below** the ideal means overconfident, which wrongly rules out good parameters. Well **above** means underconfident, which rules out too little and inflates the NROY fraction. |
| `diag_decisions.png` | Are its decisions right? | Each held-out run's true NROY verdict is known from its simulated outputs. Bars count the emulator verdicts that are correct, **wrongly ruled out** (the dangerous kind) and wrongly kept, for the original and the refitted emulator. |
| `diag_rule_out_drivers.png` | What is doing the ruling out? | Per wave, the share of ruled-out candidates each feature decided. One feature ruling out nearly everything often means that observation, or the emulator for it, needs checking. |

#### Is the final emulator better? `hm_emulator_comparison.png`

One page comparing the emulator as history matching leaves it with the one it started from.
The comparison is designed to be fair:

* **Unseen by both.** The test points are every wave's held-out runs, pooled. The original
  emulator never saw any of history matching's runs, and held-out runs never enter the refits'
  training data. (The original's own test split cannot be used, because the refits are trained
  on the whole original design.)
* **Paired.** Both emulators are scored on the *same* runs. Improvements are ratios with
  paired-bootstrap 95% intervals, and every run says which emulator was closer.
* **Scope stated.** The held-out runs lie in the plausible regions history matching sampled,
  which is where it needs the emulator and where the refits concentrated. So this compares
  the emulators *there*, not over the whole prior box. The table repeats every metric on the
  runs that are truly plausible according to their simulations, a subset chosen by neither
  emulator.

| Panel | Shows |
|---|---|
| A | RMSE/σ_obs per feature, original vs final, with % change |
| B | the ratio final/original per feature with its paired 95% interval (green: a significant gain) and the median ratio |
| C | each run and feature's error under both emulators. Below the diagonal, the final one was closer; the title gives the share |
| D | calibration curve: observed against nominal coverage. Below the line is overconfident (risks ruling out good parameters), above is underconfident (rules out too little) |
| E | verdicts against the simulated truth: wrongly ruled out, wrongly kept and accuracy, with the counts behind each rate |
| F | summary table for both scopes: RMSE/σ, MAE/σ, NLPD (negative log predictive density, which rewards accuracy *and* honest uncertainty; lower is better), calibration gap, verdict accuracy, win rate |

Read the counts in E. A rate over two runs is not evidence. The same numbers are in
`diagnostics.json` under `final_comparison`.

The summary page also shows how each wave's simulations were used: fitted on, held out,
outside `feature_bounds`, or failed.

Why these, and not the per-wave NROY fraction or R²:

* A wave's own NROY fraction is relative to the cloud it drew candidates from, which shrinks
  every wave. That is why it climbs towards 100%. The fixed reference sample gives a volume
  that can be compared across waves.
* R² inside NROY is relative to the small spread of the features there, and comes from a
  handful of points. RMSE/σ_obs means the same thing for every feature and every wave.

Two caveats. The held-out runs come from the NROY region of the emulator that scored that
wave, so the decision counts test the original and refitted emulators on plausible-looking
points; they do not sample the ruled-out region. And per-wave metrics come from few points
(`validation_fraction × n_simulations`), so read the error bars; raise either setting for firmer
numbers. The reference scoring is cheap for value/std items; a KDE item adds a few seconds per
wave for the default 20000 points.

### Keeping a calibration inside the region the refitted emulator is valid in

The refitted emulator was trained around the NROY samples. Outside the NROY region it is
extrapolating, and an optimiser will *seek out* a spurious dip there rather than merely
wander into it. Its bounding box (the NROY box) is not enough: the NROY region is usually a
thin or curved shape, and most of the box's corners are far from any training run.

So the refitted emulator carries its **NROY region** (`validity_domain` in its metadata:
the observations, `threshold` and `rank` history matching used). When a calibration or UQ run
uses it, every parameter set is checked:

* inside the NROY box, **and**
* inside the NROY region: the emulator's own implausibility at that point, from its predicted
  mean and variance by the same rule history matching used, is within the threshold.

A point that fails is treated as a **failed simulation**, the path CA already takes when a
solver fails:

* calibration: its cost is infinite, so the optimiser treats it as the worst point;
* MCMC: its log-likelihood is −∞, so the proposal is rejected. This is the prior
  truncated to the NROY region, the same truncation the narrowed params_for_id applies to
  its box.

No penalty of a made-up size is added, and nothing falls back to the real solver. The check
comes from the same emulator prediction as the features, so it costs no extra emulator call,
batched MCMC included.

```yaml
use_emulator: true
emulator_settings:
  emulator_dir: <emulator_dir>/history_matching/refitted_emulator
  validity_domain: auto      # auto (default): on when the emulator carries a region
                             # nroy: required, fails at setup if the emulator has none
                             # none: off
```

The first refusal is printed once. At the end of a calibration or UQ run, each MPI rank
prints how many of its parameter sets were refused.

#### Is the best point at the edge of the region? The NROY-edge check

If the true optimum lies outside the region, the optimiser cannot reach it and settles against
the edge. Nothing in the parameter values shows that, because you cannot see where the edge is.
So at the end of a calibration on a refitted emulator, CA checks the best point itself, prints
a verdict, and writes `validity_edge_check.json` next to the results:

```
[emulator] NROY-edge check on the best point: edge_and_cost_falling_outward. The best point is
at the edge of the emulator's NROY region AND the emulator's cost keeps falling just beyond it ...
    deciding implausibility 2.97 of threshold 3
    a 5% step leaves the region in: aortic_root/C +
    and the emulator's cost keeps falling beyond the edge in: aortic_root/C +
```

What it looks at, at the best point:

* **Margin:** the emulator's implausibility there (the value compared with the threshold)
  against the threshold. Close to the threshold means close to the edge.
* **Box edges:** parameters within 2% of a bound of the NROY box.
* **Probe:** a step of 5% of the NROY-box width, each way, in every parameter. Steps that
  leave the region show *which* parameters the edge is close in, and in which direction.
* **Cost beyond the edge:** for a step that leaves the region but stays in the box, the
  emulator's cost there, with the check switched off for that one evaluation. Lower than the
  best cost means the cost is still falling across the edge.

| Verdict | Meaning | What to do |
|---|---|---|
| `interior` | well inside the region; it did not constrain the result | nothing beyond the usual real-simulation check |
| `near_edge` | close to the edge; the region may be constraining the result | check the best fit with a real simulation (`use_emulator: false`) |
| `edge_and_cost_falling_outward` | at the edge, and the cost keeps falling beyond it: the optimum very likely lies outside | don't rely on the result. Check with real simulations, or run another history-matching wave with a wider region (larger `threshold` or `model_discrepancy_frac`) |

The cost beyond the edge comes from the emulator *extrapolating*, so treat it as a warning sign,
not a value. The check costs about two emulator calls per parameter, runs only on rank 0, and
its probes are not counted among the run's refusals.

Two cautions:

* The region is the **final** emulator's NROY region, not the intersection over every
  wave's emulator.
* Gradient-based optimisers (`sp_minimize`) see an infinite cost as a wall with no direction
  back, and a finite-difference step that crosses it gives a meaningless gradient. Prefer the
  genetic algorithm, CMA-ES or MCMC on a refitted emulator, and start them inside the region,
  e.g. from the narrowed params_for_id or `nroy_samples.csv`.

### History matching an emulator with BC inputs

An emulator with [boundary conditions as inputs](#boundary-conditions-as-inputs-emulated_params_to_change)
is history matched over **θ only**. The BCs are the experiment's known conditions, not
something to infer. By default every candidate is judged, and every chosen candidate simulated,
**at this run's own BC values** (from its obs_data). The refitted emulator keeps the BCs' full
trained ranges, and records the BC values its NROY region was found at (`bc_values` in its
`validity_domain`). A later calibration on it judges region membership at those BCs.

### User hooks: what is judged and what is simulated

Some studies need a different rule. A **population** study, say, judges each candidate against
several subjects, each measured at its own BCs. That rule is the study's science, so it lives in
the study's own file, given by `history_matching_settings.hooks_external_path`. Everything else
(waves, refits, held-out validation, outputs, plots, diagnostics) stays CA's.

Mark functions with the decorators from `libcuflynx.emulators.history_matching_hooks`, each
optional:

| Hook | Signature | Default without it |
|---|---|---|
| `@hm_setup` | `setup(ctx) -> state`, once before the first wave; the result is `ctx.state` | none |
| `@hm_implausibility` | `implausibility(ctx, theta) -> I` or `(I, info)`: one value per candidate (NROY when `I <= threshold`), plus optional per-candidate arrays | the rank-th largest per-feature implausibility at the run's BCs |
| `@hm_allocation` | `allocate(ctx, theta_nroy, n) -> rows` or `(theta_rows, bc_rows)`: which runs to spend on the NROY candidates, and at which BCs | `n` NROY candidates at random, at the run's BCs |

`theta` is always `(n, n_params)` in model units. The context `ctx` gives the hooks:

* `ctx.evaluate(theta, bc_values=None)`: the current emulator's mean and variance, at the run's
  BCs or the ones given (one row for all, or one per candidate);
* `ctx.default_implausibility(theta, bc_values=None, specs=None)`: the standard rule, against
  any observations at any BCs;
* `ctx.observations(obs_path)`: another obs_data file (another subject) read through the same
  parser, giving `specs`, `bc_values`, and plain `values`/`stds`/`judged` arrays. It is
  refused if its data items differ from the emulator's features or a BC lies outside the
  trained range. With `allow_missing=True`, a subject lacking some of the items (a measurement
  not taken) is judged only on the items it has;
* `ctx.implausibility(theta)`: the rule in force (yours or the standard one), as `(I, info)`;
* `ctx.threshold`, `ctx.rank`, `ctx.settings` (your own keys may go in
  `history_matching_settings`), `ctx.specs`, `ctx.bc_values`, and the parameter and BC labels
  and boxes.

A population rule in a few lines: plausible if plausible for **at least one** subject, each at
its own BCs, with each candidate simulated at its best subject's BCs:

```python
# population_hooks.py
import glob
import numpy as np
from libcuflynx.emulators.history_matching_hooks import hm_allocation, hm_implausibility, hm_setup

@hm_setup
def subjects(ctx):
    return [ctx.observations(path, allow_missing=True)
            for path in sorted(glob.glob(ctx.settings["subject_glob"]))]

@hm_implausibility
def union(ctx, theta):
    per_subject = np.array([ctx.default_implausibility(theta, s.bc_values, s.specs)
                            for s in ctx.state])
    return per_subject.min(axis=0), {"owner": per_subject.argmin(axis=0)}

@hm_allocation
def at_owner(ctx, theta_nroy, n):
    _, info = ctx.implausibility(theta_nroy)
    picks = np.random.default_rng(0).permutation(len(theta_nroy))[:n]
    return theta_nroy[picks], np.array([ctx.state[o].bc_values for o in info["owner"][picks]])
```

```yaml
history_matching_settings:
  hooks_external_path: population_hooks.py
  subject_glob: patient_dirs/patient_*/resources/*_obs_data_*.json
  rank: 2
```

With an implausibility hook:

* The run prints which hooks it loaded.
* The **refitted emulator carries no NROY region**, because your rule cannot be re-run when the
  emulator is used later; its use is limited by its box.
* **NROY verdicts against the truth** (`diag_decisions.png`, panel E of the comparison figure)
  are left out, because a single held-out run cannot be checked against a population rule. The
  other diagnostics are drawn as usual, with "which feature ruled candidates out" reduced to
  your rule's one column.
* Hooks run on MPI rank 0. The simulations they ask for are spread over every rank as usual.

### What to watch

* **The emulator's variance drives everything.** If the emulator is very uncertain, 3σ covers
  most of the output range and nothing is ruled out. If it is *overconfident* (reported std
  smaller than its real error), the true parameters can be ruled out. Before trusting a result,
  compare the held-out errors in `emulator_validation.npz` with the emulator's predicted std.
  More training samples or tuning (`n_iter`) change this in both directions.
* History matching keeps **everything** consistent with the data. It is not a posterior. A
  parameter the data cannot constrain will stay wide, which is the correct answer.
* The stopping rule is autoemulate's. User-defined implausibility measures and stopping
  criteria are not yet supported.
* `do_history_matching: true` also runs this step inside a `cuflynx-generate-pipeline`
  bundle, right after emulator training.

## When CA refuses

An unvalidated emulator does not fail loudly; it returns plausible wrong numbers, and every
downstream index, cost and posterior inherits the error with nothing to show for it. So CA
refuses rather than proceeding quietly:

| Situation | What happens |
|---|---|
| Worst held-out R² below `min_r2` | refused at setup, naming the observable and its R² |
| A parameter, or an emulated BC, outside the training box | refused (or warns/clips, per `out_of_bounds`) |
| An emulated BC with different values in different experiments | refused: one shared input cannot hold two values |
| An `emulated_params_to_change` key that names no `params_to_change` entry or shape field, has no range, or points at a tabular trace | refused at training, naming the key |
| Parameter bounds, observables, operations, protocol or the model file changed since training | refused as **stale** — retrain |
| A `series` or `frequency` data item | refused: the emulator predicts scalars only |
| `sa_options.include_prediction_items` on an emulator trained without `include_prediction_items`, or for other prediction items | refused — retrain with `emulator_settings.include_prediction_items: true` |
| `reuse_samples: true` with no previous emulator, or one saved without its samples | refused, naming the directory it looked in — train once without the setting first |
| `reuse_samples: true` after the bounds, obs_data, protocol or model changed | refused as **stale** — retrain with `reuse_samples: false` |
| History matching with an emulator that predicts no variance (e.g. `RandomForest`) | refused: implausibility needs one — retrain with a Gaussian process |
| History matching with a data item of `std: 0` and no `model_discrepancy_frac` | refused, naming the item |
| History matching with a weighted `poisson_MLE` / `com_poisson_MLE` / `multimodal_gaussian` item | refused, naming it: give it weight 0 in the obs_data used for history matching |
| `feature_bounds` names a feature that is not an emulated data item | refused **before any simulation**, listing the valid names |
| `feature_bounds` leaves fewer than 3 training runs | refused, saying how many were left |
| `validity_domain: nroy` with an emulator that carries no NROY region | refused at setup: only an emulator refitted by history matching has one |
| A refitted emulator asked for a point outside its NROY region (`validity_domain` on) | **not** an error: treated as a failed simulation, so the cost is infinite and an MCMC proposal is rejected |
| `autoemulate` not installed | refused, naming the install command |

An emulator is an interpolant. Outside the box it was trained in it is an extrapolation with no
error estimate at all, which is why `out_of_bounds: error` is the default. A refitted emulator
goes further: with `validity_domain` on, it also refuses points *inside* its box but outside its
NROY region, and it does so as a failed run, so a calibration or MCMC run carries on rather than
stopping.

## If saving fails: `model_serialiser`

Training pays for every simulation *before* it writes anything, so a model that cannot be
pickled costs the whole run rather than just the save. Some fitted emulators hold an
uninitialised C-extension descriptor that `pickle` cannot take apart, and the run ends with:

```
TypeError: cannot pickle '_abc._abc_data' object
```

`emulator_settings.model_serialiser` decides which container is used:

| Value | Behaviour |
|---|---|
| `auto` (default) | joblib, then cloudpickle, then dill, until one works — with a warning saying which |
| `joblib` | joblib only — fail rather than switch container |
| `cloudpickle` | cloudpickle only |
| `dill` | dill only |

**None of the three is a superset of the others**, which is why `auto` falls back in order
rather than simply preferring the most capable one. Measured against autoemulate 2.1.2:

| | an object pickle cannot name | a torch-backed emulator |
|---|---|---|
| joblib | fails | works |
| cloudpickle | works | works |
| dill | works | **fails** (a `PyCapsule` it recurses on) |

So joblib stays first — it is what `autoemulate` itself writes and reads — and switching to
dill outright would break the common case to fix the rare one.

Which container wrote a bundle is recorded in `emulator_metadata.json` as `model_serialiser`,
so it reads back without the setting having to be repeated; a bundle written before the
setting existed still loads, because all three are tried. Note that a bundle saved with a
fallback needs that library present wherever it is loaded.

If a training run dies while saving, leave this at `auto` and make sure the fallbacks are
installed (`pip install "libcuflynx[emulation]"` brings them), or name one outright.

### One failure no container can fix

```
PicklingError: Can't pickle sentinel: it's not the same object as typing_extensions.sentinel
```

This one is not about the container, and changing `model_serialiser` will not help — joblib,
cloudpickle and dill all fail identically. A [PEP 661](https://peps.python.org/pep-0661/)
sentinel pickles by *name*: its `__reduce__` returns a string, and pickle stores it as a global,
checking on the way back in that the name still refers to the same object.
`typing_extensions` 4.16.0 ships one where that check cannot pass:

```python
_marker = sentinel("sentinel")     # named "sentinel", bound to _marker
```

`typing_extensions.sentinel` is the *class*, so the identity check fails for any object holding
`_marker`. CA handles it by reducing sentinels to where they actually live rather than to what
they call themselves, so nothing needs configuring — but if you meet this outside CA, the
workaround is `pip install "typing_extensions!=4.16.0"` (4.15.0 is unaffected).

## Gradients

Over an emulator the only gradient source is **finite differences on the emulator itself**. The
analytic arms (CasADi AD, Myokit CVODES FSA, AADC) all differentiate the *real* model, which is
not the function an emulator run is evaluating — using one would mean the optimiser descends a
different function than the cost it reports.

This costs `2M` emulator evaluations per gradient, which is a matrix multiply apiece rather than
`2M` simulations, so gradient-based calibration (`sp_minimize`, `multi_start_sp_minimize`) and
the Laplace identifiability analysis work normally. `do_ad` is turned off automatically, with a
message, when `use_emulator` is set.

On a refitted emulator with `validity_domain` on, a point outside the NROY region costs infinity.
A gradient-based optimiser sees that as a wall with no direction back, and a finite-difference
step that crosses it gives a meaningless gradient. Prefer the genetic algorithm, CMA-ES or MCMC
there, started inside the region.

## From Python

```python
from libcuflynx.emulators.emulator_trainer import EmulatorTrainer
from libcuflynx.param_id.paramID import CVS0DParamID

inp["do_emulation"] = True
inp["emulator_settings"] = {"num_train_samples": 200, "models": "GaussianProcessRBF"}
bundle = EmulatorTrainer.init_from_dict(inp).train()
print(dict(zip(bundle.feature_labels, bundle.meta["feature_r2"])))

inp["use_emulator"] = True
pid = CVS0DParamID.init_from_dict(inp)   # calibrates against the emulator
```

`EmulatorTrainer.init_from_dict` always builds its engine with `use_emulator` forced off, so
training runs the real solver even when the config asks for an emulator elsewhere.

History matching over that emulator:

```python
from libcuflynx.emulators import history_matching as hm

trainer = EmulatorTrainer.init_from_dict(inp)
bundle = hm.load_bundle_for(trainer, min_r2=0.9)            # checks it is current and has a variance
settings = {"n_waves": 4, "n_simulations": 30, "threshold": 3.0}
workflow = hm.run_history_matching(trainer, bundle, settings, comm=trainer.comm)

if workflow is not None:                                     # rank 0 only
    print(hm.wave_summary(workflow))
    nroy = hm.nroy_theta(workflow, bundle)                   # last wave's NROY θ, model units
    hm.save_results(workflow, bundle, trainer, settings, "hm_out",
                    params_for_id_path=inp["params_for_id_path"])
    # or just the plots, marking a known value:
    hm.plot_results(workflow, bundle, trainer, "hm_out", ref_val={"aortic_root/C": 2e-9})
```

`workflow` is autoemulate's own `HistoryMatchingWorkflow`, so its other methods are available
too. Note that it works in the emulator's scaled coordinates. Use `nroy_theta` and the saved
files for values in model units.

Calibrating on the refitted emulator, kept inside its NROY region:

```python
from libcuflynx.emulators.emulator_bundle import EmulatorBundle

refitted_dir = "hm_out/refitted_emulator"
inp["use_emulator"] = True
inp["params_for_id_path"] = "hm_out/<prefix>_params_for_id_nroy.csv"
inp["emulator_settings"] = {**inp["emulator_settings"], "emulator_dir": refitted_dir,
                            "validity_domain": "nroy"}   # "auto" does the same here
pid = CVS0DParamID.init_from_dict(inp)
pid.run()
print(pid.param_id.sim_helper.validity_report())          # how many points were refused

# Or ask the emulator directly which parameter sets it is valid for:
valid, features = EmulatorBundle.load(refitted_dir).evaluate_in_domain(thetas)
```

## Notes

* The training targets are computed through the **same code path as the cost**
  (`libcuflynx.param_id.fd_backend.observable_features`), so the emulator approximates exactly what your
  calibration is fitting rather than a second implementation of it.
* Parameters are mapped to the unit box and features are standardised before fitting. CA
  parameters routinely span a compliance near `1e-9` and a resistance near `1e8`, and autoemulate
  works in float32; the transforms are stored in the bundle and inverted on prediction.
* Modifier and grouped parameters are supported: the emulator is trained on θ — one value per
  `params_for_id` entry — not on the expanded per-parameter values.
* `params_to_change` from your protocol are held at the values they had during training, unless
  listed in `emulated_params_to_change`. Change an unlisted one and the emulator is refused as
  stale.
* The emulator carries its own settings (`emulator_metadata.json` → `settings`), and they are
  read again when it is used, by a run whose own settings may say nothing about emulation:
  `min_r2`, `fd_rel_step`, `out_of_bounds`, `feature_bounds` (applied by history matching to its
  runs) and `validity_domain`. A setting in the run's own `emulator_settings` still wins.
* A refitted emulator also carries its NROY region (`validity_domain` in the metadata: the
  observations, threshold and rank history matching used), which is what lets it decide
  NROY membership on its own.
