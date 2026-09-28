"""History matching over a trained emulator, using autoemulate's built-in workflow.

Run through ``user_run_files/run_history_matching.sh <num_processors>``, or directly:

    mpiexec -n 4 cuflynx-history-matching

Needs an emulator trained first (``cuflynx-train-emulator``, ``do_emulation: true``) for the
same model, params_for_id and obs_data; it must be probabilistic (e.g. a Gaussian process),
because implausibility needs the emulator's variance. Settings are read from
``history_matching_settings``. The truth-model simulations of each wave use the solver named
by ``solver:`` and are spread across the MPI ranks.

Results go to ``<emulator_dir>/history_matching/`` -- see
``libcuflynx.emulators.history_matching.save_results``.
"""
import os
import sys

# Not `from mpi4py import MPI`, for the same reason as train_emulator_run_script (#396).
from libcuflynx.utilities.mpi_utils import get_MPI as _get_MPI

from libcuflynx.emulators.emulator_trainer import EmulatorTrainer, require_autoemulate
from libcuflynx.emulators.history_matching import (HISTORY_MATCHING_SUBDIR, load_bundle_for,
                                                   run_history_matching, save_results)
from libcuflynx.parsers.PrimitiveParsers import YamlFileParser
from libcuflynx.scripts import _cli

MPI = _get_MPI()


def history_matching(inp_data_dict=None):
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    require_autoemulate()

    yaml_parser = YamlFileParser()
    inp_data_dict = yaml_parser.parse_user_inputs_file(
        inp_data_dict, obs_path_needed=True, do_generation_with_fit_parameters=False)
    settings = inp_data_dict['history_matching_settings']

    trainer = EmulatorTrainer.init_from_dict(inp_data_dict, comm=comm)
    bundle = load_bundle_for(trainer,
                             min_r2=(inp_data_dict.get('emulator_settings') or {}).get('min_r2'))
    if rank == 0:
        print(f'History matching with {comm.Get_size()} MPI rank(s) over the emulator in '
              f'{trainer.output_directory()} ({bundle.meta.get("model_name")})')

    workflow = run_history_matching(trainer, bundle, settings, comm=comm)
    if rank != 0:
        return None

    output_dir = os.path.join(trainer.output_directory(), HISTORY_MATCHING_SUBDIR)
    summary = save_results(workflow, bundle, trainer, settings, output_dir,
                           params_for_id_path=inp_data_dict.get('params_for_id_path'))
    for wave in summary['waves']:
        print(f'    wave {wave["wave"]}: {wave["n_nroy"]}/{wave["n_candidates"]} NROY '
              f'({100 * wave["nroy_fraction"]:.1f}%)')
    print(f'[history matching] stopped: {summary["stop_reason"]}. Results in {output_dir}')
    if summary['narrowed_params_for_id']:
        print(f'Narrowed params_for_id written to {summary["narrowed_params_for_id"]}')
    return summary


def main(argv=None):
    """Entry point for the ``cuflynx-history-matching`` command."""
    parser = _cli.build_parser(
        'Rule out implausible regions of parameter space by history matching over a trained '
        'emulator (autoemulate HistoryMatchingWorkflow), refining the emulator each wave.')
    args = parser.parse_args(argv)
    inp_data_dict = _cli.load_user_inputs(args)
    return _cli.run_stage(lambda: history_matching(inp_data_dict), MPI)


if __name__ == '__main__':
    sys.exit(main())
