#!/bin/bash
if [[ $# -eq 0 ]] ; then
    echo 'usage is ./run_history_matching.sh num_processors'
    exit 1
fi

# This script's own directory, using builtins only: dirname needs a working PATH, and a
# broken PATH is precisely the situation the helper below exists to report on.
_cuflynx_dir="${BASH_SOURCE[0]%/*}"
[ "${_cuflynx_dir}" = "${BASH_SOURCE[0]}" ] && _cuflynx_dir="."
source "${_cuflynx_dir}/cuflynx_entry_point.sh"
require_cuflynx cuflynx-history-matching libcuflynx.scripts.history_matching_run_script || exit 1

echo "History matching with $1 processors"
echo "(needs an emulator trained first: ./run_emulator_training.sh N)"

mpiexec -n "$1" "${cuflynx_cmd[@]}"
