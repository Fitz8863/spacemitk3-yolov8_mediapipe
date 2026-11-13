#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ORC_CODE=backup
export LD_LIBRARY_PATH="$PWD/build:/usr/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# Backend adapters are selected independently by each exec'ed model worker.
unset LD_PRELOAD
if [[ ! -x cpp_app/build/all_cpp ]]; then
  echo 'Build first: ./build_cpp.sh' >&2
  exit 2
fi
exec cpp_app/build/all_cpp "$@"
