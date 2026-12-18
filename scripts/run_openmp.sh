#!/bin/bash
set -euo pipefail

mkdir -p build results
log="results/openmp-$(date +%Y%m%d-%H%M%S).log"
generator=${1:-scripts/generate_samples.py}
baseline=${BASELINE:-0}
inputs=(data/synthetic-{02,10}min.wav)
export OMP_DYNAMIC=FALSE OMP_PLACES=cores OMP_PROC_BIND=close

run() {
  { printf '$'; printf ' %q' "$@"; printf '\n'; } | tee -a "$log"
  "$@" 2>&1 | tee -a "$log"
}

openmp_runs() {
  local threads=$1 wav=$2 n=$3
  shift 3
  run env OMP_NUM_THREADS="$threads" ./build/openmp "$wav" "$n" "$@"
  run env OMP_NUM_THREADS="$threads" ./build/openmp "$wav" "$n" --stages "$@"
}

run date -Is
run hostname
run lscpu
run nproc
run free -h
run g++ --version
run printenv OMP_DYNAMIC OMP_PLACES OMP_PROC_BIND
run python3 "$generator" --minutes 2 10 --output-dir data
run sha256sum "${inputs[@]}"

run g++ -std=c++17 -O2 -fopenmp src/openmp.cpp -o build/openmp
if [[ $baseline == 1 ]]; then
  run g++ -std=c++17 -O2 src/sequential.cpp -o build/sequential
fi

for wav in data/fixture-*.wav; do
  if [[ $baseline == 1 ]]; then
    run ./build/sequential "$wav" 8
  fi
  openmp_runs 4 "$wav" 8 --check
done

for wav in "${inputs[@]}"; do
  for n in 2048 8192; do
    for threads in 4 8 16; do
      openmp_runs "$threads" "$wav" "$n" --check
    done
    for trial in 1 2 3; do
      run printf 'Trial %s  %s  FFT %s\n' "$trial" "$wav" "$n"
      if [[ $baseline == 1 ]]; then
        run ./build/sequential "$wav" "$n" --bench
      fi
      for threads in 4 8 16; do
        openmp_runs "$threads" "$wav" "$n"
      done
    done
  done
done

printf 'Saved %s\n' "$log"
