#!/bin/bash
set -euo pipefail

hostfile=${1:-machinefile.dsu}
launch=(mpirun --hostfile "$hostfile" -ppn 1)
inputs=(data/synthetic-{02,10}min.wav)
mkdir -p build results
log="results/mpi-scaling-$(date +%Y%m%d-%H%M%S).log"

run() {
  { printf '$'; printf ' %q' "$@"; printf '\n'; } | tee -a "$log"
  "$@" 2>&1 | tee -a "$log"
}

run date -Is
run mpirun --version
run mpic++ -show
run cat "$hostfile"
run "${launch[@]}" -np 4 bash -c 'printf "%s: %s available CPU(s)\n" "$(hostname)" "$(nproc)"'
run sha256sum "${inputs[@]}"
run mpic++ -std=c++17 -O2 src/mpi.cpp -o build/mpi

for wav in "${inputs[@]}"; do
  for n in 2048 8192; do
    for ranks in 1 2 4; do
      run "${launch[@]}" -np "$ranks" ./build/mpi "$wav" "$n" --check
    done
    for trial in 1 2 3; do
      run printf 'Trial %s  %s  FFT %s\n' "$trial" "$wav" "$n"
      for ranks in 1 2 4; do
        run "${launch[@]}" -np "$ranks" ./build/mpi "$wav" "$n"
      done
    done
  done
done

printf 'Saved %s\n' "$log"
