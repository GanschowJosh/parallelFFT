#!/bin/bash
set -euo pipefail

host=${1:-Washington}
launch=(mpirun -np 1 -hosts "$host")
inputs=(data/synthetic-{02,10}min.wav)
mkdir -p build results
log="results/sequential-$host-$(date +%Y%m%d-%H%M%S).log"

run() {
  { printf '$'; printf ' %q' "$@"; printf '\n'; } | tee -a "$log"
  "$@" 2>&1 | tee -a "$log"
}

run date -Is
run "${launch[@]}" hostname
run "${launch[@]}" lscpu
run "${launch[@]}" free -h
run "${launch[@]}" g++ --version
run "${launch[@]}" sha256sum "${inputs[@]}"
run "${launch[@]}" g++ -std=c++17 -O2 src/sequential.cpp -o build/sequential

for wav in "${inputs[@]}"; do
  for n in 2048 8192; do
    for trial in 1 2 3; do
      run printf 'Trial %s  %s  FFT %s\n' "$trial" "$wav" "$n"
      run "${launch[@]}" ./build/sequential "$wav" "$n" --bench
    done
  done
done

printf 'Saved %s\n' "$log"
