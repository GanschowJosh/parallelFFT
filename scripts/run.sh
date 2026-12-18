set -euo pipefail
mkdir -p build results
log="results/rushmore-$(date +%Y%m%d-%H%M%S).log"
hostfile=${1:-machinefile.dsu}
read -r -a workers <<< "${WORKERS:-4 8 16}"
inputs=(data/synthetic-{02,10}min.wav)
export OMP_DYNAMIC=FALSE OMP_PLACES=cores OMP_PROC_BIND=close

run() {
  { printf '$'; printf ' %q' "$@"; printf '\n'; } | tee -a "$log"
  "$@" 2>&1 | tee -a "$log"
}

parallel_runs() {
  local p=$1 wav=$2 n=$3
  shift 3
  run env OMP_NUM_THREADS="$p" ./build/openmp "$wav" "$n" "$@"
  run env OMP_NUM_THREADS="$p" ./build/openmp "$wav" "$n" --stages "$@"
  run mpirun -np "$p" --hostfile "$hostfile" ./build/mpi "$wav" "$n" "$@"
}

run date -Is
run hostname
run lscpu
run free -h
run g++ --version
run mpic++ -show
run mpirun --version
run cat "$hostfile"
run python3 scripts/generate_samples.py
run sha256sum "${inputs[@]}"

run g++ -std=c++17 -O2 src/sequential.cpp -o build/sequential
run g++ -std=c++17 -O2 -fopenmp src/openmp.cpp -o build/openmp
run mpic++ -std=c++17 -O2 src/mpi.cpp -o build/mpi

for wav in data/fixture-*.wav; do
  run ./build/sequential "$wav" 8
  parallel_runs "${workers[0]}" "$wav" 8 --check
done

for wav in "${inputs[@]}"; do
  for n in 2048 8192; do
    for p in "${workers[@]}"; do
      parallel_runs "$p" "$wav" "$n" --check
    done
    for trial in 1 2 3; do
      run printf 'Trial %s  %s  FFT %s\n' "$trial" "$wav" "$n"
      run ./build/sequential "$wav" "$n" --bench
      for p in "${workers[@]}"; do
        parallel_runs "$p" "$wav" "$n"
      done
    done
  done
done

printf 'Saved %s\n' "$log"
