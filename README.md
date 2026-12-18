# Parallel Short Time Fourier Transform

This is a parallelized version of the radix-2 Cooley-Tukey algorithm written in C++ with MPI and OpenMP versions. Created for my Operating Systems and Parallel Programming class (CSC718). 

There is a report demonstrating scaling with different numbers of processes/threads.

## Build

```sh
mkdir -p build
g++ -std=c++17 -O2 src/sequential.cpp -o build/sequential
mpic++ -std=c++17 -O2 src/mpi.cpp -o build/mpi
g++ -std=c++17 -O2 -fopenmp src/openmp.cpp -o build/openmp
```

## Inputs

```sh
python3 scripts/generate_samples.py
```

This creates the test files, `data/synthetic-02min.wav`, and `data/synthetic-10min.wav`.

## Correctness

```sh
wav=data/fixture-tone-to-silence.wav
./build/sequential "$wav" 8 2
mpirun -np 4 --hostfile machinefile.dsu ./build/mpi "$wav" 8 2 --check
OMP_NUM_THREADS=4 ./build/openmp "$wav" 8 2 --check
OMP_NUM_THREADS=4 ./build/openmp "$wav" 8 2 --stages --check
```

Repeat for each `data/fixture-*.wav` before timing. The sequential program compares against a direct DFT. MPI and OpenMP use `--check` to compare against the sequential FFT.

## Performance

### OpenMP VM

```sh
wav=data/synthetic-02min.wav
./build/sequential "$wav" 2048 --bench
OMP_NUM_THREADS=4 ./build/openmp "$wav" 2048
OMP_NUM_THREADS=4 ./build/openmp "$wav" 2048 --stages
```

### Rushmore

```sh
wav=data/synthetic-02min.wav
mpirun -np 1 -hosts Washington ./build/sequential "$wav" 2048 --bench
mpirun -np 4 --hostfile machinefile.dsu -ppn 1 ./build/mpi "$wav" 2048
```

## Timing

Timing starts after reading the WAV and includes result allocation and the transforms. MPI also times sending the input and gathering the spectra. OpenMP includes twiddle setup. Verification and the sequential checksum run after timing.

## AI Use

OpenAI Codex assisted with bash scripts for running the implementations with the different parameters and the script for generating the test WAV files.
