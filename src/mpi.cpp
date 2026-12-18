#include <mpi.h>
#include <bits/stdc++.h>

using namespace std;

const double PI = acos(-1.0);
const double TOLERANCE = 1e-10;

enum Tags {
  WORK = 1,
  RESULT = 2
};

vector<double> read_wav(const char* path) {
  ifstream input(path, ios::binary);
  input.seekg(12); // Skip the RIFF header and look for the data chunk.

  long bytes;
  while(true) {
    char tag[4];
    input.read(tag, 4);
    bytes = 0;
    for(int i = 0; i < 4; i++) {
      bytes += long(input.get()) << (8*i);
    }
    if(tag[0] == 'd' && tag[1] == 'a' && tag[2] == 't' && tag[3] == 'a') break;
    input.seekg(bytes + bytes%2, ios::cur); // Odd-sized chunks have a pad byte.
  }

  vector<double> samples(bytes/2);
  for(double& sample : samples) {
    int low = input.get();
    int high = input.get();
    int value = low + 256*high;
    if(value >= 32768) value -= 65536;
    sample = value / 32768.0;
  }
  return samples;
}

void fft(complex<double>* spectrum, int n) {
  // Put the samples in bit-reversed order before the butterfly stages.
  for(int i = 1, j = 0; i < n; i++) {
    int bit = n/2;
    while(j & bit) {
      j ^= bit;
      bit /= 2;
    }
    j ^= bit;
    if(i < j) swap(spectrum[i], spectrum[j]);
  }

  for(int half = 1; half < n; half *= 2) {
    double angle = -PI / half;
    complex<double> step(cos(angle), sin(angle));
    for(int start = 0; start < n; start += 2*half) {
      complex<double> twiddle(1, 0);
      for(int i = 0; i < half; i++) {
        complex<double> even = spectrum[start+i];
        complex<double> odd = twiddle * spectrum[start+i+half];
        spectrum[start+i] = even + odd;
        spectrum[start+i+half] = even - odd;
        twiddle *= step;
      }
    }
  }
}

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);

  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  bool check = string(argv[argc-1]) == "--check";
  if(check) argc--;
  int fft_size = atoi(argv[2]);
  int hop = argc == 4 ? atoi(argv[3]) : max(1, fft_size/4);

  char hostname[MPI_MAX_PROCESSOR_NAME] = {};
  int hostname_length;
  MPI_Get_processor_name(hostname, &hostname_length);
  vector<char> hostnames;
  if(rank == 0) hostnames.resize(size * MPI_MAX_PROCESSOR_NAME);
  MPI_Gather(hostname, MPI_MAX_PROCESSOR_NAME, MPI_CHAR,
             hostnames.data(), MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0, MPI_COMM_WORLD);

  vector<double> samples;
  int frames = 0;
  if(rank == 0) {
    for(int p = 0; p < size; p++) {
      cout << "Rank " << p << " of " << size << " on "
           << &hostnames[p*MPI_MAX_PROCESSOR_NAME] << endl;
    }
    samples = read_wav(argv[1]);
    int n = samples.size();
    frames = n < fft_size ? 0 : 1 + (n-fft_size)/hop;
  }

  MPI_Barrier(MPI_COMM_WORLD);
  double start = MPI_Wtime();
  MPI_Bcast(&frames, 1, MPI_INT, 0, MPI_COMM_WORLD);

  vector<int> first(size), count(size);
  int next = 0;
  for(int p = 0; p < size; p++) {
    first[p] = next;
    count[p] = frames/size + (p < frames%size);
    next += count[p];
  }

  // Send each rank the samples covering its frames, including the overlap.
  int local_frames = count[rank];
  if(rank == 0) {
    for(int p = 1; p < size && count[p] > 0; p++) {
      int length = (count[p]-1)*hop + fft_size;
      MPI_Send(samples.data()+first[p]*hop, length, MPI_DOUBLE, p, WORK, MPI_COMM_WORLD);
    }
  } else if(local_frames > 0) {
    int length = (local_frames-1)*hop + fft_size;
    samples.resize(length);
    MPI_Recv(samples.data(), length, MPI_DOUBLE, 0, WORK, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
  }

  long result_frames = rank == 0 ? frames : local_frames;
  vector<complex<double>> result(result_frames*fft_size);
  for(int f = 0; f < local_frames; f++) {
    complex<double>* spectrum = result.data()+long(f)*fft_size;
    for(int i = 0; i < fft_size; i++) {
      spectrum[i] = samples[f*hop+i];
    }
    fft(spectrum, fft_size);
  }

  // Put each rank's spectra back in frame order.
  if(rank == 0) {
    for(int p = 1; p < size && count[p] > 0; p++) {
      MPI_Recv(result.data()+long(first[p])*fft_size, count[p]*fft_size,
               MPI_CXX_DOUBLE_COMPLEX, p, RESULT, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }
  } else if(local_frames > 0) {
    MPI_Send(result.data(), local_frames*fft_size, MPI_CXX_DOUBLE_COMPLEX,
             0, RESULT, MPI_COMM_WORLD);
  }
  double elapsed = MPI_Wtime()-start;

  int same = 1;
  if(rank == 0) {
    cout << "frames=" << frames << " fft_size=" << fft_size << " hop=" << hop
         << " ranks=" << size << " seconds=" << elapsed << '\n';

    if(check) {
      vector<complex<double>> expected(fft_size);
      double max_error = 0;
      for(int f = 0; f < frames && same; f++) {
        for(int i = 0; i < fft_size; i++) {
          expected[i] = samples[f*hop+i];
        }
        fft(expected.data(), fft_size);

        for(int k = 0; k < fft_size; k++) {
          complex<double> actual = result[long(f)*fft_size+k];
          double error = abs(actual-expected[k]);
          if(error > TOLERANCE*max(1.0, abs(expected[k]))) {
            cerr << "Frame " << f << ", bin " << k << ": MPI " << actual
                 << ", sequential " << expected[k] << ", error " << error << '\n';
            same = 0;
            break;
          }
          max_error = max(max_error, error);
        }
      }
      cout << "Same as sequential? " << (same ? "Yes" : "No")
           << " max_error=" << max_error << '\n';
    }
  }
  if(check) MPI_Bcast(&same, 1, MPI_INT, 0, MPI_COMM_WORLD);

  MPI_Finalize();
  return same ? 0 : 1;
}
