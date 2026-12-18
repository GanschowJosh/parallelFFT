#include <omp.h>
#include <bits/stdc++.h>

using namespace std;

const double PI = acos(-1.0);
const double TOLERANCE = 1e-10;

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

void bit_reverse(complex<double>* spectrum, int n) {
  for(int i = 1, j = 0; i < n; i++) {
    int bit = n/2;
    while(j & bit) {
      j ^= bit;
      bit /= 2;
    }
    j ^= bit;
    if(i < j) swap(spectrum[i], spectrum[j]);
  }
}

void fft(complex<double>* spectrum, int n) {
  bit_reverse(spectrum, n);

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

void prepare_frame(complex<double>* spectrum, const double* samples, int n) {
  for(int i = 0; i < n; i++) {
    spectrum[i] = samples[i];
  }
  bit_reverse(spectrum, n);
}

void butterfly(complex<double>* spectrum, const complex<double>* twiddles, int half, int b) {
  int start = (b/half)*2*half;
  int i = b%half;
  complex<double> even = spectrum[start+i];
  complex<double> odd = twiddles[i] * spectrum[start+i+half];
  spectrum[start+i] = even + odd;
  spectrum[start+i+half] = even - odd;
}

int main(int argc, char** argv) {
  bool check = string(argv[argc-1]) == "--check";
  if(check) argc--;
  bool stages = string(argv[argc-1]) == "--stages";
  if(stages) argc--;
  int fft_size = atoi(argv[2]);
  int hop = argc == 4 ? atoi(argv[3]) : max(1, fft_size/4);

  vector<double> samples = read_wav(argv[1]);
  int n = samples.size();
  int frames = n < fft_size ? 0 : 1 + (n-fft_size)/hop;

  double start = omp_get_wtime();
  vector<complex<double>> result(long(frames)*fft_size);

  // Both modes use the same twiddles. The stage with half butterflies per
  // block stores its half twiddles starting at half-1.
  vector<complex<double>> twiddles(fft_size-1);
  for(int half = 1; half < fft_size; half *= 2) {
    double angle = -PI / half;
    complex<double> step(cos(angle), sin(angle));
    complex<double> twiddle(1, 0);
    for(int i = 0; i < half; i++) {
      twiddles[half-1+i] = twiddle;
      twiddle *= step;
    }
  }

  int threads = 0;
  #pragma omp parallel
  {
    #pragma omp single nowait
    threads = omp_get_num_threads();

    if(stages) {
      for(int f = 0; f < frames; f++) {
        complex<double>* spectrum = result.data()+long(f)*fft_size;
        #pragma omp single
        prepare_frame(spectrum, samples.data()+f*hop, fft_size);

        for(int half = 1; half < fft_size; half *= 2) {
          const complex<double>* stage_twiddles = twiddles.data()+half-1;
          // Every thread waits for this stage to finish before the next one.
          #pragma omp for schedule(static)
          for(int b = 0; b < fft_size/2; b++) {
            butterfly(spectrum, stage_twiddles, half, b);
          }
        }
      }
    } else {
      #pragma omp for schedule(static)
      for(int f = 0; f < frames; f++) {
        complex<double>* spectrum = result.data()+long(f)*fft_size;
        prepare_frame(spectrum, samples.data()+f*hop, fft_size);
        for(int half = 1; half < fft_size; half *= 2) {
          const complex<double>* stage_twiddles = twiddles.data()+half-1;
          for(int b = 0; b < fft_size/2; b++) {
            butterfly(spectrum, stage_twiddles, half, b);
          }
        }
      }
    }
  }
  double elapsed = omp_get_wtime()-start;

  cout << "frames=" << frames << " fft_size=" << fft_size << " hop=" << hop
       << " threads=" << threads << " mode=" << (stages ? "stages" : "frames")
       << " seconds=" << elapsed << '\n';

  if(check) {
    vector<complex<double>> expected(fft_size);
    double max_error = 0;
    for(int f = 0; f < frames; f++) {
      for(int i = 0; i < fft_size; i++) {
        expected[i] = samples[f*hop+i];
      }
      fft(expected.data(), fft_size);

      for(int k = 0; k < fft_size; k++) {
        complex<double> actual = result[long(f)*fft_size+k];
        double error = abs(actual-expected[k]);
        if(error > TOLERANCE*max(1.0, abs(expected[k]))) {
          cerr << "Frame " << f << ", bin " << k << ": OpenMP " << actual
               << ", sequential " << expected[k] << ", error " << error << '\n';
          return 1;
        }
        max_error = max(max_error, error);
      }
    }
    cout << "Same as sequential? Yes max_error=" << max_error << '\n';
  }
  return 0;
}
