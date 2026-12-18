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

vector<complex<double>> dft(const vector<double>& frame) {
  int n = frame.size();
  vector<complex<double>> spectrum(n);
  for(int k = 0; k < n; k++) {
    int phase = 0;
    for(int i = 0; i < n; i++) {
      double angle = -2*PI*phase/n;
      spectrum[k] += frame[i] * complex<double>(cos(angle), sin(angle));
      phase = (phase+k)%n;
    }
  }
  return spectrum;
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
  bool benchmark = string(argv[argc-1]) == "--bench";
  if(benchmark) argc--;
  int fft_size = atoi(argv[2]);
  int hop = argc == 4 ? atoi(argv[3]) : max(1, fft_size/4);
  vector<double> samples = read_wav(argv[1]);
  int n = samples.size();
  int frames = n < fft_size ? 0 : 1 + (n-fft_size)/hop;

  if(benchmark) {
    auto start = chrono::steady_clock::now();
    vector<complex<double>> result(long(frames)*fft_size);
    for(int f = 0; f < frames; f++) {
      complex<double>* spectrum = result.data()+long(f)*fft_size;
      for(int i = 0; i < fft_size; i++) {
        spectrum[i] = samples[f*hop+i];
      }
      fft(spectrum, fft_size);
    }
    double elapsed = chrono::duration<double>(chrono::steady_clock::now()-start).count();

    double checksum = 0;
    for(auto bin : result) checksum += norm(bin);
    cout << "frames=" << frames << " fft_size=" << fft_size << " hop=" << hop
         << " seconds=" << elapsed << " checksum=" << checksum << '\n';
    return 0;
  }

  vector<double> frame(fft_size);
  vector<complex<double>> spectrum(fft_size);
  double max_error = 0;
  for(int f = 0; f < frames; f++) {
    // Copy a complete rectangular window into both transforms.
    for(int i = 0; i < fft_size; i++) {
      frame[i] = samples[f*hop+i];
      spectrum[i] = frame[i];
    }
    fft(spectrum.data(), fft_size);
    auto expected = dft(frame);

    for(int k = 0; k < fft_size; k++) {
      double error = abs(spectrum[k]-expected[k]);
      if(error > TOLERANCE*max(1.0, abs(expected[k]))) {
        cerr << "Frame " << f << ", bin " << k << ": FFT " << spectrum[k]
             << ", DFT " << expected[k] << ", error " << error << '\n';
        return 1;
      }
      max_error = max(max_error, error);
    }
  }

  cout << "FFT matches DFT: frames=" << frames << " fft_size=" << fft_size
       << " hop=" << hop << " max_error=" << max_error << '\n';
  return 0;
}
