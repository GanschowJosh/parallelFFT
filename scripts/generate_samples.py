#!/usr/bin/env python3
"""Generate WAV inputs for the CSC 718 FFT and STFT project."""

import argparse
from array import array
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import wave


SAMPLE_RATE = 48_000
SWEEP_SECONDS = 10
SEED = 718

FIXTURES = {
    "fixture-dc.wav": (16_384,) * 8,
    "fixture-shifted-impulse.wav": (0, 16_384) + (0,) * 6,
    "fixture-bin-tone.wav": (0, 16_384, 0, -16_384) * 2,
    "fixture-tone-to-silence.wav": (0, 16_384, 0, -16_384) * 2 + (0,) * 8,
}


def write_wav(path, sample_blocks):
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(SAMPLE_RATE)
        for block in sample_blocks:
            audio.writeframesraw(block.tobytes())


def tonal_pattern():
    for index in range(SAMPLE_RATE * SWEEP_SECONDS):
        time = index / SAMPLE_RATE
        sweep_phase = 300 * time + 150 * time * time
        yield round(
            10_000 * math.sin(math.tau * 440 * time)
            + 6_000 * math.sin(math.tau * 880 * time)
            + 9_000 * math.sin(math.tau * sweep_phase)
        )


def benchmark_blocks(minutes, pattern):
    noise = random.Random(SEED)
    for _ in range(minutes * 60 // SWEEP_SECONDS):
        yield array("h", (sample + noise.getrandbits(12) - 2_048 for sample in pattern))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minutes", nargs="+", type=int, default=[2, 10])
    parser.add_argument(
        "--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data"
    )
    args = parser.parse_args()
    if any(minutes < 1 or minutes > 745 for minutes in args.minutes):
        parser.error("use whole-minute durations from 1 through 745 for RIFF WAV")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pattern = array("h", tonal_pattern())
    with TemporaryDirectory(dir=args.output_dir, prefix=".generating-") as temporary_directory:
        staging = Path(temporary_directory)
        for filename, values in FIXTURES.items():
            write_wav(staging / filename, [array("h", values)])
        for minutes in dict.fromkeys(args.minutes):
            path = staging / f"synthetic-{minutes:02d}min.wav"
            write_wav(path, benchmark_blocks(minutes, pattern))
        for path in sorted(staging.iterdir()):
            path.replace(args.output_dir / path.name)


if __name__ == "__main__":
    main()
