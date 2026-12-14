"""
Controlled test conditions created from the SAME recordings (robustness testing).

The original recordings are the baseline (real-world use, background chatter).
Each condition changes exactly one thing, so differences in CER come from that change:

  original     the recording as captured                      (baseline)
  noise_snr10  + pink noise at 10 dB SNR                      (more noise)
  noise_snr5   + pink noise at 5 dB SNR                       (much more noise)
  noise_snr0   + pink noise at 0 dB SNR (noise as loud as speech)
  slow_0.8     speech slowed to 0.8x (slower, hesitant speaker)
  fast_1.2     speech sped up to 1.2x (fast speaker)
  quiet_-12dB  volume lowered by 12 dB (speaker far from the mic / soft voice)

SNR (signal-to-noise ratio, dB) = 10 * log10(speech power / noise power).
Speed change resamples the audio (pitch changes too), the same "speed perturbation"
used in Kaldi-style data augmentation.
Pink noise has equal energy per octave, closer to real background noise than white noise.
A fixed random seed per recording keeps results reproducible.
"""

import zlib

import numpy as np

CONDITIONS = ["original", "noise_snr10", "noise_snr5", "noise_snr0", "slow_0.8", "fast_1.2", "quiet_-12dB"]


def pink_noise(n, rng):
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    f = np.arange(len(spec), dtype=np.float64)
    f[0] = 1.0
    spec /= np.sqrt(f)                      # 1/f power -> pink
    x = np.fft.irfft(spec, n=n)
    return (x / (np.std(x) + 1e-12)).astype(np.float32)


def add_noise(audio, snr_db, rng):
    speech_power = float(np.mean(audio ** 2)) + 1e-12
    noise = pink_noise(len(audio), rng)
    noise_power = speech_power / (10 ** (snr_db / 10))
    out = audio + noise * np.sqrt(noise_power)
    peak = np.max(np.abs(out))
    return (out / peak * 0.99 if peak > 0.99 else out).astype(np.float32)   # avoid clipping


def change_speed(audio, factor):
    n_out = int(len(audio) / factor)
    old = np.arange(len(audio))
    new = np.linspace(0, len(audio) - 1, n_out)
    return np.interp(new, old, audio).astype(np.float32)


def apply(condition, audio, key=""):
    """Return the audio for a condition. key (e.g. the wav name) seeds the noise."""
    rng = np.random.default_rng(zlib.crc32(f"{key}|{condition}".encode()))
    if condition == "original":
        return audio
    if condition.startswith("noise_snr"):
        return add_noise(audio, float(condition[len("noise_snr"):]), rng)
    if condition.startswith("slow_") or condition.startswith("fast_"):
        return change_speed(audio, float(condition.split("_")[1]))
    if condition.startswith("quiet_"):
        db = float(condition.split("_")[1].replace("dB", ""))
        return (audio * 10 ** (db / 20)).astype(np.float32)
    raise ValueError(f"unknown condition {condition}")