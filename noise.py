"""
Streaming noise reduction (spectral subtraction), numpy only.

How it works (explain this in the report's Preprocessing section):
  1. Split audio into overlapping frames: 512 samples (32 ms) every 256 samples (16 ms),
     multiplied by a sqrt-Hann window.
  2. FFT each frame -> magnitude spectrum per frequency bin.
  3. Estimate the noise spectrum:
       - from the first ~0.3 s (the user hasn't started speaking yet), then
       - keep updating it slowly from frames that look like silence (low energy).
  4. Subtract: gain = sqrt(max(1 - beta * noise_power / frame_power, floor^2)) per bin.
     Gains are smoothed over time to avoid "musical noise". Bins below 80 Hz
     (fan / table rumble) are always attenuated.
  5. Inverse FFT, window again and overlap-add back into a waveform.

Works chunk by chunk, so it fits the real-time pipeline. Added delay: 256 samples = 16 ms.
"""

import numpy as np


class NoiseReducer:
    def __init__(self, sample_rate=16000, n_fft=512, hop=256,
                 beta=2.0, floor=0.1, calib_sec=0.3, smooth=0.6, highpass_hz=80):
        self.sr, self.n_fft, self.hop = sample_rate, n_fft, hop
        self.beta, self.floor, self.smooth = beta, floor, smooth
        # sqrt-Hann for analysis and synthesis: their product (Hann) sums to 1 at 50% overlap
        self.win = np.sqrt(np.hanning(n_fft + 1)[:-1]).astype(np.float32)
        self.calib_frames = max(1, int(calib_sec * sample_rate / hop))
        freqs = np.fft.rfftfreq(n_fft, 1 / sample_rate)
        self.low = freqs < highpass_hz
        self.reset()

    @property
    def delay_sec(self):
        return (self.n_fft - self.hop) / self.sr

    def reset(self):
        self.inbuf = np.zeros(0, np.float32)
        self.outbuf = np.zeros(self.n_fft, np.float32)
        self.noise_pow = None
        self.frames_seen = 0
        self.prev_gain = None

    def process(self, x: np.ndarray) -> np.ndarray:
        """Feed any number of samples; returns the denoised samples that are ready."""
        self.inbuf = np.concatenate([self.inbuf, x.astype(np.float32)])
        out = []
        while len(self.inbuf) >= self.n_fft:
            frame = self.inbuf[:self.n_fft] * self.win
            self.inbuf = self.inbuf[self.hop:]

            spec = np.fft.rfft(frame)
            power = np.abs(spec) ** 2 + 1e-12
            self._update_noise(power)

            gain = np.sqrt(np.maximum(1.0 - self.beta * self.noise_pow / power, self.floor ** 2))
            gain[self.low] = self.floor
            if self.prev_gain is not None:      # temporal smoothing against musical noise
                gain = self.smooth * self.prev_gain + (1 - self.smooth) * gain
            self.prev_gain = gain

            y = np.fft.irfft(spec * gain, n=self.n_fft).astype(np.float32) * self.win
            self.outbuf += y
            out.append(self.outbuf[:self.hop].copy())
            self.outbuf = np.concatenate([self.outbuf[self.hop:], np.zeros(self.hop, np.float32)])
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    def _update_noise(self, power):
        self.frames_seen += 1
        if self.noise_pow is None:
            self.noise_pow = power.copy()
        elif self.frames_seen <= self.calib_frames:
            # running mean during calibration
            self.noise_pow += (power - self.noise_pow) / self.frames_seen
        elif power.sum() < 2.0 * self.noise_pow.sum():
            # frame looks like silence -> slowly track changing noise
            self.noise_pow = 0.98 * self.noise_pow + 0.02 * power


class SpeechOnset:
    """Detects when speech starts, for latency measurement.
    The threshold adapts to the room: 3x the noise level of the first 0.3 s
    (minimum 0.01 RMS), so background noise is not mistaken for speech."""

    def __init__(self, calib_chunks=3, factor=3.0, min_threshold=0.01):
        self.calib_chunks, self.factor, self.min_threshold = calib_chunks, factor, min_threshold
        self.levels = []
        self.threshold = None

    def is_speech(self, x) -> bool:
        rms = float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0
        if self.threshold is None:
            self.levels.append(rms)
            if len(self.levels) >= self.calib_chunks:
                self.threshold = max(self.min_threshold, self.factor * float(np.median(self.levels)))
            return False
        return rms > self.threshold