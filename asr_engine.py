"""
Real-time ASR engine:
  microphone -> preprocessing (DC removal, optional noise reduction, energy VAD)
             -> streaming model (local) -> partial text
Runs in a background thread so the UI stays responsive.
Each attempt's raw microphone audio can be saved as a .wav for offline evaluation.
"""

import threading
import time
import wave

import numpy as np
import sounddevice as sd

from noise import NoiseReducer, SpeechOnset

SAMPLE_RATE = 16000
CHUNK_SEC = 0.1            # 100 ms of audio per step


def _text(recognizer, stream) -> str:
    r = recognizer.get_result(stream)
    return r if isinstance(r, str) else r.text


def list_input_devices():
    devs = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            devs.append(f"{i}: {d['name']}")
    return devs


def save_wav(path, samples: np.ndarray, sr=SAMPLE_RATE):
    pcm = (np.clip(samples, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


class ASREngine:
    def __init__(self):
        self.recognizer = None
        self.lock = threading.Lock()
        self._thread = None
        self._stop = threading.Event()
        self._reset_state()

    # ------------------------------------------------------------ state
    def _reset_state(self):
        self.status = "Idle"
        self.error = ""
        self.partial = ""
        self.finals = []
        self.running = False
        self.level = 0.0
        self.speech_onset = None
        self.first_text_at = None
        self.update_latencies = []
        self.audio_sec = 0.0
        self.compute_sec = 0.0
        self.raw = []              # raw audio chunks of this attempt (for saving)

    def snapshot(self) -> dict:
        with self.lock:
            first = (self.first_text_at - self.speech_onset
                     if self.first_text_at and self.speech_onset else None)
            upd = (sum(self.update_latencies) / len(self.update_latencies)
                   if self.update_latencies else None)
            return {
                "status": self.status, "error": self.error, "running": self.running,
                "partial": self.partial, "finals": list(self.finals),
                "level": self.level,
                "first_text_latency": first,
                "mean_update_latency": upd,
                "rtf": self.compute_sec / self.audio_sec if self.audio_sec else None,
                "audio_sec": self.audio_sec,
            }

    def raw_audio(self) -> np.ndarray:
        with self.lock:
            return np.concatenate(self.raw) if self.raw else np.zeros(0, np.float32)

    # ------------------------------------------------------------ control
    def start(self, recognizer, device=None, stop_at_endpoint=False, noise_reduction=False,
              stop_when=None, idle_timeout=4.0):
        """stop_at_endpoint: practice mode, finish the attempt automatically.
        stop_when(text) -> bool: only finish at a pause once this returns True
                                 (e.g. most of the target sentence has been said).
        idle_timeout: finish anyway after this many seconds without new text."""
        self.stop()
        self._stop_when = stop_when
        self._idle_timeout = idle_timeout
        self.recognizer = recognizer
        self._reset_state()
        self._stop.clear()
        self.running = True
        self.status = "Listening"
        self._thread = threading.Thread(
            target=self._run, args=(device, stop_at_endpoint, noise_reduction), daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3)

    # ------------------------------------------------------------ worker
    def _run(self, device, stop_at_endpoint, noise_reduction):
        rec = self.recognizer
        stream = rec.create_stream()
        nr = NoiseReducer(SAMPLE_RATE) if noise_reduction else None
        onset = SpeechOnset()
        last_change = None          # last time the transcript changed
        chunk = int(SAMPLE_RATE * CHUNK_SEC)
        try:
            with sd.InputStream(device=device, channels=1, dtype="float32",
                                samplerate=SAMPLE_RATE) as mic:
                while not self._stop.is_set():
                    samples, _ = mic.read(chunk)
                    arrived = time.perf_counter()
                    raw = samples.reshape(-1).astype(np.float32)

                    # --- preprocessing ---
                    c0 = time.perf_counter()
                    x = raw - raw.mean()                   # remove DC offset
                    speaking = onset.is_speech(x)          # adaptive energy VAD (before NR)
                    if nr is not None:
                        x = nr.process(x)                  # spectral-subtraction noise reduction
                    with self.lock:
                        self.raw.append(raw)
                        self.level = float(np.sqrt(np.mean(raw ** 2)))
                        if self.speech_onset is None and speaking:
                            self.speech_onset = arrived    # speech started

                    # --- local inference ---
                    if len(x):
                        stream.accept_waveform(SAMPLE_RATE, x)
                    while rec.is_ready(stream):
                        rec.decode_stream(stream)
                    text = _text(rec, stream)
                    done = time.perf_counter()

                    with self.lock:
                        self.compute_sec += done - c0      # preprocessing + inference
                        self.audio_sec += CHUNK_SEC
                        if text != self.partial:
                            self.partial = text
                            last_change = done
                            if text:
                                self.update_latencies.append(done - arrived)
                                if self.first_text_at is None:
                                    self.first_text_at = done

                    # --- endpoint: sentence finished ---
                    if rec.is_endpoint(stream):
                        with self.lock:
                            if self.partial:
                                self.finals.append(self.partial)
                            self.partial = ""
                            said = "".join(self.finals)
                        rec.reset(stream)
                        # a pause only ends the attempt once enough of the sentence was said
                        if stop_at_endpoint and said and (
                                self._stop_when is None or self._stop_when(said)):
                            break

                    # student went quiet for a long time after saying something -> finish
                    if (stop_at_endpoint and last_change is not None and self.first_text_at
                            and done - last_change > self._idle_timeout):
                        break

                # flush remaining audio when stopped manually
                stream.input_finished()
                while rec.is_ready(stream):
                    rec.decode_stream(stream)
                tail = _text(rec, stream)
                with self.lock:
                    if tail and tail != (self.finals[-1] if self.finals else None):
                        self.finals.append(tail)
                    self.partial = ""
        except Exception as e:  # e.g. microphone not available
            with self.lock:
                self.error = str(e)
        finally:
            with self.lock:
                self.running = False
                self.status = "Error" if self.error else "Stopped"