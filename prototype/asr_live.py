"""
Real-time Mandarin speech recognition (step 2 prototype)
Mic -> streaming Paraformer (sherpa-onnx, runs locally) -> live partial transcript

Setup:
  pip install sherpa-onnx sounddevice numpy
  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-paraformer-bilingual-zh-en.tar.bz2
  tar xvf sherpa-onnx-streaming-paraformer-bilingual-zh-en.tar.bz2

Run:
  python asr_live.py
  python asr_live.py --list-devices      # see microphone IDs
  python asr_live.py --device 1          # use a specific mic

Stop with Ctrl+C. Every finished sentence is saved to logs/session_<time>.csv
"""

import argparse
import csv
import os
import sys
import time
from datetime import datetime

import numpy as np
import sounddevice as sd
import sherpa_onnx

SAMPLE_RATE = 16000      # the model expects 16 kHz mono audio
CHUNK_SEC = 0.1          # feed the model 100 ms of audio at a time


def build_recognizer(model_dir: str, threads: int) -> sherpa_onnx.OnlineRecognizer:
    def path(name):
        p = os.path.join(model_dir, name)
        if not os.path.exists(p):
            sys.exit(f"Missing model file: {p}  (did you download and extract the model?)")
        return p

    return sherpa_onnx.OnlineRecognizer.from_paraformer(
        tokens=path("tokens.txt"),
        encoder=path("encoder.int8.onnx"),   # int8 = smaller and faster on CPU
        decoder=path("decoder.int8.onnx"),
        num_threads=threads,
        sample_rate=SAMPLE_RATE,
        feature_dim=80,
        decoding_method="greedy_search",
        # Endpoint detection: decides when a sentence has ended (by silence)
        enable_endpoint_detection=True,
        rule1_min_trailing_silence=2.4,   # end if 2.4 s of silence and nothing said
        rule2_min_trailing_silence=0.8,   # end if 0.8 s of silence after speech
        rule3_min_utterance_length=20,    # force an end after 20 s
    )


def result_text(recognizer, stream) -> str:
    r = recognizer.get_result(stream)
    return r if isinstance(r, str) else r.text   # works on old and new sherpa-onnx versions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="./sherpa-onnx-streaming-paraformer-bilingual-zh-en")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--device", type=int, default=None, help="microphone ID")
    ap.add_argument("--list-devices", action="store_true")
    args = ap.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return

    print("Loading model...")
    t0 = time.perf_counter()
    recognizer = build_recognizer(args.model_dir, args.threads)
    print(f"Model loaded in {time.perf_counter() - t0:.2f} s")

    os.makedirs("logs", exist_ok=True)
    log_path = f"logs/session_{datetime.now():%Y%m%d_%H%M%S}.csv"
    log_file = open(log_path, "w", newline="", encoding="utf-8")
    log = csv.writer(log_file)
    log.writerow(["segment", "start_time", "end_time", "audio_sec",
                  "first_partial_latency_sec", "rtf", "text"])

    stream = recognizer.create_stream()
    chunk = int(SAMPLE_RATE * CHUNK_SEC)

    # per-segment measurements
    seg_id, seg_audio, seg_compute = 0, 0.0, 0.0
    seg_start = None            # when the first audio of this segment arrived
    first_partial_at = None     # when the first text of this segment appeared
    last_text = ""

    print("\nListening... speak Mandarin (Ctrl+C to stop)\n")
    with sd.InputStream(device=args.device, channels=1, dtype="float32",
                        samplerate=SAMPLE_RATE) as mic:
        try:
            while True:
                samples, _ = mic.read(chunk)          # blocks ~100 ms
                arrived = time.perf_counter()
                samples = samples.reshape(-1)
                if seg_start is None:
                    seg_start = arrived

                # --- inference on this chunk ---
                c0 = time.perf_counter()
                stream.accept_waveform(SAMPLE_RATE, samples)
                while recognizer.is_ready(stream):
                    recognizer.decode_stream(stream)
                seg_compute += time.perf_counter() - c0
                seg_audio += CHUNK_SEC

                text = result_text(recognizer, stream)

                # partial / updated transcript
                if text and text != last_text:
                    if first_partial_at is None:
                        first_partial_at = time.perf_counter()
                    last_text = text
                    rtf = seg_compute / seg_audio
                    print(f"\r[{seg_id}] {text}   (RTF {rtf:.2f})", end="", flush=True)

                # sentence finished -> save it and start a new segment
                if recognizer.is_endpoint(stream):
                    if text:
                        end = time.perf_counter()
                        rtf = seg_compute / seg_audio
                        lat = (first_partial_at - seg_start) if first_partial_at else ""
                        print(f"\r[{seg_id}] {text}   ✓")
                        log.writerow([seg_id,
                                      f"{seg_start:.3f}", f"{end:.3f}",
                                      f"{seg_audio:.2f}",
                                      f"{lat:.3f}" if lat != "" else "",
                                      f"{rtf:.3f}", text])
                        log_file.flush()
                        seg_id += 1
                    recognizer.reset(stream)
                    seg_audio, seg_compute = 0.0, 0.0
                    seg_start, first_partial_at, last_text = None, None, ""

        except KeyboardInterrupt:
            pass

    log_file.close()
    print(f"\n\nStopped. Log saved to {log_path}")


if __name__ == "__main__":
    main()
