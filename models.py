"""
The speech recognition models the app can use. Each model is a folder next to app.py.

Download (in the project folder, PowerShell):
  Paraformer (already have it):
    curl.exe -L -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-paraformer-bilingual-zh-en.tar.bz2
  Zipformer:
    curl.exe -L -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20.tar.bz2
  then:  tar -xvf <file>.tar.bz2

Each model has two precisions:
  int8 : compressed weights, smaller and faster
  fp32 : full precision, a bit more accurate, slower
"""

import glob
import os

import sherpa_onnx

SAMPLE_RATE = 16000

MODELS = {
    "paraformer": {
        "label": "Paraformer",
        "dir": "./sherpa-onnx-streaming-paraformer-bilingual-zh-en",
        "type": "paraformer",
    },
    "zipformer": {
        "label": "Zipformer",
        "dir": "./sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20",
        "type": "transducer",
    },
}
PRECISIONS = ["int8", "fp32"]

# endpoint rules (when is a sentence finished?) — same for every model so comparisons are fair
ENDPOINT = dict(
    enable_endpoint_detection=True,
    rule1_min_trailing_silence=2.4,   # silence with no speech at all
    rule2_min_trailing_silence=2.0,   # silence after speech (beginners pause, so not too short)
    rule3_min_utterance_length=20,
)


def variant_key(model, precision):
    return f"{model}/{precision}"


def variant_label(key):
    model, precision = key.split("/")
    return f"{MODELS[model]['label']} {precision}"


def _find(model_dir, part, precision):
    """Find e.g. encoder.int8.onnx / encoder-epoch-99-avg-1.onnx regardless of exact naming."""
    files = sorted(glob.glob(os.path.join(model_dir, f"{part}*.onnx")))
    int8 = [f for f in files if ".int8." in f]
    fp32 = [f for f in files if ".int8." not in f]
    pick = int8 if precision == "int8" else fp32
    if not pick:
        # some models only ship one version of the small decoder/joiner files
        pick = fp32 or int8
        if not pick:
            raise FileNotFoundError(f"No {part}*.onnx file in {model_dir}")
        print(f"  note: no {precision} {part} in {model_dir}, using {os.path.basename(pick[0])}")
    return pick[0]


def is_available(model):
    return os.path.isdir(MODELS[model]["dir"])


def available_variants():
    return [variant_key(m, p) for m in MODELS if is_available(m) for p in PRECISIONS]


def build_recognizer(key, threads=2) -> sherpa_onnx.OnlineRecognizer:
    model, precision = key.split("/")
    cfg = MODELS[model]
    d = cfg["dir"]
    if not os.path.isdir(d):
        raise FileNotFoundError(f"Model folder not found: {d} (see download steps in models.py)")
    tokens = os.path.join(d, "tokens.txt")
    common = dict(tokens=tokens, num_threads=threads, sample_rate=SAMPLE_RATE,
                  feature_dim=80, decoding_method="greedy_search", **ENDPOINT)

    if cfg["type"] == "paraformer":
        return sherpa_onnx.OnlineRecognizer.from_paraformer(
            encoder=_find(d, "encoder", precision),
            decoder=_find(d, "decoder", precision),
            **common)
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        encoder=_find(d, "encoder", precision),
        decoder=_find(d, "decoder", precision),
        joiner=_find(d, "joiner", precision),
        **common)


_cache = {}


def get_recognizer(key, threads=2):
    """Load a model once and reuse it (loading takes a few seconds)."""
    if key not in _cache:
        print(f"Loading {variant_label(key)}...")
        _cache[key] = build_recognizer(key, threads)
    return _cache[key]