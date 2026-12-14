# Latihan Bicara Mandarin

Real-time Mandarin speaking practice for Indonesian university students learning beginner Mandarin (HSK 1–3).
The student reads a sentence aloud, sees the transcript appear while speaking, and gets feedback on which
characters were misheard and why (tone, initial consonant, final).

Speech recognition runs **locally on the laptop CPU** with pretrained streaming models through
[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx). No external speech recognition API is used.

Final project for Speech Recognition (COMP6822001), BINUS University.

## Features

- Streaming recognition: audio is processed in 100 ms chunks and the transcript updates while you speak
- Practice sentences (HSK 1–3) shown in 田字格 squares with pinyin and Indonesian meaning
- Feedback marked like a teacher's red pen: misheard characters, missed characters, extra characters
- Error explanations in Indonesian: wrong tone, initial (e.g. s/sh), final (e.g. ang/an); homophones are not counted as mistakes
- Free-talk mode
- Optional noise reduction (spectral subtraction)
- Two models to compare: Streaming Paraformer and Streaming Zipformer, each in int8 and fp32
- Live metrics: first-text latency, update latency, real-time factor (RTF)
- Every attempt is logged and its raw audio saved, so recordings can be re-evaluated offline

## Requirements

- Python 3.9–3.12
- A microphone
- About 1 GB free disk space for the models
- Windows, macOS or Linux (commands below are for Windows PowerShell)

## Setup

```powershell
git clone <repository-url>
cd <repository-folder>

python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### Download the models

Run these in the project folder. The extracted folders must stay next to `app.py` with their original names.

```powershell
# Streaming Paraformer (zh-en)
curl.exe -L -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-paraformer-bilingual-zh-en.tar.bz2
tar -xvf sherpa-onnx-streaming-paraformer-bilingual-zh-en.tar.bz2

# Streaming Zipformer (zh-en)
curl.exe -L -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20.tar.bz2
tar -xvf sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20.tar.bz2
```

At least one model is needed. The `.tar.bz2` files can be deleted after extracting.

## Run

```powershell
python app.py
```

The app opens at `http://127.0.0.1:7860`.

1. Choose a sentence, press **Mulai bicara** and read it aloud.
2. In practice mode the attempt ends by itself after a pause once most of the sentence has been heard, or press **Berhenti**.
3. **Pengaturan** (settings): participant ID, recording condition label, microphone, model, and noise reduction.

Best results: a quiet room, a headset microphone, and the **Zipformer fp32** model.

## Offline evaluation

Each attempt is saved to `recordings/` (raw audio) and listed in `recordings/index.csv`.
The scripts replay the same recordings through every setup so the comparison is fair.

```powershell
python label_conditions.py --apply      # fill in condition labels by date (edit the dates first)
python evaluate.py                      # all models x noise reduction on/off
python evaluate.py --setups paraformer/int8 --nr off on --augment   # + simulated conditions
python detection_eval.py --list         # deliberate-mispronunciation protocol
python detection_eval.py                # detection rate and false alarms
```

Results are written to `results/` as CSV files:
`eval_<time>_utterances.csv` (one row per recording per setup) and `eval_<time>_summary.csv` (per setup and condition).

**Metrics:** CER = (S + D + I) / N at character level. The score shown to students is
max(0, 1 − PER) × 100, where PER is CER without counting homophone substitutions.

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Gradio interface, attempt flow, feedback display, logging |
| `asr_engine.py` | Microphone capture, chunking, preprocessing, streaming inference, stop rules |
| `models.py` | Model registry (Paraformer / Zipformer, int8 / fp32) and endpoint rules |
| `noise.py` | Spectral-subtraction noise reduction and adaptive speech-onset detection |
| `scoring.py` | Text normalization, Levenshtein alignment, CER / PER, pinyin |
| `pronunciation.py` | Classifies errors as homophone / tone / initial / final, Indonesian explanations |
| `sentences.py` | Practice sentences with per-character pinyin and Indonesian meaning |
| `evaluate.py` | Offline evaluation over saved recordings |
| `augment.py` | Simulated test conditions (added noise, speed, volume) |
| `detection_eval.py` | Deliberate-mispronunciation detection experiment |
| `label_conditions.py` | Labels recordings by date in `recordings/index.csv` |

## Privacy

`recordings/` and `logs/` contain participants' voices and answers. They are excluded by `.gitignore`
and must not be committed or shared.