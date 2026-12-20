"""
Offline evaluation: run the SAME saved recordings through every model / noise-reduction setup.

The app saves each practice attempt to recordings/ (raw microphone audio, before any
noise reduction) and lists it in recordings/index.csv. This script replays every recording
in 100 ms chunks, exactly like the live app, and measures:

  CER                 corpus-level: (S + D + I) / N over all sentences
  first text latency  speech onset -> first text appears (audio time + compute time)
  RTF                 compute time / audio duration (below 1 = faster than real time)

Usage:
  python evaluate.py                                  # every available model x NR off/on
  python evaluate.py --setups paraformer/int8 zipformer/int8
  python evaluate.py --nr off                         # only without noise reduction
  python evaluate.py --augment                        # + controlled conditions (augment.py)
  python evaluate.py --setups paraformer/int8 --nr off on --augment   # faster

Recordings labeled "pilot" or "tugas..." are skipped (change with --skip).
  python evaluate.py --exclude-invalid               # only attempts marked "valid" in
                                                     # recordings/validity.csv (label_validity.py)
  python evaluate.py --index datasets/aishell/index.csv   # a public dataset made with
                                                          # prepare_dataset.py (audio next to index.csv)

Output:
  results/eval_<time>_utterances.csv   one row per recording per setup (use for error analysis)
  results/eval_<time>_summary.csv      one row per setup per condition (use for report tables)
"""

import argparse
import csv
import os
import time
import wave
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np

import augment
from models import available_variants, get_recognizer, variant_label
from noise import NoiseReducer, SpeechOnset
from scoring import CATEGORIES, cer_details, normalize
from sentences import SENTENCES

SYLLABLES = {s["id"]: s["syllables"] for s in SENTENCES}


def target_syllables(sentence_id, target):
    """Tone-marked pinyin per character: from sentences.py for the app's sentences,
    from pypinyin for dataset sentences (needed for the homophone/tone/initial/final analysis)."""
    if sentence_id in SYLLABLES:
        return SYLLABLES[sentence_id]
    han = normalize(target)
    if not han or not all("\u4e00" <= c <= "\u9fff" for c in han):
        return None
    try:
        from pypinyin import Style, pinyin
    except ImportError:
        return None
    syl = [p[0] for p in pinyin(han, style=Style.TONE)]
    return syl if len(syl) == len(han) else None

SAMPLE_RATE = 16000
CHUNK = int(SAMPLE_RATE * 0.1)
REC_DIR = "recordings"


def read_wav(path):
    with wave.open(path, "rb") as w:
        assert w.getsampwidth() == 2 and w.getnchannels() == 1, f"{path}: expected 16-bit mono"
        sr = w.getframerate()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0, sr


def _text(rec, stream):
    r = rec.get_result(stream)
    return r if isinstance(r, str) else r.text


def run_one(rec, audio, sr, noise_reduction):
    """Replay one recording like the live app. Returns text + timing."""
    stream = rec.create_stream()
    nr = NoiseReducer(sr) if noise_reduction else None
    onset = SpeechOnset()
    finals, partial = [], ""
    compute = 0.0
    onset_t = first_text_t = None
    chunk = int(sr * 0.1)

    for start in range(0, len(audio), chunk):
        raw = audio[start:start + chunk]
        t_audio = (start + len(raw)) / sr          # audio time when this chunk "arrives"
        c0 = time.perf_counter()
        x = raw - raw.mean()
        speaking = onset.is_speech(x)              # same adaptive VAD as the live app
        if nr is not None:
            x = nr.process(x)
        if onset_t is None and speaking:
            onset_t = t_audio
        if len(x):
            stream.accept_waveform(sr, x)
        while rec.is_ready(stream):
            rec.decode_stream(stream)
        text = _text(rec, stream)
        dt = time.perf_counter() - c0
        compute += dt
        if text and first_text_t is None:
            first_text_t = t_audio + dt
        partial = text
        if rec.is_endpoint(stream):
            if partial:
                finals.append(partial)
            partial = ""
            rec.reset(stream)

    stream.input_finished()
    while rec.is_ready(stream):
        rec.decode_stream(stream)
    tail = _text(rec, stream)
    if tail:
        finals.append(tail)

    dur = len(audio) / sr
    first = (first_text_t - onset_t) if (first_text_t is not None and onset_t is not None) else None
    return {"heard": "".join(finals), "rtf": compute / dur if dur else None,
            "first_text_latency": first, "audio_sec": dur}


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setups", nargs="*", help="e.g. paraformer/int8 zipformer/fp32 (default: all available)")
    ap.add_argument("--nr", nargs="*", default=["off", "on"], choices=["off", "on"])
    ap.add_argument("--index", default=os.path.join(REC_DIR, "index.csv"))
    ap.add_argument("--augment", nargs="*", default=None,
                    help="controlled conditions from augment.py (no names = all)")
    ap.add_argument("--skip", nargs="*", default=["pilot", "tugas", "sengaja"],
                    help="skip recordings whose condition starts with these")
    ap.add_argument("--exclude-invalid", action="store_true",
                    help="leave out recordings not marked 'valid' in recordings/validity.csv")
    args = ap.parse_args()
    audio_dir = os.path.dirname(os.path.abspath(args.index))   # wav paths are relative to the index
    conditions = ["original"] if args.augment is None else (args.augment or augment.CONDITIONS)

    with open(args.index, encoding="utf-8") as f:
        items = [r for r in csv.DictReader(f) if r["target"]   # practice attempts only
                 and not any(r["condition"].lower().startswith(s) for s in args.skip)]
    if not items:
        raise SystemExit("No practice recordings in recordings/index.csv yet. Record some in the app first.")
    if args.exclude_invalid:
        vpath = os.path.join(REC_DIR, "validity.csv")
        if not os.path.exists(vpath):
            raise SystemExit("recordings/validity.csv not found. Run python label_validity.py first.")
        with open(vpath, encoding="utf-8") as f:
            validity = {r["wav"]: r["validity"] for r in csv.DictReader(f)}
        unlabeled = [it["wav"] for it in items if not validity.get(it["wav"])]
        if unlabeled:
            raise SystemExit(f"{len(unlabeled)} recordings have no validity label yet "
                             f"(e.g. {unlabeled[0]}). Finish python label_validity.py first.")
        dropped = Counter(validity[it["wav"]] for it in items if validity[it["wav"]] != "valid")
        items = [it for it in items if validity[it["wav"]] == "valid"]
        print(f"excluded as invalid: {sum(dropped.values())} "
              f"({', '.join(f'{k} {n}' for k, n in dropped.most_common()) or 'none'})")
    setups = args.setups or available_variants()
    print(f"{len(items)} recordings x {len(setups)} models x {len(args.nr)} NR settings"
          f" x {len(conditions)} conditions\n")

    os.makedirs("results", exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S") + ("_valid" if args.exclude_invalid else "")
    if os.path.abspath(args.index) != os.path.abspath(os.path.join(REC_DIR, "index.csv")):
        stamp += "_" + os.path.basename(audio_dir)              # e.g. _aishell
    utt_path = f"results/eval_{stamp}_utterances.csv"
    sum_path = f"results/eval_{stamp}_summary.csv"
    utt_fields = ["setup", "noise_reduction", "wav", "participant", "condition", "test_condition",
                  "sentence_id",
                  "target", "heard", "S", "D", "I", "N", "cer", "per", *CATEGORIES,
                  "first_text_latency_s", "rtf", "audio_sec"]

    groups = defaultdict(list)
    with open(utt_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=utt_fields)
        w.writeheader()
        for key in setups:
            rec = get_recognizer(key)
            for nr_flag in args.nr:
                nr_on = nr_flag == "on"
                print(f"{variant_label(key)}, noise reduction {nr_flag}")
                total, t_start = len(items) * len(conditions), time.perf_counter()
                for done_n, (it, cond_t) in enumerate(((it, c) for it in items for c in conditions), 1):
                    if done_n == 1 or done_n % 10 == 0 or done_n == total:
                        el = time.perf_counter() - t_start
                        eta = el / max(done_n - 1, 1) * (total - done_n + 1) if done_n > 1 else 0
                        print(f"  {done_n}/{total}  ({el:.0f} s elapsed, ~{eta/60:.1f} min left)", flush=True)
                    audio, sr = read_wav(os.path.join(audio_dir, it["wav"]))
                    audio = augment.apply(cond_t, audio, it["wav"])
                    r = run_one(rec, audio, sr, nr_on)
                    d = cer_details(it["target"], r["heard"],
                                    target_syllables(it["sentence_id"], it["target"]))
                    row = {"setup": key, "noise_reduction": nr_flag, "wav": it["wav"],
                           "participant": it["participant"], "condition": it["condition"] or "-",
                           "test_condition": cond_t,
                           "sentence_id": it["sentence_id"], "target": it["target"],
                           "heard": r["heard"], "S": d["S"], "D": d["D"], "I": d["I"], "N": d["N"],
                           "cer": round(d["cer"], 4), "per": round(d["per"], 4), **d["cats"],
                           "first_text_latency_s": None if r["first_text_latency"] is None
                           else round(r["first_text_latency"], 3),
                           "rtf": round(r["rtf"], 4), "audio_sec": round(r["audio_sec"], 2)}
                    w.writerow(row)
                    for cond in (row["condition"], "ALL"):
                        groups[(key, nr_flag, cond, cond_t)].append(row)

    # summary: corpus-level CER per setup and condition
    sum_fields = ["setup", "noise_reduction", "condition", "test_condition", "n", "cer", "per",
                  "S", "D", "I", "N",
                  *CATEGORIES, "first_text_latency_s", "rtf"]
    rows = []
    order = {c: i for i, c in enumerate(augment.CONDITIONS)}
    for (key, nr_flag, cond, cond_t), rs in sorted(
            groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], order.get(kv[0][3], 99))):
        S, D, I, N = (sum(r[k] for r in rs) for k in ("S", "D", "I", "N"))
        cats = {c: sum(r[c] for r in rs) for c in CATEGORIES}
        rows.append({"setup": key, "noise_reduction": nr_flag, "condition": cond,
                     "test_condition": cond_t, "n": len(rs),
                     "cer": round((S + D + I) / max(N, 1), 4),
                     "per": round((S - cats["homophone"] + D + I) / max(N, 1), 4),
                     "S": S, "D": D, "I": I, "N": N, **cats,
                     "first_text_latency_s": round(mean(r["first_text_latency_s"] for r in rs) or 0, 3),
                     "rtf": round(mean(r["rtf"] for r in rs), 4)})
    with open(sum_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sum_fields)
        w.writeheader()
        w.writerows(rows)

    print(f"\n{'setup':<18}{'NR':<5}{'condition':<10}{'test':<13}{'n':>4}{'CER':>8}{'PER':>8}{'latency':>10}{'RTF':>8}")
    for r in rows:
        print(f"{r['setup']:<18}{r['noise_reduction']:<5}{r['condition']:<10}{r['test_condition']:<13}{r['n']:>4}"
              f"{r['cer']:>8.3f}{r['per']:>8.3f}{r['first_text_latency_s']:>9.2f}s{r['rtf']:>8.3f}")
    print(f"\nSaved {utt_path}\nSaved {sum_path}")


if __name__ == "__main__":
    main()