"""
Mark each test recording as a valid attempt or not, by LISTENING to it.

The labels go to recordings/validity.csv (index.csv is not touched, so the app keeps
working). evaluate.py --exclude-invalid then leaves out everything that is not "valid".

Rule (decide BEFORE you look at any scores, and use it for every recording):
  valid       the speaker tried to say the target sentence, even badly or hesitantly
  not_ready   the speaker was not trying yet: talking to the facilitator, laughing,
              asking what to do, recording started before they were ready
  off_target  the speaker said something else on purpose (a different sentence, a test)
  empty       no speech from the speaker at all

Wrong tones, wrong sounds, slow or broken speech are learner errors: those stay "valid".
This script never shows CER or scores, so the decision is not influenced by them.

Usage:
  python label_validity.py            # play each unlabeled recording and label it
  python label_validity.py --all      # go through every recording again (change labels)
  python label_validity.py --summary  # counts per label, nothing played
Keys while labeling:
  v valid   n not_ready   o off_target   e empty   r replay   s skip for now   q save and quit
After the key you can type a short note (why), or just press Enter.
"""

import csv
import os
import sys
import wave
from collections import Counter

import numpy as np

REC_DIR = "recordings"
INDEX = os.path.join(REC_DIR, "index.csv")
VALIDITY = os.path.join(REC_DIR, "validity.csv")
SKIP = ("pilot", "tugas", "sengaja")          # same default as evaluate.py
LABELS = {"v": "valid", "n": "not_ready", "o": "off_target", "e": "empty"}
FIELDS = ["wav", "timestamp", "participant", "sentence_id", "target", "validity", "note"]


def load_items():
    with open(INDEX, encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["target"]
                and not any(r["condition"].lower().startswith(s) for s in SKIP)]


def load_validity():
    if not os.path.exists(VALIDITY):
        return {}
    with open(VALIDITY, encoding="utf-8") as f:
        return {r["wav"]: r for r in csv.DictReader(f)}


def save_validity(items, labels):
    with open(VALIDITY, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for it in items:
            old = labels.get(it["wav"], {})
            w.writerow({"wav": it["wav"], "timestamp": it.get("timestamp", ""),
                        "participant": it.get("participant", ""),
                        "sentence_id": it.get("sentence_id", ""), "target": it["target"],
                        "validity": old.get("validity", ""), "note": old.get("note", "")})


def play(path):
    import sounddevice as sd
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    print(f"   playing {len(pcm) / sr:.1f} s ...", flush=True)
    sd.play(pcm.astype(np.float32) / 32768.0, sr)
    sd.wait()


def summary(items, labels):
    c = Counter(labels.get(it["wav"], {}).get("validity") or "(not labeled)" for it in items)
    print(f"{len(items)} test recordings")
    for k, n in c.most_common():
        print(f"  {k:<15}{n}")


def main():
    items, labels = load_items(), load_validity()
    if "--summary" in sys.argv:
        summary(items, labels)
        return
    todo = items if "--all" in sys.argv else \
        [it for it in items if not labels.get(it["wav"], {}).get("validity")]
    print(f"{len(todo)} recordings to label (of {len(items)}). Keys: v n o e, r replay, s skip, q quit\n")

    for i, it in enumerate(todo, 1):
        cur = labels.get(it["wav"], {}).get("validity", "")
        print(f"[{i}/{len(todo)}] {it['wav']}   target: {it['target']}"
              + (f"   (now: {cur})" if cur else ""))
        play(os.path.join(REC_DIR, it["wav"]))
        while True:
            key = input("   label [v/n/o/e, r, s, q]: ").strip().lower()[:1]
            if key == "r":
                play(os.path.join(REC_DIR, it["wav"]))
            elif key in LABELS or key in ("s", "q"):
                break
        if key == "q":
            break
        if key == "s":
            continue
        note = input("   note (optional): ").strip()
        labels[it["wav"]] = {"validity": LABELS[key], "note": note}
        save_validity(items, labels)          # saved after every label, safe to quit anytime

    save_validity(items, labels)
    print()
    summary(items, labels)
    print(f"\nSaved to {VALIDITY}")


if __name__ == "__main__":
    main()