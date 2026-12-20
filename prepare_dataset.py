"""
Turn a public Mandarin dataset (AISHELL-1 test set) into an index that evaluate.py can run.

EASIEST: straight from Hugging Face (test set only, no manual download):
  pip install datasets
  python prepare_dataset.py --hf --n 200
This streams AISHELL-1 test (dataset "AudioLLMs/aishell_asr_zh_test_v1") and keeps every
10th utterance until it has 200, so it only downloads the first ~2000 clips (~300 MB),
about 6 speakers. Use --every 35 to spread over all 20 test speakers (downloads ~1.1 GB).

MANUAL alternative, if you already have the original archives.
What to download (AISHELL-1, Apache 2.0, https://www.openslr.org/33 or the Hugging Face copy
"AISHELL/AISHELL-1"; you do NOT need the 14 GB of training audio):
  data_aishell/transcript/aishell_transcript_v0.8.txt          the transcript (small)
  data_aishell/wav/S0764.tar.gz, S0765.tar.gz, ...             a few TEST speakers
     test speakers are S0764 to S0916; 3-5 speakers is plenty

Put them in one folder, e.g. downloads/aishell/ (the .tar.gz files can stay packed), then:
  python prepare_dataset.py --transcript downloads/aishell/aishell_transcript_v0.8.txt \\
                            --wav-dir downloads/aishell --n 200
That writes datasets/aishell/ (copied wav files + index.csv). Evaluate with:
  python evaluate.py --index datasets/aishell/index.csv --setups zipformer/fp32 paraformer/int8
  python evaluate.py --index datasets/aishell/index.csv --setups zipformer/fp32 paraformer/int8 --augment

The sample is fixed by --seed, spread evenly over the speakers found.
"""

import argparse
import csv
import io
import os
import random
import re
import tarfile
import wave
from collections import defaultdict

SPEAKER = re.compile(r"S\d{4}")


def read_transcript(path):
    """Lines like 'BAC009S0764W0121 甚至 出现 交易 几乎 停滞 的 情况' -> {id: text}."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(maxsplit=1)
            if len(parts) == 2:
                out[parts[0]] = parts[1].replace(" ", "")
    return out


def find_audio(wav_dir, wanted):
    """{utt_id: (kind, location)} for every wav whose id is in the transcript.
    Looks at loose .wav files and inside .tar.gz/.tgz archives (without unpacking them)."""
    found = {}
    for root, _, files in os.walk(wav_dir):
        for name in files:
            path = os.path.join(root, name)
            if name.endswith(".wav"):
                uid = name[:-4]
                if uid in wanted:
                    found[uid] = ("file", path)
            elif name.endswith((".tar.gz", ".tgz")):
                with tarfile.open(path) as tar:
                    for m in tar.getmembers():
                        if m.isfile() and m.name.endswith(".wav"):
                            uid = os.path.basename(m.name)[:-4]
                            if uid in wanted:
                                found[uid] = ("tar", (path, m.name))
    return found


def read_bytes(kind, loc):
    if kind == "file":
        with open(loc, "rb") as f:
            return f.read()
    tar_path, member = loc
    with tarfile.open(tar_path) as tar:
        return tar.extractfile(member).read()


def is_16k_mono(data):
    with wave.open(io.BytesIO(data)) as w:
        return w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2


def from_hf(repo, every, n):
    """Yield (utt_id, text, wav_bytes) from a Hugging Face audio dataset without decoding audio."""
    try:
        from datasets import Audio, load_dataset
    except ImportError:
        raise SystemExit("Run: pip install datasets")
    ds = load_dataset(repo, split="test", streaming=True)
    audio_col = next(c for c, f in ds.features.items() if type(f).__name__ == "Audio")
    text_col = "answer" if "answer" in ds.features else "text"
    ds = ds.cast_column(audio_col, Audio(decode=False))
    kept = 0
    for i, row in enumerate(ds):
        if i % every:
            continue
        a = row[audio_col]
        uid = os.path.splitext(os.path.basename(a.get("path") or ""))[0] or f"utt{i:05d}"
        yield uid, row[text_col].replace(" ", ""), a["bytes"]
        kept += 1
        if kept % 20 == 0:
            print(f"  {kept}/{n} (row {i})", flush=True)
        if kept >= n:
            break


def write_set(items, out):
    """items: iterable of (uid, text, wav_bytes). Writes out/wav/*.wav and out/index.csv."""
    os.makedirs(os.path.join(out, "wav"), exist_ok=True)
    name = os.path.basename(os.path.normpath(out))
    rows, skipped, seen = [], 0, set()
    for uid, text, data in items:
        if uid in seen:
            uid = f"{uid}_{len(seen)}"
        seen.add(uid)
        try:
            ok = is_16k_mono(data)
        except Exception:
            ok = False
        if not ok or not text:
            skipped += 1
            continue
        with open(os.path.join(out, "wav", uid + ".wav"), "wb") as f:
            f.write(data)
        m = SPEAKER.search(uid)
        rows.append({"timestamp": "", "wav": f"wav/{uid}.wav", "participant": m.group(0) if m else "",
                     "condition": name, "sentence_id": uid, "target": text, "mode": "practice"})
    if not rows:
        raise SystemExit("Nothing usable was written (audio must be 16 kHz mono 16-bit WAV).")
    with open(os.path.join(out, "index.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    speakers = {r["participant"] for r in rows if r["participant"]}
    print(f"speakers: {len(speakers) or '?'}   utterances: {len(rows)}   "
          f"characters: {sum(len(r['target']) for r in rows)}"
          + (f"   (skipped {skipped}: not 16 kHz mono WAV or no text)" if skipped else ""))
    print(f"saved {os.path.join(out, 'index.csv')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", action="store_true", help="stream the AISHELL-1 test set from Hugging Face")
    ap.add_argument("--repo", default="AudioLLMs/aishell_asr_zh_test_v1")
    ap.add_argument("--every", type=int, default=10, help="with --hf: keep every k-th utterance")
    ap.add_argument("--transcript", help="manual mode: aishell_transcript_v0.8.txt")
    ap.add_argument("--wav-dir", help="manual mode: folder with the speaker .tar.gz files or .wav files")
    ap.add_argument("--out", default="datasets/aishell")
    ap.add_argument("--n", type=int, default=200, help="number of utterances to sample")
    ap.add_argument("--seed", type=int, default=12)
    args = ap.parse_args()

    if args.hf:
        write_set(from_hf(args.repo, args.every, args.n), args.out)
        return
    if not (args.transcript and args.wav_dir):
        raise SystemExit("Use --hf, or give both --transcript and --wav-dir.")
    texts = read_transcript(args.transcript)
    print(f"transcript: {len(texts)} sentences")
    found = find_audio(args.wav_dir, texts)
    if not found:
        raise SystemExit("No matching .wav files found. Check --wav-dir (speaker .tar.gz files or wavs).")

    by_spk = defaultdict(list)
    for uid in sorted(found):
        m = SPEAKER.search(uid)
        by_spk[m.group(0) if m else "unknown"].append(uid)
    rng = random.Random(args.seed)
    for uids in by_spk.values():
        rng.shuffle(uids)
    picked, i = [], 0                       # round-robin over speakers -> even spread
    while len(picked) < min(args.n, len(found)):
        for uids in by_spk.values():
            if i < len(uids) and len(picked) < args.n:
                picked.append(uids[i])
        i += 1

    write_set(((uid, texts[uid], read_bytes(*found[uid])) for uid in sorted(picked)), args.out)

if __name__ == "__main__":
    main()