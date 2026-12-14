"""
Mispronunciation detection experiment.

Question: when a student REALLY mispronounces a character, does the app notice?
A strong model can "fix" a mistake by guessing from context (e.g. hear 我想买shì本书
but still output 四), which would hide the error from the learner.

Recording protocol (in the app):
  1. Choose the practice sentence listed below.
  2. In Pengaturan, set "Kondisi rekaman" to  sengaja:M01  (the item id).
  3. Read the sentence normally, EXCEPT the one character: say it the wrong way shown.
  Native / fluent speakers: use participant IDs starting with N (N1, N2) and read all
  sentences normally; their recordings measure false alarms.

Metrics:
  detection rate   % of deliberate errors the app marked as wrong (not counting homophones)
  category correct % of detected errors explained with the right type (tone / initial / final)
  false alarm rate % of characters marked wrong in native speakers' normal readings

Usage:
  python detection_eval.py --list                 # print the protocol table
  python detection_eval.py                        # evaluate with every available model
  python detection_eval.py --setups paraformer/int8 zipformer/int8 --nr off on
"""

import argparse
import csv
import os
from collections import defaultdict
from datetime import datetime

from evaluate import REC_DIR, read_wav, run_one
from models import available_variants, get_recognizer, variant_label
from scoring import cer_details
from sentences import SENTENCES

SENT = {s["id"]: s for s in SENTENCES}

# id: (sentence id, character index in the sentence, what to say instead, expected category)
MISPRONUNCIATIONS = {
    "M01": ("S08", 3, "shì", "initial"),   # 四 sì    -> shì   (s / sh)
    "M02": ("S08", 2, "mài", "tone"),      # 买 mǎi   -> mài   (tone 3 / 4)
    "M03": ("S03", 3, "lè", "initial"),    # 热 rè    -> lè    (r / l)
    "M04": ("S04", 4, "cá", "initial"),    # 茶 chá   -> cá    (ch / c)
    "M05": ("S07", 3, "diàn", "tone"),     # 点 diǎn  -> diàn  (tone 3 / 4)
    "M06": ("S11", 4, "jù", "initial"),    # 去 qù    -> jù    (q / j)
    "M07": ("S10", 5, "kuì", "initial"),   # 贵 guì   -> kuì   (g / k)
    "M08": ("S09", 8, "chuán", "final"),   # 床 chuáng -> chuán (ang / an)
    "M09": ("S02", 2, "wán", "final"),     # 王 wáng  -> wán   (ang / an)
    "M10": ("S05", 3, "guǒ", "tone"),      # 国 guó   -> guǒ   (tone 2 / 3)
}


def print_protocol():
    print(f"{'ID':<5}{'Kalimat':<10}{'Baca kalimat ini':<22}{'Ucapkan salah':<26}{'Jenis'}")
    for mid, (sid, k, say, cat) in MISPRONUNCIATIONS.items():
        s = SENT[sid]
        print(f"{mid:<5}{sid:<10}{s['hanzi']:<18}{s['chars'][k]} {s['syllables'][k]} → {say:<16}{cat}")


def char_status(d, k):
    """What the app said about target character k: ('ok'|'homophone'|'sub'|'del', category)."""
    idx = 0
    for (op, _r, _h), info in zip(d["ops"], d["info"]):
        if op == "ins":
            continue
        if idx == k:
            if op == "sub" and info and info["cat"] == "homophone":
                return "homophone", "homophone"
            return op, (info["cat"] if info else None)
        idx += 1
    return "ok", None


def flagged_chars(d):
    """Number of target characters marked as a pronunciation error."""
    n = 0
    for (op, _r, _h), info in zip(d["ops"], d["info"]):
        if op == "del" or (op == "sub" and not (info and info["cat"] == "homophone")):
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="print the recording protocol")
    ap.add_argument("--setups", nargs="*")
    ap.add_argument("--nr", nargs="*", default=["off"], choices=["off", "on"])
    ap.add_argument("--index", default=os.path.join(REC_DIR, "index.csv"))
    args = ap.parse_args()
    if args.list:
        print_protocol()
        return

    with open(args.index, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["target"]]
    deliberate = [r for r in rows if r["condition"].lower().startswith("sengaja:")]
    native = [r for r in rows if r["participant"].upper().startswith("N")
              and not r["condition"].lower().startswith("sengaja:")]
    if not deliberate:
        raise SystemExit("No recordings with condition 'sengaja:Mxx' yet. Run with --list for the protocol.")
    print(f"{len(deliberate)} deliberate-error recordings, {len(native)} native-speaker recordings\n")

    os.makedirs("results", exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = f"results/detection_{stamp}.csv"
    fields = ["setup", "noise_reduction", "wav", "participant", "item", "sentence_id", "target_char",
              "said_as", "expected", "heard", "app_status", "app_category", "detected", "category_correct"]
    summary = []

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for key in args.setups or available_variants():
            rec = get_recognizer(key)
            for nr_flag in args.nr:
                det = defaultdict(lambda: [0, 0, 0])   # category -> [n, detected, category correct]
                for r in deliberate:
                    mid = r["condition"].split(":", 1)[1].strip().upper()
                    if mid not in MISPRONUNCIATIONS:
                        print(f"  skip {r['wav']}: unknown item {mid}")
                        continue
                    sid, k, say, expected = MISPRONUNCIATIONS[mid]
                    s = SENT[sid]
                    audio, sr = read_wav(os.path.join(REC_DIR, r["wav"]))
                    heard = run_one(rec, audio, sr, nr_flag == "on")["heard"]
                    d = cer_details(s["hanzi"], heard, s["syllables"])
                    status, cat = char_status(d, k)
                    detected = status in ("sub", "del")
                    cat_ok = detected and cat == expected
                    for c in (expected, "ALL"):
                        det[c][0] += 1
                        det[c][1] += detected
                        det[c][2] += cat_ok
                    w.writerow({"setup": key, "noise_reduction": nr_flag, "wav": r["wav"],
                                "participant": r["participant"], "item": mid, "sentence_id": sid,
                                "target_char": f"{s['chars'][k]} {s['syllables'][k]}", "said_as": say,
                                "expected": expected, "heard": heard, "app_status": status,
                                "app_category": cat or "", "detected": int(detected),
                                "category_correct": int(cat_ok)})

                flagged = total = 0
                for r in native:
                    s = SENT[r["sentence_id"]]
                    audio, sr = read_wav(os.path.join(REC_DIR, r["wav"]))
                    heard = run_one(rec, audio, sr, nr_flag == "on")["heard"]
                    d = cer_details(s["hanzi"], heard, s["syllables"])
                    flagged += flagged_chars(d)
                    total += d["N"]
                fa = flagged / total if total else None

                for c, (n, dn, cn) in sorted(det.items()):
                    summary.append((variant_label(key), nr_flag, c, n, dn / n, (cn / dn) if dn else 0.0, fa))

    print(f"{'setup':<18}{'NR':<5}{'type':<10}{'n':>4}{'detected':>10}{'type ok':>9}{'false alarm':>13}")
    for setup, nr_flag, c, n, dr, cr, fa in summary:
        fa_s = "–" if fa is None else f"{fa:.1%}"
        print(f"{setup:<18}{nr_flag:<5}{c:<10}{n:>4}{dr:>10.0%}{cr:>9.0%}{fa_s:>13}")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()