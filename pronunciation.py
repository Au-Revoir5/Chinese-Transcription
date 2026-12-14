"""
Pronunciation error classification using pinyin.

When the model hears a different character than the target, we compare their pinyin
to explain WHY, in terms a learner understands:

  homophone  same syllable and tone (是 shì / 事 shì) -> the student said it right,
             the model just picked another character. NOT a pronunciation error.
  tone       same sound, different tone (买 mǎi / 卖 mài)
  initial    different starting consonant, same ending (四 sì / 是 shì: s vs sh)
  final      same starting consonant, different ending (床 chuáng / 船 chuán: ang vs an)
  other      sound is completely different

A pinyin syllable = initial (consonant) + final (vowel part) + tone (1-4, 5 = neutral).
"""

import re

try:
    from pypinyin import Style, lazy_pinyin
except ImportError:
    lazy_pinyin = None

# initials, longest first so "zh" matches before "z"
INITIALS = ["zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h",
            "j", "q", "x", "r", "z", "c", "s", "y", "w"]

# pairs that Indonesian learners often mix up (used for clearer labels)
CONFUSABLE_INITIALS = {frozenset(p) for p in [
    ("s", "sh"), ("z", "zh"), ("c", "ch"), ("z", "j"), ("zh", "j"), ("c", "q"), ("ch", "q"),
    ("s", "x"), ("sh", "x"), ("n", "l"), ("r", "l"), ("f", "h"),
    ("b", "p"), ("d", "t"), ("g", "k"), ("j", "q"), ("z", "c"), ("zh", "ch")]}

_TONE_MARKS = {
    "ā": ("a", 1), "á": ("a", 2), "ǎ": ("a", 3), "à": ("a", 4),
    "ē": ("e", 1), "é": ("e", 2), "ě": ("e", 3), "è": ("e", 4),
    "ī": ("i", 1), "í": ("i", 2), "ǐ": ("i", 3), "ì": ("i", 4),
    "ō": ("o", 1), "ó": ("o", 2), "ǒ": ("o", 3), "ò": ("o", 4),
    "ū": ("u", 1), "ú": ("u", 2), "ǔ": ("u", 3), "ù": ("u", 4),
    "ǖ": ("v", 1), "ǘ": ("v", 2), "ǚ": ("v", 3), "ǜ": ("v", 4), "ü": ("v", 5),
}
_MARK = {v: k for k, v in _TONE_MARKS.items() if v[1] != 5}

TONE_NAME = {1: "nada 1", 2: "nada 2", 3: "nada 3", 4: "nada 4", 5: "nada netral"}


# ---------------------------------------------------------------- parsing
def parse_marked(syl: str):
    """'xiǎng' -> ('xiang', 3); 'sheng' -> ('sheng', 5)"""
    base, tone = [], 5
    for ch in syl.strip().lower():
        if ch in _TONE_MARKS:
            b, t = _TONE_MARKS[ch]
            base.append(b)
            if t != 5:
                tone = t
        elif ch.isalpha():
            base.append(ch)
    return "".join(base), tone


def parse_tone3(syl: str):
    """'shi4' -> ('shi', 4); 'le5' / 'le' -> ('le', 5); ü may come as 'v' or 'ü'."""
    m = re.fullmatch(r"([a-zü]+)([1-5]?)", syl.strip().lower())
    if not m:
        return None
    return m.group(1).replace("ü", "v"), int(m.group(2) or 5)


def split(base: str):
    """'shang' -> ('sh', 'ang'); 'an' -> ('', 'an')"""
    for ini in INITIALS:
        if base.startswith(ini) and len(base) > len(ini):
            return ini, base[len(ini):]
    return "", base


def to_marked(base: str, tone: int) -> str:
    """('mai', 3) -> 'mǎi'. Standard rule: a or e takes the mark; in 'ou' the o; else the last vowel."""
    if tone == 5:
        return base.replace("v", "ü")
    if "a" in base:
        i = base.index("a")
    elif "e" in base:
        i = base.index("e")
    elif "ou" in base:
        i = base.index("o")
    else:
        i = max(base.rfind(v) for v in "iouv")
    mark = _MARK.get((base[i], tone), base[i])
    return (base[:i] + mark + base[i + 1:]).replace("v", "ü")


# ---------------------------------------------------------------- heard text -> syllables
_HANZI = re.compile(r"[一-鿿]+")


def syllables_of(text: str):
    """One (base, tone) per character of text (None for non-Chinese characters).
    Runs pypinyin on whole runs of characters so words get their correct reading."""
    out = [None] * len(text)
    if lazy_pinyin is None:
        return out
    for m in _HANZI.finditer(text):
        sy = lazy_pinyin(m.group(), style=Style.TONE3, neutral_tone_with_five=True)
        if len(sy) == len(m.group()):
            for k, s in enumerate(sy):
                out[m.start() + k] = parse_tone3(s)
    return out


# ---------------------------------------------------------------- classification
def classify(target, heard):
    """target, heard: (base, tone). Returns (category, detail dict)."""
    if not target or not heard:
        return "other", {}
    (tb, tt), (hb, ht) = target, heard
    tone_differs = tt != ht and tt != 5 and ht != 5     # ignore neutral-tone differences
    if tb == hb:
        return ("tone" if tone_differs else "homophone"), {"tone": (tt, ht)}
    ti, tf = split(tb)
    hi, hf = split(hb)
    if tf == hf and ti != hi:
        return "initial", {"initial": (ti, hi), "tone": (tt, ht) if tone_differs else None}
    if ti == hi and tf != hf:
        return "final", {"final": (tf, hf), "tone": (tt, ht) if tone_differs else None}
    return "other", {}


def explain(cat, info, t_char, t_syl, h_char, h_syl) -> str:
    """One Indonesian sentence for the learner."""
    t = f"{t_char} {to_marked(*t_syl)}" if t_syl else t_char
    h = f"{h_char} {to_marked(*h_syl)}" if h_syl else h_char
    tone_part = ""
    if info.get("tone") and cat != "homophone":
        a, b = info["tone"]
        tone_part = f", dan {TONE_NAME[a]} terdengar seperti {TONE_NAME[b]}" if cat != "tone" else ""
    if cat == "homophone":
        return (f"{t} dan {h_char} bunyinya sama, jadi pelafalanmu benar. "
                f"Komputer hanya memilih karakter lain.")
    if cat == "tone":
        a, b = info["tone"]
        return f"{t} terdengar seperti {h}: bunyinya benar, tapi {TONE_NAME[a]} terdengar seperti {TONE_NAME[b]}."
    if cat == "initial":
        a, b = info["initial"]
        return f"{t} terdengar seperti {h}: konsonan awal “{a}” terdengar seperti “{b}”{tone_part}."
    if cat == "final":
        a, b = info["final"]
        return f"{t} terdengar seperti {h}: akhiran “{a}” terdengar seperti “{b}”{tone_part}."
    return f"{t} terdengar seperti {h}."


def short_label(cat, info) -> str:
    """Tiny label under a circled character in the grid."""
    if cat == "tone":
        a, b = info["tone"]
        return f"nada {a}→{b}"
    if cat == "initial":
        a, b = info["initial"]
        return f"{a}/{b}"
    if cat == "final":
        a, b = info["final"]
        return f"{a}/{b}"
    return ""


def analyze(ops, target_syllables, hyp_text):
    """For each op from scoring.align(), add pinyin-based info.
    target_syllables: one tone-marked syllable per target character (from sentences.py).
    Returns list of dicts (same length as ops) with keys: cat, label, text."""
    hyp_syl = syllables_of(hyp_text)
    tsyl = [parse_marked(s) for s in target_syllables] if target_syllables else []
    out, k, j = [], 0, 0          # k: index in target, j: index in heard text
    for op, r, h in ops:
        if op == "ins":
            out.append({"cat": "insertion", "label": "", "text": f"Ada tambahan “{h}” yang tidak ada di kalimat."})
            j += 1
            continue
        t_syl = tsyl[k] if k < len(tsyl) else None
        if op == "ok":
            out.append(None)
        elif op == "del":
            t = f"{r} {to_marked(*t_syl)}" if t_syl else r
            out.append({"cat": "deletion", "label": "", "text": f"{t} tidak terdengar."})
        else:  # sub
            h_syl = hyp_syl[j] if j < len(hyp_syl) else None
            cat, info = classify(t_syl, h_syl)
            out.append({"cat": cat, "label": short_label(cat, info),
                        "text": explain(cat, info, r, t_syl, h, h_syl)})
        k += 1
        if op in ("ok", "sub"):
            j += 1
    return out