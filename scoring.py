"""
Scoring: compares what the student said (hypothesis) with the target sentence (reference).
- Character-level Levenshtein alignment -> CER = (S + D + I) / N
- HTML highlighting of each character
- Pinyin of what was heard (pypinyin)
"""

import html
import re
import unicodedata

try:
    from pypinyin import pinyin as _pinyin, Style
except ImportError:          # app still works without pinyin
    _pinyin = None

# keep Chinese characters, letters and digits; drop punctuation and spaces
_KEEP = re.compile(r"[一-鿿A-Za-z0-9]")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").lower()
    return "".join(_KEEP.findall(text))


def align(ref: str, hyp: str):
    """Levenshtein alignment. Returns list of (op, ref_char, hyp_char).
    op: 'ok' (correct), 'sub' (substitution), 'del' (deletion), 'ins' (insertion)."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1,          # deletion
                          d[i][j - 1] + 1,          # insertion
                          d[i - 1][j - 1] + cost)   # match / substitution
    ops, i, j = [], n, m
    # backtrace; on ties prefer: match > deletion/insertion > substitution,
    # so a skipped character is shown as "not heard" instead of a chain of substitutions
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i - 1] == hyp[j - 1] and d[i][j] == d[i - 1][j - 1]:
            ops.append(("ok", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(("del", ref[i - 1], ""))
            i -= 1
        elif j > 0 and d[i][j] == d[i][j - 1] + 1:
            ops.append(("ins", "", hyp[j - 1]))
            j -= 1
        else:
            ops.append(("sub", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
    return ops[::-1]


CATEGORIES = ["homophone", "tone", "initial", "final", "other"]


def cer_details(ref_raw: str, hyp_raw: str, target_syllables=None) -> dict:
    """CER plus pinyin-based error analysis.
    cer : character error rate, (S + D + I) / N  -> the standard ASR metric
    per : pronunciation error rate, same but homophone substitutions are not counted
          (the student said the right sound; the model chose another character)
    score = (1 - per) * 100, shown to the student."""
    from pronunciation import analyze   # local import keeps scoring usable on its own

    ref, hyp = normalize(ref_raw), normalize(hyp_raw)
    ops = align(ref, hyp)
    s = sum(o[0] == "sub" for o in ops)
    dl = sum(o[0] == "del" for o in ops)
    ins = sum(o[0] == "ins" for o in ops)
    n = max(len(ref), 1)
    cer = (s + dl + ins) / n

    info = analyze(ops, target_syllables, hyp)
    cats = {c: sum(1 for x in info if x and x["cat"] == c) for c in CATEGORIES}
    per = (s - cats["homophone"] + dl + ins) / n
    return {"ops": ops, "info": info, "S": s, "D": dl, "I": ins, "N": len(ref),
            "cer": cer, "per": per, "cats": cats, "score": max(0.0, 1.0 - per) * 100}


def to_pinyin(text: str) -> str:
    if not text:
        return ""
    if _pinyin is None:
        return "(install pypinyin to see pinyin)"
    return " ".join(p[0] for p in _pinyin(text, style=Style.TONE, errors="ignore"))


def highlight_html(ops) -> str:
    out = []
    for op, r, h in ops:
        r, h = html.escape(r), html.escape(h)
        if op == "ok":
            out.append(f'<span class="ch ok">{r}</span>')
        elif op == "sub":
            out.append(f'<span class="ch sub" title="heard: {h}">{r}<span class="heardas">→ {h}</span></span>')
        elif op == "del":
            out.append(f'<span class="ch del" title="not heard">{r}</span>')
        else:
            out.append(f'<span class="ch ins" title="extra">+{h}</span>')
    return "".join(out)