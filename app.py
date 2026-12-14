"""
Latihan Bicara Mandarin — real-time local speech recognition for Indonesian students.

Run:  python app.py      -> opens http://127.0.0.1:7860 in your browser
"""

import csv
import html
import inspect
import os
import random
from datetime import datetime

import gradio as gr

import sys

from asr_engine import ASREngine, list_input_devices, save_wav
from models import available_variants, get_recognizer, variant_label
from scoring import cer_details, normalize, to_pinyin
from sentences import SENTENCES, by_label

LOG_PATH = "logs/attempts.csv"
REC_DIR = "recordings"
REC_INDEX = os.path.join(REC_DIR, "index.csv")
REC_FIELDS = ["wav", "timestamp", "participant", "condition", "mode", "sentence_id", "target"]
LOG_FIELDS = ["timestamp", "participant", "condition", "model", "noise_reduction", "wav",
              "mode", "sentence_id", "target", "heard",
              "S", "D", "I", "N", "cer", "per", "score",
              "homophone", "tone", "initial", "final", "other",
              "first_text_latency_s", "mean_update_latency_s", "rtf", "audio_sec"]

MODE_PRACTICE, MODE_FREE = "Latihan", "Bicara bebas"
IDLE_TIMEOUT_SEC = 4.0   # practice: finish if nothing new is heard for this long
DEFAULT_MIC = "Bawaan"

VARIANTS = available_variants()
if not VARIANTS:
    sys.exit("No speech recognition model found. Download one (see models.py) next to app.py.")
VARIANT_CHOICES = [(variant_label(k), k) for k in VARIANTS]
get_recognizer(VARIANTS[0])          # load the default model at startup
engine = ASREngine()
print("Model ready.")

SENT_MAP = by_label()
LABELS = list(SENT_MAP.keys())

# what the sheet is showing right now (single-user local app)
view = {
    "mode": MODE_PRACTICE,
    "sentence": SENTENCES[0],
    "participant": "",
    "condition": "",
    "model": VARIANTS[0],
    "noise_reduction": False,
    "scored": True,      # has the last attempt been scored + logged?
    "show_live": False,  # show transcript + metrics from the engine?
    "result": None,      # {"d": cer_details(...), "heard": str} after a practice attempt
}


# ---------------------------------------------------------------- helpers
def append_csv(path, fields, row):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerow(row)


def log_attempt(row: dict):
    append_csv(LOG_PATH, LOG_FIELDS, row)


def save_recording(audio, ts, mode, sentence):
    """Save the raw microphone audio so the same recording can be re-run through other models."""
    if len(audio) < 1600:          # shorter than 0.1 s: nothing worth keeping
        return ""
    os.makedirs(REC_DIR, exist_ok=True)
    who = view["participant"] or "anon"
    sid = sentence["id"] if mode == MODE_PRACTICE else "free"
    name = f"{ts.replace(':', '').replace('-', '')}_{who}_{sid}.wav"
    save_wav(os.path.join(REC_DIR, name), audio)
    append_csv(REC_INDEX, REC_FIELDS, {
        "wav": name, "timestamp": ts, "participant": view["participant"],
        "condition": view["condition"], "mode": mode,
        "sentence_id": sentence["id"] if mode == MODE_PRACTICE else "",
        "target": sentence["hanzi"] if mode == MODE_PRACTICE else "",
    })
    return name


def num(x, digits=2):
    """Indonesian decimal comma."""
    return "–" if x is None else f"{x:.{digits}f}".replace(".", ",")


e = html.escape


# ---------------------------------------------------------------- the sheet
def grid_html(s, result):
    """Row of 田字格 squares. With a result, errors are marked like a teacher's red pen."""
    if result is None:
        cells = [("plain", i, "", None) for i in range(len(s["chars"]))]
    else:
        cells, k = [], 0
        for (op, _ref, heard), info in zip(result["d"]["ops"], result["d"]["info"]):
            if op == "ins":
                cells.append(("ins", None, heard, info))
            else:
                if op == "sub" and info and info["cat"] == "homophone":
                    op = "homo"          # same sound: not a pronunciation error
                cells.append((op, k, heard, info))
                k += 1

    out = []
    for state, i, heard, info in cells:
        if state == "ins":
            out.append(f'<div class="cell is-ins" title="Tambahan: {e(heard)}">'
                       f'<div class="py">&nbsp;</div>'
                       f'<div class="caret-mark"><span>{e(heard)}</span>∧</div>'
                       f'<div class="said"></div></div>')
            continue
        marks = ""
        title = ""
        if state == "sub":
            marks = '<span class="ring"></span>'
        elif state == "del":
            marks = '<span class="slash"></span>'
        if info:
            title = f' title="{e(info["text"])}"'
        said = ""
        if state == "sub":
            label = f'<span class="why">{e(info["label"])}</span>' if info and info["label"] else ""
            said = f'{e(heard)}{label}'
        elif state == "homo":
            said = '<span class="why ok">bunyi sama</span>'
        below = f'<div class="said">{said}</div>' if result is not None else ""
        out.append(f'<div class="cell is-{state}"{title}>'
                   f'<div class="py">{e(s["syllables"][i])}</div>'
                   f'<div class="tzg"><span class="hz">{e(s["chars"][i])}</span>{marks}</div>'
                   f'{below}</div>')
    return f'<div class="grid">{"".join(out)}</div>'


def grade_html(result):
    if result is None:
        return ""
    score = result["d"]["score"]
    if score >= 85:
        zh, idn = "很好", "Bagus sekali"
    elif score >= 60:
        zh, idn = "不错", "Lumayan, latih lagi bagian yang dilingkari"
    else:
        zh, idn = "加油", "Ayo coba lagi, pelan-pelan"
    return (f'<div class="grade"><div class="grade-num">{score:.0f}</div>'
            f'<div class="grade-word">{zh}</div><div class="grade-idn">{idn}</div></div>')


def note_html(result):
    if result is None:
        return ""
    d = result["d"]
    items = [x["text"] for x in d["info"] if x]
    if items:
        body = "<ul class=\"fixes\">" + "".join(f"<li>{e(t)}</li>" for t in items) + "</ul>"
    else:
        body = '<p class="note">Semua karakter terdengar dengan benar.</p>'
    detail = (f'CER {num(d["cer"])}: {d["S"]} salah dengar, {d["D"]} tidak terdengar, '
              f'{d["I"]} tambahan, dari {d["N"]} karakter. Nilai tidak dikurangi untuk '
              f'karakter yang bunyinya sama.')
    return f'{body}<p class="note subtle">{detail}</p>'


def status_html(snap):
    if snap["error"]:
        return (f'<span class="status err">Mikrofon tidak bisa dibuka ({e(snap["error"])}). '
                f'Pilih mikrofon lain di Pengaturan.</span>')
    label = {"Listening": "Mendengarkan", "Stopped": "Selesai", "Idle": "Siap"}.get(
        snap["status"], snap["status"])
    cls = "on" if snap["running"] else ""
    return f'<span class="status {cls}"><span class="dot"></span>{label}</span>'


def render(snap=None):
    snap = snap or engine.snapshot()
    live = view["show_live"]
    practice = view["mode"] == MODE_PRACTICE
    s = view["sentence"]
    result = view["result"] if practice else None

    # --- written line (what the model hears)
    text = ""
    if live:
        text = e("".join(snap["finals"]))
        if snap["partial"]:
            text += f'<span class="partial">{e(snap["partial"])}</span>'
        if snap["running"]:
            text += '<span class="pen"></span>'
    if not text:
        text = ('<span class="placeholder">Tekan <b>Mulai bicara</b>, lalu baca kalimat di atas '
                'dengan suara jelas.</span>' if practice else
                '<span class="placeholder">Tekan <b>Mulai bicara</b>, lalu bicara dalam '
                'bahasa Mandarin.</span>')
    heard_py = ""
    if live and not snap["running"]:
        heard = "".join(snap["finals"])
        if heard:
            heard_py = f'<div class="heard-py">{e(to_pinyin(heard))}</div>'

    # --- footer: status, mic level, metrics
    level = min(100, int(snap["level"] * 800)) if (live and snap["running"]) else 0
    metrics = ""
    if live:
        setup = variant_label(view["model"]) + (", pengurangan bising" if view["noise_reduction"] else "")
        metrics = (f'<span>{e(setup)}</span>'
                   f'<span>Teks pertama {num(snap["first_text_latency"])} dtk</span>'
                   f'<span>Pembaruan {num(snap["mean_update_latency"])} dtk</span>'
                   f'<span>RTF {num(snap["rtf"])}</span>')

    if practice:
        top = (f'<div class="sheet-top"><div><div class="level">{e(s["level"])}</div>'
               f'{grid_html(s, result)}'
               f'<p class="meaning">{e(s["indo"])}</p></div>{grade_html(result)}</div>')
    else:
        top = ('<div class="sheet-top"><div><div class="level">Bicara bebas</div>'
               '<p class="meaning">Bicara apa saja. Teks muncul selama kamu berbicara; '
               'tekan Berhenti jika sudah selesai.</p></div></div>')

    return f"""
    <div class="sheet {'free' if not practice else ''}">
      {top}
      <div class="writing">
        <div class="line">{text}</div>
        {heard_py}
      </div>
      {note_html(result)}
      <div class="foot">
        {status_html(snap) if live else status_html({**snap, "status": "Idle", "running": False, "error": ""})}
        <span class="level-meter" aria-label="Volume mikrofon"><span style="width:{level}%"></span></span>
        <span class="metrics">{metrics}</span>
      </div>
    </div>"""


MASTHEAD = """
<header class="masthead">
  <div class="tzg mini" aria-hidden="true"><span class="hz">说</span></div>
  <div>
    <h1>Latihan Bicara Mandarin</h1>
    <p>Baca kalimat, dengar apa yang ditangkap komputer, perbaiki yang salah.
       Pengenalan suara berjalan langsung di laptop ini.</p>
  </div>
</header>"""


# ---------------------------------------------------------------- callbacks
def parse_device(dev):
    if not dev or dev == DEFAULT_MIC:
        return None
    return int(dev.split(":")[0])


def on_start(mode, label, participant, device, model, noise_reduction, condition):
    view.update(mode=mode, sentence=SENT_MAP[label], participant=(participant or "").strip(),
                model=model, noise_reduction=bool(noise_reduction),
                condition=(condition or "").strip(),
                scored=False, show_live=True, result=None)
    practice = mode == MODE_PRACTICE
    target_len = len(normalize(SENT_MAP[label]["hanzi"]))
    engine.start(get_recognizer(model), device=parse_device(device),
                 stop_at_endpoint=practice, noise_reduction=bool(noise_reduction),
                 # keep listening through pauses until ~80% of the sentence has been heard
                 stop_when=lambda said: len(normalize(said)) >= 0.8 * target_len,
                 idle_timeout=IDLE_TIMEOUT_SEC)
    return render(), gr.Timer(active=True)


def on_stop():
    engine.stop()


def on_tick():
    snap = engine.snapshot()
    if not snap["running"] and not view["scored"]:
        view["scored"] = True
        heard = "".join(snap["finals"])
        s = view["sentence"]
        ts = datetime.now().isoformat(timespec="seconds")
        wav = save_recording(engine.raw_audio(), ts, view["mode"], s)
        row = {
            "timestamp": ts, "participant": view["participant"], "condition": view["condition"],
            "model": view["model"], "noise_reduction": int(view["noise_reduction"]), "wav": wav,
            "mode": view["mode"], "heard": heard,
            "first_text_latency_s": snap["first_text_latency"],
            "mean_update_latency_s": snap["mean_update_latency"],
            "rtf": snap["rtf"], "audio_sec": round(snap["audio_sec"], 2),
        }
        if view["mode"] == MODE_PRACTICE:
            d = cer_details(s["hanzi"], heard, s["syllables"])
            view["result"] = {"d": d, "heard": heard}
            row.update(sentence_id=s["id"], target=s["hanzi"], S=d["S"], D=d["D"], I=d["I"],
                       N=d["N"], cer=round(d["cer"], 4), per=round(d["per"], 4),
                       score=round(d["score"], 1), **d["cats"])
        log_attempt(row)
    return render(snap), gr.Timer(active=snap["running"])


def show_sentence(label):
    view.update(sentence=SENT_MAP[label], result=None, show_live=False)
    return render()


def on_random(label):
    choices = [l for l in LABELS if l != label] or LABELS
    new = random.choice(choices)
    return new, show_sentence(new)


def on_next(label):
    new = LABELS[(LABELS.index(label) + 1) % len(LABELS)]
    return new, show_sentence(new)


def on_mode(mode, label):
    view.update(mode=mode, sentence=SENT_MAP[label], result=None, show_live=False)
    return gr.update(visible=(mode == MODE_PRACTICE)), render()


# ---------------------------------------------------------------- styling
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans:wght@400;500&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root{
  --desk:#EEF2EC; --paper:#FFFFFF; --grid:#8FBF9A; --grid-soft:#C4DCC9;
  --ink:#1C2733; --pen:#2340A8; --red:#D0312D; --muted:#6B7C72; --rule:#DCE5DE;
  --kai:"KaiTi","STKaiti","Kaiti SC","AR PL UKai CN","BiauKai",serif;
  --ui:"Plus Jakarta Sans",system-ui,-apple-system,"Segoe UI",sans-serif;
  --py:"Noto Sans","Segoe UI",system-ui,sans-serif;
}
body,.gradio-container{background:var(--desk) !important}
.gradio-container{max-width:960px !important;margin:0 auto !important;font-family:var(--ui) !important;color:var(--ink)}
footer{display:none !important}

/* masthead */
.masthead{display:flex;gap:16px;align-items:center;padding:8px 0 4px}
.masthead h1{font-size:22px;font-weight:700;margin:0;letter-spacing:-.01em;color:var(--ink)}
.masthead p{font-size:15px;margin:2px 0 0;color:var(--muted);max-width:62ch;line-height:1.5}

/* 田字格 */
.tzg{position:relative;width:64px;height:64px;border:1.5px solid var(--grid);background:var(--paper)}
.tzg::before{content:"";position:absolute;left:50%;top:0;bottom:0;border-left:1px dashed var(--grid-soft)}
.tzg::after{content:"";position:absolute;top:50%;left:0;right:0;border-top:1px dashed var(--grid-soft)}
.hz{position:relative;z-index:1;display:block;text-align:center;font-family:var(--kai);
  font-size:44px;line-height:62px;color:var(--ink)}
.tzg.mini{width:48px;height:48px;flex:none}
.tzg.mini .hz{font-size:32px;line-height:46px;color:var(--red)}

/* the sheet */
.sheet{background:var(--paper);border:1px solid var(--rule);border-radius:6px;padding:28px 32px 18px}
.sheet-top{display:flex;justify-content:space-between;gap:24px;align-items:flex-start}
.level{font-size:13px;font-weight:600;color:var(--grid);margin-bottom:10px}
.grid{display:flex;flex-wrap:wrap;gap:14px 6px;align-items:flex-end}
.cell{display:flex;flex-direction:column;align-items:center}
.cell .py{font-family:var(--py);font-size:15px;color:var(--muted);height:22px;line-height:22px}
.meaning{font-size:15px;color:var(--muted);margin:14px 0 0;max-width:62ch}

/* red pen */
.ring{position:absolute;inset:2px -2px;border:2px solid var(--red);border-radius:50%;
  transform:rotate(-7deg);z-index:2;pointer-events:none}
.said{height:46px;text-align:center;padding-top:4px;font-family:var(--kai);font-size:28px;line-height:30px;color:var(--red)}
.is-del .hz{color:#BCC6C0}
.why{display:block;font-family:var(--ui);font-size:11px;line-height:1.2;color:var(--red);margin-top:1px;white-space:nowrap}
.why.ok{color:var(--muted);margin-top:8px}
.fixes{margin:16px 0 0;padding-left:20px;max-width:72ch;font-size:14px;line-height:1.55;color:var(--ink)}
.fixes li{margin:3px 0}
.slash{position:absolute;inset:0;z-index:2;
  background:linear-gradient(to top right,transparent calc(50% - 1px),var(--red) 50%,transparent calc(50% + 1px));opacity:.75}
.caret-mark{height:64px;display:flex;flex-direction:column;justify-content:flex-end;align-items:center;
  color:var(--red);font-size:18px;line-height:1;padding-bottom:2px}
.caret-mark span{font-family:var(--kai);font-size:22px;margin-bottom:2px}

.grade{text-align:right;flex:none;color:var(--red);font-family:var(--kai)}
.grade-num{font-size:56px;line-height:1;text-decoration:underline double;text-underline-offset:8px;text-decoration-thickness:2px}
.grade-word{font-size:26px;margin-top:10px}
.grade-idn{font-family:var(--ui);font-size:13px;line-height:1.4;color:var(--muted);max-width:24ch;margin-left:auto;margin-top:4px;text-wrap:balance}

/* writing line: what the model heard, in blue ballpoint */
.writing{margin-top:26px}
.line{min-height:58px;padding:4px 2px 8px;border-bottom:1.5px solid var(--grid-soft);
  font-family:var(--kai);font-size:34px;line-height:46px;color:var(--pen)}
.sheet.free .line{min-height:150px;background:repeating-linear-gradient(var(--paper) 0 45px,var(--grid-soft) 45px 46.5px);border-bottom:none}
.partial{opacity:.6}
.pen{display:inline-block;width:2px;height:32px;margin-left:3px;vertical-align:-5px;background:var(--pen);animation:blink 1s steps(1) infinite}
@keyframes blink{50%{opacity:0}}
.placeholder{font-family:var(--ui);font-size:15px;color:var(--muted)}
.heard-py{font-family:var(--py);font-size:15px;color:var(--muted);margin-top:6px}

.note{font-size:14px;line-height:1.55;color:var(--ink);margin:16px 0 0;max-width:70ch}
.note.subtle{color:var(--muted);margin-top:4px;font-size:13px}

.foot{display:flex;align-items:center;gap:16px;margin-top:22px;padding-top:12px;
  border-top:1px dashed var(--rule);font-size:13px;color:var(--muted);flex-wrap:wrap}
.status{display:inline-flex;align-items:center;gap:7px;font-weight:600}
.status .dot{width:8px;height:8px;border-radius:50%;background:#B8C2BC}
.status.on{color:var(--red)} .status.on .dot{background:var(--red)}
.status.err{color:var(--red);font-weight:500}
.level-meter{width:90px;height:4px;background:var(--rule);border-radius:2px;overflow:hidden}
.level-meter span{display:block;height:100%;background:var(--grid);transition:width .1s linear}
.metrics{display:inline-flex;gap:16px;margin-left:auto}

/* controls */
#start-btn{min-height:48px;font-size:16px;font-weight:600}
#stop-btn{min-height:48px;font-size:16px}
#mode-toggle{justify-content:flex-end}

@media (max-width:640px){
  .sheet{padding:20px 16px 14px}
  .tzg{width:50px;height:50px}.hz{font-size:34px;line-height:48px}
  .caret-mark{height:50px}
  .sheet-top{flex-direction:column-reverse}
  .grade{text-align:left}.grade-idn{margin-left:0}
  .metrics{margin-left:0}
}
@media (prefers-reduced-motion:reduce){
  .pen{animation:none}.level-meter span{transition:none}
}
"""

THEME = gr.themes.Base(
    primary_hue="blue", neutral_hue="gray", radius_size="sm",
    font=[gr.themes.GoogleFont("Plus Jakarta Sans"), "system-ui", "sans-serif"],
).set(
    body_background_fill="#EEF2EC",
    button_primary_background_fill="#2340A8",
    button_primary_background_fill_hover="#1B3288",
    button_primary_text_color="#FFFFFF",
    button_secondary_background_fill="#FFFFFF",
)

# Always light mode (Gradio otherwise follows the computer's dark/light setting)
FORCE_LIGHT = """
() => {
  const url = new URL(window.location);
  if (url.searchParams.get('__theme') !== 'light') {
    url.searchParams.set('__theme', 'light');
    window.location.href = url.href;
  }
}"""

# Gradio 6 moved `css`/`theme`/`js` from Blocks() to launch(); support both versions
_IN_LAUNCH = "css" in inspect.signature(gr.Blocks.launch).parameters
_style = {"css": CSS, "theme": THEME, "js": FORCE_LIGHT}

# ---------------------------------------------------------------- layout
with gr.Blocks(title="Latihan Bicara Mandarin", **({} if _IN_LAUNCH else _style)) as demo:
    with gr.Row(equal_height=True):
        gr.HTML(MASTHEAD)
        mode = gr.Radio([MODE_PRACTICE, MODE_FREE], value=MODE_PRACTICE, show_label=False,
                        container=False, elem_id="mode-toggle", scale=0, min_width=240)

    with gr.Row(visible=True) as practice_controls:
        sentence = gr.Dropdown(LABELS, value=LABELS[0], show_label=False, container=False, scale=6)
        rand_btn = gr.Button("Acak", variant="secondary", scale=1, min_width=90)
        next_btn = gr.Button("Kalimat berikutnya", variant="secondary", scale=2, min_width=170)

    sheet = gr.HTML(render())

    with gr.Row():
        start_btn = gr.Button("Mulai bicara", variant="primary", elem_id="start-btn", scale=3)
        stop_btn = gr.Button("Berhenti", variant="secondary", elem_id="stop-btn", scale=1)

    with gr.Accordion("Pengaturan", open=False):
        participant = gr.Textbox(label="ID peserta untuk user testing (misalnya U1)")
        condition = gr.Textbox(label="Kondisi rekaman untuk eksperimen (misalnya tenang, bising)")
        device = gr.Dropdown([DEFAULT_MIC] + list_input_devices(), value=DEFAULT_MIC,
                             label="Mikrofon")
        with gr.Row():
            model = gr.Dropdown(VARIANT_CHOICES, value=VARIANTS[0], label="Model pengenalan suara")
            noise_reduction = gr.Checkbox(label="Kurangi kebisingan", value=False)

    timer = gr.Timer(0.15, active=False)

    sentence.input(show_sentence, sentence, sheet)
    rand_btn.click(on_random, sentence, [sentence, sheet])
    next_btn.click(on_next, sentence, [sentence, sheet])
    mode.change(on_mode, [mode, sentence], [practice_controls, sheet])
    start_btn.click(on_start, [mode, sentence, participant, device, model, noise_reduction, condition],
                    [sheet, timer])
    stop_btn.click(on_stop, None, None)
    timer.tick(on_tick, None, [sheet, timer])

if __name__ == "__main__":
    demo.launch(inbrowser=True, **(_style if _IN_LAUNCH else {}))