"""
Practice sentences for Indonesian students learning Mandarin.
Fields:
  id, level, hanzi
  py    : pinyin, one syllable per Chinese character (punctuation has no syllable)
  indo  : Indonesian meaning
Add your own sentences in the same format — the check at the bottom tells you if
the number of syllables doesn't match the number of characters.
"""

import re

SENTENCES = [
    # --- HSK 1 ---
    {"id": "S01", "level": "HSK 1", "hanzi": "你好，我是学生。",
     "py": "nǐ hǎo wǒ shì xué sheng", "indo": "Halo, saya seorang pelajar."},
    {"id": "S02", "level": "HSK 1", "hanzi": "我叫王明。",
     "py": "wǒ jiào Wáng Míng", "indo": "Nama saya Wang Ming."},
    {"id": "S03", "level": "HSK 1", "hanzi": "今天很热。",
     "py": "jīn tiān hěn rè", "indo": "Hari ini sangat panas."},
    {"id": "S04", "level": "HSK 1", "hanzi": "我喜欢喝茶。",
     "py": "wǒ xǐ huan hē chá", "indo": "Saya suka minum teh."},
    {"id": "S05", "level": "HSK 1", "hanzi": "你是哪国人？",
     "py": "nǐ shì nǎ guó rén", "indo": "Kamu orang dari negara mana?"},
    {"id": "S06", "level": "HSK 1", "hanzi": "我是印度尼西亚人。",
     "py": "wǒ shì Yìn dù ní xī yà rén", "indo": "Saya orang Indonesia."},
    {"id": "S07", "level": "HSK 1", "hanzi": "现在几点？",
     "py": "xiàn zài jǐ diǎn", "indo": "Sekarang jam berapa?"},
    {"id": "S08", "level": "HSK 1", "hanzi": "我想买四本书。",
     "py": "wǒ xiǎng mǎi sì běn shū", "indo": "Saya ingin membeli empat buku."},
    # --- HSK 2 ---
    {"id": "S09", "level": "HSK 2", "hanzi": "我每天早上六点起床。",
     "py": "wǒ měi tiān zǎo shang liù diǎn qǐ chuáng", "indo": "Setiap pagi saya bangun jam enam."},
    {"id": "S10", "level": "HSK 2", "hanzi": "这件衣服太贵了。",
     "py": "zhè jiàn yī fu tài guì le", "indo": "Baju ini terlalu mahal."},
    {"id": "S11", "level": "HSK 2", "hanzi": "我们一起去吃饭吧。",
     "py": "wǒ men yì qǐ qù chī fàn ba", "indo": "Ayo kita makan bersama."},
    # --- HSK 3 ---
    {"id": "S12", "level": "HSK 3", "hanzi": "我正在学习汉语，觉得发音有点难。",
     "py": "wǒ zhèng zài xué xí Hàn yǔ jué de fā yīn yǒu diǎn nán",
     "indo": "Saya sedang belajar bahasa Mandarin, pelafalannya terasa agak sulit."},
    {"id": "S13", "level": "HSK 3", "hanzi": "如果明天不下雨，我们就去公园。",
     "py": "rú guǒ míng tiān bú xià yǔ wǒ men jiù qù gōng yuán",
     "indo": "Kalau besok tidak hujan, kita pergi ke taman."},
]

_HANZI = re.compile(r"[一-鿿]")

for _s in SENTENCES:
    _s["chars"] = _HANZI.findall(_s["hanzi"])
    _s["syllables"] = _s["py"].split()
    _s["pinyin"] = _s["py"]
    if len(_s["chars"]) != len(_s["syllables"]):
        raise ValueError(f"{_s['id']}: {len(_s['chars'])} characters but "
                         f"{len(_s['syllables'])} pinyin syllables")


def by_label():
    """Dropdown label -> sentence dict."""
    return {f"{s['id']}  {s['level']}  {s['hanzi']}": s for s in SENTENCES}