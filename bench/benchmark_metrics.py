"""数詞をそろえたCERと、認識用の分割および文字時刻を定義する。"""

import re
import unicodedata
from difflib import SequenceMatcher

import numpy as np

from bench.textnorm import normalize

KANJI_DIGITS = {c: str(i) for i, c in enumerate("〇一二三四五六七八九")}
KANJI_DIGITS["零"] = "0"
SMALL = {"十": 10, "百": 100, "千": 1000}
LARGE = {"万": 10_000, "億": 100_000_000, "兆": 1_000_000_000_000}
DIGITS = "0-9〇零一二三四五六七八九"
INTEGER = f"[{DIGITS}十百千万億兆,]+"
QUANTITY = re.compile(
    rf"(?P<integer>{INTEGER})(?:(?:\.|点)(?P<fraction>[{DIGITS}]+))?"
    r"\s*(?P<unit>パーセント|%|年|月|日|時間|時|分|秒|円|人|枚|個|台|本|件|度|割|回|段|つ|部|点)"
)


def digits(text):
    return "".join(KANJI_DIGITS.get(c, c) for c in text.replace(",", ""))


def parse_integer(text):
    total = section = 0
    current = ""
    for char in digits(text):
        if char.isdecimal():
            current += char
        elif char in SMALL:
            section += int(current or "1") * SMALL[char]
            current = ""
        else:
            section += int(current or "0")
            total += (section or 1) * LARGE[char]
            section, current = 0, ""
    return total + section + int(current or "0")


def normalize_numbers(text):
    def convert(match):
        integer, fraction, unit = match.groups()
        if not integer.strip(","):
            return match[0]
        fraction_part = "." + digits(fraction) if fraction else ""
        return str(parse_integer(integer)) + fraction_part + ("パーセント" if unit == "%" else unit)

    return normalize(QUANTITY.sub(convert, unicodedata.normalize("NFKC", text)))


def audio_chunks(audio, rate, target_seconds=25):
    """目標秒数±1秒で短時間の音量が最小の点を探し、重複なしで切る。"""
    radius = max(1, round(0.02 * rate))
    chunks = []
    start = 0
    while len(audio) - start > (target_seconds + 1) * rate:
        center = start + target_seconds * rate
        candidates = range(center - rate, center + rate + 1, radius)
        end = min(candidates, key=lambda x: (
            float(np.square(audio[x - radius:x + radius]).sum()), abs(x - center),
        ))
        chunks.append((start, end))
        start = end
    if start < len(audio):
        chunks.append((start, len(audio)))
    return chunks


def allocated_words(text, whisper_words, duration):
    """Whisperの語時刻を文字列の一致箇所に移し、不一致箇所の時刻を内挿する。"""
    reference = []
    anchors = []
    for word in whisper_words:
        chars = normalize(word["word"])
        if chars:
            boundaries = np.linspace(word["start"], word["end"], len(chars) + 1)
            reference.extend(chars)
            anchors.extend(zip(boundaries[:-1], boundaries[1:]))

    chars = normalize(text)
    matcher = SequenceMatcher(a="".join(reference), b=chars, autojunk=False)
    matches = {
        j + offset: anchors[i + offset]
        for i, j, length in matcher.get_matching_blocks()
        for offset in range(length)
    }
    timed = []
    previous_end = 0.0
    start_index = 0
    for next_index, (start, end) in [*matches.items(), (len(chars), (duration, duration))]:
        limits = np.linspace(previous_end, max(previous_end, start), next_index - start_index + 1)
        for i, (left, right) in enumerate(zip(limits[:-1], limits[1:]), start_index):
            timed.append({"word": chars[i], "start": float(left), "end": float(right)})
        if next_index < len(chars):
            left = max(previous_end, start)
            right = min(duration, max(left, end))
            timed.append({"word": chars[next_index], "start": float(left), "end": float(right)})
            previous_end = right
            start_index = next_index + 1
    return timed
