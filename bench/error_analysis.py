"""第3版の保存済み文字起こしを発話単位に整列する。"""

import argparse
from bisect import bisect_right
from itertools import accumulate, groupby
import json
from pathlib import Path
import re
import unicodedata

from bench.benchmark_metrics import QUANTITY, normalize_numbers
from bench.metrics import _edit_distance
from bench.textnorm import normalize, strip_whisper_markers

MODELS = {
    "cohere": "Cohere 2（2B）", "cohere-nano": "Cohere 2 Nano", "whisper-coreml": "WhisperKit",
    "whisper": "Whisper（MLX）", "apple-speech": "Apple標準",
}
CONDITIONS = {"clean": "雑音なし", "room": "会議室", "online": "オンライン"}
TYPES = {"short": "相づち・短い返事", "number": "数詞を含む", "name": "固有名詞を含む",
         "filler": "フィラー・言い直し", "overlap": "別話者との重なり", "normal": "通常"}
NAMES = ("青葉文具室", "青葉ノート", "白い手帳", "北川", "白川", "中央会館")
FILLER = re.compile(r"えっと|ええと|(?:^|[。！？、])(?:ああ|あ|うーん|うん|ええ|いや|いえ|あの|その)(?=[、。])|"
                    r"じゃなくて|ではなく、|正確には|というより")
ANNOTATIONS = Path(__file__).resolve().parents[1] / "corpus/v3"


def categories(turns, index):
    turn = turns[index]
    text = turn["text"]
    tags = []
    if len(normalize(text)) <= 10:
        tags.append("short")
    if re.search(r"[0-9]", unicodedata.normalize("NFKC", text)) or QUANTITY.search(text):
        tags.append("number")
    if any(name in text for name in NAMES):
        tags.append("name")
    if FILLER.search(text):
        tags.append("filler")
    if any(other["speaker"] != turn["speaker"] and
           max(turn["start"], other["start"]) < min(turn["end"], other["end"]) for other in turns):
        tags.append("overlap")
    return tuple(tags or ["normal"])


def edit_path(reference, hypothesis):
    """最短の編集列。距離が同じときは対角、削除、挿入の順に選ぶ。"""
    equal, substitute, delete, insert = range(4)
    width = len(hypothesis) + 1
    choices = [bytearray([insert]) * width]
    previous = list(range(width))
    for i, ref_char in enumerate(reference, 1):
        current = [i] + [0] * (width - 1)
        steps = bytearray(width)
        steps[0] = delete
        for j, hyp_char in enumerate(hypothesis, 1):
            if ref_char == hyp_char:
                current[j] = previous[j - 1]
                continue
            cost = previous[j - 1] + 1
            step = substitute
            if previous[j] + 1 < cost:
                cost, step = previous[j] + 1, delete
            if current[j - 1] + 1 < cost:
                cost, step = current[j - 1] + 1, insert
            current[j], steps[j] = cost, step
        previous = current
        choices.append(steps)

    i, j = len(reference), len(hypothesis)
    steps = []
    while i or j:
        step = choices[i][j]
        steps.append("=SDI"[step])
        i -= step != insert
        j -= step != delete
    return steps[::-1]


def raw_positions(text, normalized):
    folded = unicodedata.normalize("NFKC", text).lower()
    positions = []
    index = 0
    for char in normalized:
        index = folded.index(char, index)
        positions.append(index)
        index += 1
    return folded, positions


def align_turns(references, hypothesis):
    normalized = [normalize(text) for text in references]
    ends = list(accumulate(map(len, normalized)))
    flat, predicted = "".join(normalized), normalize(hypothesis)
    raw, positions = raw_positions(hypothesis, predicted)
    cuts = [0, *positions[1:], len(raw)]
    cursor = 0
    groups = [[] for _ in references]
    start, end = 0, 0
    for op in edit_path(flat, predicted):
        slot = min(bisect_right(ends, start), len(references) - 1)
        groups[slot].append((op, start, end))
        start += op != "I"
        end += op != "D"

    rows = []
    for reference, group in zip(normalized, groups, strict=True):
        counts = {"D": 0, "I": 0, "S": 0}
        edits, insertions = [], []
        begin = cursor
        for is_match, steps in groupby(group, key=lambda item: item[0] == "="):
            before, after = [], []
            for op, i, j in steps:
                if op != "I":
                    before.append(flat[i])
                if op != "D":
                    after.append(predicted[j])
                    cursor += 1
                if not is_match:
                    counts[op] += 1
            if not is_match:
                edits.append(["".join(before), "".join(after)])
        for op, steps in groupby(group, key=lambda item: item[0]):
            if op == "I":
                indices = [j for _, _, j in steps]
                insertions.append(raw[cuts[indices[0]]:cuts[indices[-1] + 1]])
        rows.append({"characters": len(reference), "operations": counts, "edits": edits, "insertions": insertions,
                     "hypothesis": raw[cuts[begin]:cuts[cursor]].strip()})
    return rows


def notation_counts(reference, hypothesis, variants):
    ref, hyp = normalize_numbers(reference), normalize_numbers(hypothesis)
    numeric = _edit_distance(ref, hyp)
    if numeric == 0 or not variants:
        return {"numeric": numeric, "spelling": numeric}
    pattern = re.compile("|".join(re.escape(term) for term in sorted(variants, key=len, reverse=True)))
    convert = lambda text: pattern.sub(lambda match: variants[match[0]], text)
    spelling = _edit_distance(convert(ref), convert(hyp))
    return {"numeric": numeric, "spelling": spelling}


def review_rows(rows, variants, review):
    keyed = {(row["model"], row["turn"], row["condition"]): row for row in rows}
    examples, inventions = {}, {}
    for model, entries in review["examples"].items():
        for turn, condition, reference, hypothesis in entries:
            key = model, turn, condition
            row = keyed[key]
            assert normalize(reference) in normalize(row["text"]), key
            if hypothesis:
                assert normalize(hypothesis) in normalize(row["hypothesis"]), key
            else:
                assert normalize(row["hypothesis"]) == "", key
            examples[key] = {"reference": reference, "hypothesis": hypothesis}
    for model, entries in review["inventions"].items():
        for turn, condition, phrase in entries:
            key = model, turn, condition
            row = keyed[key]
            spoken = [r for r in rows if r["model"] == model and r["condition"] == condition
                      and r["turn"].rsplit("-", 1)[0] == turn.rsplit("-", 1)[0]]
            normalized_phrase = normalize(phrase)
            assert normalized_phrase in normalize(row["hypothesis"]), key
            assert sum(normalize(r["hypothesis"]).count(normalized_phrase) for r in spoken) > sum(
                normalize(r["text"]).count(normalized_phrase) for r in spoken
            ), key
            assert any(len(normalize(span)) >= 5 for span in row["insertions"]), key
            inventions[key] = phrase

    result = []
    replacements = [(normalize(a), normalize(b)) for a, b in review.get("meaning_replacements", ())]
    for key, row in keyed.items():
        reference, hypothesis = row["text"], row["hypothesis"]
        ref, hyp = normalize(reference), normalize(hypothesis)
        errors = sum(row["operations"].values())
        assert errors == _edit_distance(ref, hyp), key
        scores = notation_counts(reference, hypothesis, variants)
        clean_surface = lambda text: "".join(unicodedata.normalize("NFKC", text).lower().split())
        punct_only = not errors and clean_surface(reference) != clean_surface(hypothesis)
        patterns = review["meaning_patterns"].get(row["turn"], ())
        content = (key in examples or key in inventions or not hyp or (len(ref) > 10 and len(hyp) <= 2)
                   or any(normalize(term) in hyp and normalize(term) not in ref for term in patterns)
                   or any(before in ref and after not in ref and after in hyp for before, after in replacements))
        if not errors:
            classification = "correct"
        elif scores["spelling"] == 0:
            classification = "notation"
        elif content:
            classification = "meaning"
        else:
            classification = "uncertain"
        result.append({**row, **scores, "punct_only": punct_only, "errors": errors,
                       "classification": classification, "invention": inventions.get(key),
                       "example": examples.get(key)})
    return {"rows": result}


def load_rows(root):
    paths = root / "meetings/voxcpm"
    for meeting in sorted(paths.iterdir()):
        if not (meeting / "metadata.json").is_file():
            continue
        turns = json.loads((meeting / "reference.json").read_text())
        group = json.loads((meeting / "metadata.json").read_text())["group"]
        types = [categories(turns, i) for i in range(len(turns))]
        for condition in CONDITIONS:
            for model in MODELS:
                bucket = "stack-runs" if model in ("whisper-coreml", "apple-speech") else "runs/voxcpm/meetings"
                record = json.loads((root / bucket / model / meeting.name / f"{condition}.json").read_text())
                text = strip_whisper_markers(record["text"]) if model == "whisper-coreml" else record["text"]
                aligned = align_turns([turn["text"] for turn in turns], text)
                for i, (turn, row, tags) in enumerate(zip(turns, aligned, types, strict=True)):
                    yield {**turn, **row, "turn": f"{meeting.name}-{i:02d}", "condition": condition,
                           "model": model, "group": group, "types": tags}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--figures", type=Path)
    args = parser.parse_args()
    variants = json.loads((ANNOTATIONS / "error-analysis-variants.json").read_text())
    review = json.loads((ANNOTATIONS / "error-analysis-review.json").read_text())
    data = review_rows(list(load_rows(args.root)), variants, review)
    args.out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    if args.figures:
        from bench.error_analysis_figures import figures

        figures(data["rows"], args.figures)
