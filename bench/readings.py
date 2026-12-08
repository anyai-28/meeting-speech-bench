"""2本のASRを照合し、発音確認と再生成の候補を出す。"""

import argparse
import json
import re
from difflib import SequenceMatcher
from pathlib import Path

from bench.benchmark_metrics import normalize_numbers
from bench.corpus import MEETINGS, PRIMARY, SECONDARY, includes, load_turns
from bench.metrics import _edit_distance

ASR = ("whisper", "kotoba")
NAMES = (
    "青葉ノート", "白い手帳", "中央会館", "白川",
    "春の展示会", "市民ホール", "散歩マップ", "北の丘", "川の橋", "中央広場",
    "青葉倉庫", "木の工房", "北川", "まちの配達便", "南の広場", "まちのラジオ",
    "駅前図書室", "桜公園", "北の広場",
    "羽砂展示会", "汀葉館", "風綴り", "風緒丘", "鳴汐橋", "柊澄広場",
    "雲帆倉庫", "綴波工房", "朝岬", "灯砂便", "鳴砂庭", "織汀ラジオ",
)
NUMBER = re.compile(
    r"\d+(?:\.\d+)?(?:パーセント|週間|種類|時間|時半|[年月日時分秒円人枚個台本件度割回段つ部点冊組])?"
)


def spans_in_name(reference, edits):
    names = [match.span() for name in NAMES for match in re.finditer(re.escape(name), reference)]
    return bool(edits) and all(any(left <= i <= j <= right for left, right in names) for i, j in edits)


def changed_terms(matches, edits):
    return list(dict.fromkeys(
        match[0] for match in matches
        if any(i < match.end() and j > match.start() for i, j in edits)
    ))


def check_turn(text, transcripts):
    reference = normalize_numbers(text)
    predictions = [normalize_numbers(value) for value in transcripts]
    errors = [_edit_distance(reference, value) for value in predictions]
    rates = [e / len(reference) for e in errors]
    changes = [
        [(i, j) for kind, i, j, _, _ in SequenceMatcher(
            a=reference, b=value, autojunk=False,
        ).get_opcodes() if kind != "equal"]
        for value in predictions
    ]
    name_only = all(not edits or spans_in_name(reference, edits) for edits in changes) and any(changes)
    return {
        "text": text, "hypotheses": dict(zip(ASR, transcripts, strict=True)), "cer_numeric": rates,
        "both_large": min(rates) >= 0.25, "name_only": bool(name_only),
        "entity_mismatches": {
            model: {
                "names": changed_terms(
                    re.finditer("|".join(map(re.escape, NAMES)), reference), edits,
                ),
                "numbers": changed_terms(NUMBER.finditer(reference), edits),
            }
            for model, edits in zip(ASR, changes, strict=True)
        },
    }


def inspect(root, engine, selections):
    results = []
    base = root / "runs" / engine / "readings"
    plan = root / f"{engine}-plan.json"
    inputs = {name: text for name, _, text in json.loads(plan.read_text())["jobs"]} if plan.is_file() else {}
    for meeting in MEETINGS:
        if selections and meeting.id not in selections:
            continue
        if not includes(meeting, engine):
            continue
        for turn in load_turns(meeting):
            paths = [base / model / meeting.id / f"{turn.id}.json" for model in ASR]
            if all(path.is_file() for path in paths):
                results.append({"id": turn.id, "reading": inputs.get(turn.id, turn.reading), **check_turn(
                    turn.text, [json.loads(p.read_text())["text"] for p in paths],
                )})
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("engine", choices=[PRIMARY, SECONDARY])
    parser.add_argument("meeting", nargs="*")
    args = parser.parse_args()
    print(json.dumps(inspect(args.root, args.engine, args.meeting), ensure_ascii=False, indent=2))
