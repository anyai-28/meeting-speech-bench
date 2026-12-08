"""本計測の台本、声の組、音条件を定義する。"""

import argparse
import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from bench.voices import CAPTIONS

V3 = os.getenv("BENCH_CORPUS") == "v3"
ROOT = Path(__file__).resolve().parents[1] / "corpus"
if V3:
    ROOT /= "v3"
PRIMARY, SECONDARY = ("voxcpm", "qwen") if V3 else ("qwen", "irodori")
VOICES = {
    **CAPTIONS,
    "e": "日本語の話者。60代の女性。低いアルトで息が多く、ゆっくりと穏やかに話す。",
    "f": "日本語の話者。10代後半の女性。高い音域で明るく、歯切れよく短く区切って話す。",
    "g": "日本語の話者。70代の男性。中音域の丸い声で、語尾まで響きを保ち、音を丁寧に伸ばす。",
}


@dataclass(frozen=True)
class Meeting:
    id: str
    label: str
    people: int
    group: str
    overlap: float
    snr_db: int
    comparison: bool = False
    turn_gap: float = 0.75

    @property
    def irodori(self):
        return self.comparison and not V3


V2_MEETINGS = (
    Meeting("01-progress", "進捗確認", 3, "distinct", 0.55, 18, True),
    Meeting("02-planning", "企画相談", 3, "similar", 1.15, 12),
    Meeting("03-incident", "トラブル対応", 3, "distinct", 1.15, 15),
    Meeting("04-hiring", "採用面談の振り返り", 4, "similar", 1.05, 18, True, turn_gap=1.45),
    Meeting("05-budget", "予算の見直し", 4, "distinct", 0.50, 12),
    Meeting("06-handover", "当番の引き継ぎ", 4, "similar", 0.50, 15, turn_gap=1.55),
    Meeting("07-library", "図書室の棚替え", 5, "distinct", 0.55, 18),
    Meeting("08-workshop", "工作教室の受付", 5, "similar", 1.15, 12),
    Meeting("09-park", "公園の清掃計画", 6, "distinct", 0.55, 15),
    Meeting("10-bicycle", "自転車講習の連絡", 6, "similar", 1.15, 18),
)
V3_MEETINGS = (
    Meeting("01-progress", "週次の進捗定例", 3, "distinct", .55, 18, True),
    Meeting("02-retro", "障害の振り返り", 3, "similar", 1.15, 12),
    Meeting("03-review", "評価面談の打ち合わせ", 3, "distinct", 1.15, 15),
    Meeting("04-proposal", "顧客提案の作戦会議", 4, "similar", 1.05, 18, True, turn_gap=1.45),
    Meeting("05-budget", "予算の見直し", 4, "distinct", .50, 12),
    Meeting("06-hiring", "採用面接後のすり合わせ", 4, "similar", .50, 15, turn_gap=1.55),
    Meeting("07-spec", "新機能の仕様レビュー", 5, "distinct", .55, 18),
    Meeting("08-sales", "四半期の営業会議", 5, "similar", 1.15, 12),
    Meeting("09-kickoff", "プロジェクトのキックオフ", 6, "distinct", .55, 15),
    Meeting("10-board", "経営会議の事前すり合わせ", 6, "similar", 1.15, 18),
)
MEETINGS = V3_MEETINGS if V3 else V2_MEETINGS


def includes(meeting, engine):
    return engine == PRIMARY or (engine == SECONDARY and meeting.comparison)


@dataclass(frozen=True)
class Turn:
    id: str
    speaker: str
    text: str
    reading: str
    gap: float
    pause: bool


def load_turns(meeting):
    turns = []
    pause = False
    for line in (ROOT / f"{meeting.id}.txt").read_text().splitlines():
        if line == "休止":
            pause = True
            continue
        surface, reading = line.split("\t")
        speaker, text = surface.split(maxsplit=1)
        gap = 12 if pause else -meeting.overlap if speaker.endswith("!") else meeting.turn_gap
        if not turns:
            gap = 1.5
        if not reading.strip():
            raise ValueError(f"読み入力が空です: {meeting.id}-{len(turns):02}")
        turns.append(Turn(f"{meeting.id}-{len(turns):02}", speaker.rstrip("!"), text, reading, gap, pause))
        pause = False
    return turns


def overlap_seconds(rows):
    changes = sorted(
        (row[boundary], step, row["speaker"])
        for row in rows for boundary, step in (("start", 1), ("end", -1))
    )
    active = Counter()
    last = total = 0.0
    for time, step, speaker in changes:
        if sum(count > 0 for count in active.values()) >= 2:
            total += time - last
        active[speaker] += step
        last = time
    return total


def synthesis_plan(engine):
    meetings = [item for item in MEETINGS if includes(item, engine)]
    jobs = [(t.id, t.speaker, t.reading) for m in meetings for t in load_turns(m)]
    speakers = {speaker for _, speaker, _ in jobs}
    captions = {s: VOICES[s] for s in VOICES if s in speakers}
    plan = {"captions": captions, "jobs": jobs}
    if engine == "qwen":
        # 近い声の組は同じ指示から別のシードで生成し、参照の埋め込みで確認した。
        captions["b"] = captions["a"]
        plan["design_seeds"] = {"b": 620, "f": 860, "g": 861}
    if engine == "voxcpm":
        voices = json.loads((ROOT / "voices.json").read_text())
        plan["captions"] = {speaker: setup["caption"] for speaker, setup in voices.items() if speaker in speakers}
        plan["design_seeds"] = {speaker: setup["seed"] for speaker, setup in voices.items() if speaker in speakers}
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=[PRIMARY, SECONDARY])
    args = parser.parse_args()
    print(json.dumps(synthesis_plan(args.engine), ensure_ascii=False, indent=2))
