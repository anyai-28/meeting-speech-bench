import json
from types import SimpleNamespace

from bench.readings import ASR, check_turn, inspect


def test_repeated_fictional_names_are_all_checked():
    result = check_turn(
        "風緒丘に行きました。風緒丘の木です。", ["風尾丘に行きました。風尾丘の木です。"] * 2,
    )
    assert result["name_only"]


def test_lists_name_and_number_differences_per_asr():
    result = check_turn(
        "青葉倉庫に2枚と3枚あります。",
        ["青葉倉庫に二枚と四枚あります。", "青葉の倉庫に二枚と三枚あります。"],
    )
    assert result["entity_mismatches"] == {
        "whisper": {"names": [], "numbers": ["3枚"]},
        "kotoba": {"names": ["青葉倉庫"], "numbers": []},
    }


def test_reading_review_records_the_input_used_by_the_synthesis_engine(tmp_path, monkeypatch):
    turn = SimpleNamespace(id="01-progress-00", text="午前8時です。", reading="午前はちじです。")
    monkeypatch.setattr("bench.readings.load_turns", lambda _: [turn])
    for model in ASR:
        run = tmp_path / "runs" / "irodori" / "readings" / model / "01-progress" / f"{turn.id}.json"
        run.parent.mkdir(parents=True)
        run.write_text(json.dumps({"text": turn.text}))
    (tmp_path / "irodori-plan.json").write_text(json.dumps({
        "jobs": [[turn.id, "a", "ごぜん、はちじです。"]],
    }))

    review, = inspect(tmp_path, "irodori", ["01-progress"])

    assert review["reading"] == "ごぜん、はちじです。"
    assert review["text"] == "午前8時です。"
