from types import SimpleNamespace

import numpy as np

from bench import reference_voices
from bench.corpus import Turn


def test_utterance_voice_check_uses_first_long_unoverlapped_turn(tmp_path, monkeypatch):
    meeting = SimpleNamespace(id="meeting", group="similar")
    turns = [
        Turn("a-short", "a", "はい", "はい", 0, False),
        Turn("a-overlap", "a", "前" * 35, "まえ", -1, False),
        Turn("a-check", "a", "中" * 35, "なか", 0, False),
        Turn("a-later", "a", "後" * 36, "あと", 0, False),
        Turn("b-check", "b", "今" * 35, "いま", 0, False),
    ]
    vectors = {
        "ref-a": [1, 0], "ref-b": [0, 1], "ref-c": [0.6, 0.8],
        "a-check": [0.9, 0], "b-check": [0, 1],
    }
    for name in ("a", "b", "c"):
        (tmp_path / f"ref-{name}.wav").touch()
    monkeypatch.setattr(reference_voices, "MEETINGS", [meeting])
    monkeypatch.setattr(reference_voices, "load_turns", lambda meeting: turns)
    monkeypatch.setattr(reference_voices, "load_embedder", lambda: object())
    monkeypatch.setattr(reference_voices, "read_vector", lambda wav, embed_wave: np.array(vectors[wav.stem]), raising=False)

    rows = reference_voices.measure_utterances(tmp_path, reference_voices.PRIMARY)

    assert [(r["speaker"], r["id"], r["same"], r["other_voice"]) for r in rows] == [
        ("a", "a-check", 0.9, "c"), ("b", "b-check", 1, "c"),
    ]
    np.testing.assert_allclose([row["closest_other"] for row in rows], [0.54, 0.8])
