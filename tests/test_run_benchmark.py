import json
from types import SimpleNamespace

from bench.run_benchmark import cases, chunk_seconds, nemotron_count


def test_reazon_uses_same_chunks_for_both_meeting_synthesizers():
    assert chunk_seconds("reazon", "meetings", "qwen") == 8
    assert chunk_seconds("reazon", "meetings", "irodori") == 8
    assert chunk_seconds("reazon", "fleurs", "qwen") is None
    assert chunk_seconds("reazon", "pauses", "qwen") is None


def test_existing_chunk_settings_still_apply_to_meetings_only():
    assert chunk_seconds("kotoba", "meetings", "irodori") == 15
    assert chunk_seconds("parakeet", "meetings", "qwen") == 25
    assert chunk_seconds("parakeet", "readings", "qwen") is None
    assert chunk_seconds("whisper", "meetings", "qwen") is None


def test_sortformer_excludes_meetings_with_more_than_four_speakers(tmp_path):
    args = SimpleNamespace(root=tmp_path, model="sortformer", mode="meetings", engine="qwen",
                           meeting=["07-library"], only=None, paired=False, oracle=False)
    assert list(cases(args)) == []


def test_hybrid_uses_unique_predicted_speakers_and_source_time(tmp_path):
    result = tmp_path / "runs/qwen/meetings/nemotron-diar/07-library/clean.json"
    result.parent.mkdir(parents=True)
    result.write_text(json.dumps({"segments": [["a", 0, 1], ["a", 1, 2], ["b", 1, 3]], "processing_s": 1.25}))
    assert nemotron_count(tmp_path, "qwen", result.name, result.parent.name) == (2, 1.25)
