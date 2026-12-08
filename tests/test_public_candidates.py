import json

from bench.benchmark_tables import ASR, DIARIZATION
from bench.evaluate import NEMOTRON_ASR
from bench.practical import read_load
from bench.streaming_tables import collect


def test_public_asr_has_twelve_candidates():
    assert set(ASR) == {
        "whisper", "kotoba", "qwen06", "qwen17", "parakeet", "reazon", "nemotron-asr",
        "apple-speech", "whisper-coreml", "parakeet-coreml", "cohere", "cohere-nano",
    }
    assert NEMOTRON_ASR == ("nemotron-asr",)


def test_old_raw_model_records_are_not_exported(tmp_path):
    load = tmp_path / "serial-load"
    load.mkdir()
    for model in (*ASR, *DIARIZATION, "community-oracle", "community-hybrid"):
        (load / f"{model}.json").write_text("{}")
    (load / "retired-model.json").write_text("{}")
    assert set(read_load(load)) == {*ASR, *DIARIZATION, "community-oracle", "community-hybrid"}

    stream = tmp_path / "streaming" / "01-progress" / "clean"
    stream.mkdir(parents=True)
    (stream / "retired-model-buffered.json").write_text(json.dumps({"model": "retired-model"}))
    assert collect(stream.parents[1]) == {"rows": [], "pairs": []}
