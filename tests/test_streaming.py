import json

import numpy as np
import pytest

from bench.streaming import RATE, buffered_asr, stable_events, transcript_metrics, voiced_slice
from bench.streaming_nemo import activity_segments


def test_voiced_slice_keeps_half_second_tail_and_rejects_short_speech():
    wave = np.zeros(2 * RATE, np.float32)
    wave[RATE // 2:RATE] = 0.01
    assert voiced_slice(wave) == (RATE // 2, 3 * RATE // 2)
    wave[RATE * 8 // 10:] = 0
    assert voiced_slice(wave) is None


def test_buffered_asr_waits_for_audio_and_keeps_compute_in_final_latency():
    current = [0.0]

    def infer(wave):
        current[0] += 0.25
        return {"text": "はい"}

    def sleep(seconds):
        current[0] += max(seconds, 0)

    wave = np.zeros(3 * RATE, np.float32)
    wave[:RATE] = 0.02
    result = buffered_asr(wave, infer, clock=lambda: current[0], wait=sleep)
    event = result["events"][0]
    assert event["final"]
    assert event["audio_end_s"] == pytest.approx(2.2)
    assert event["display_s"] == pytest.approx(2.45)
    assert result["processing_s"] == pytest.approx(0.25)
    metrics = transcript_metrics([{"start": 0, "end": 1, "speaker": "a", "text": "はい。"}], result["events"])
    assert metrics["error"]["errors"] == 0
    assert metrics["delays_s"] == pytest.approx([1.45])


def test_buffered_asr_refreshes_each_three_seconds_and_splits_at_29_seconds():
    current = [0.0]

    def wait(seconds):
        current[0] += seconds

    result = buffered_asr(
        np.full(31 * RATE, 0.02, np.float32), lambda wave: {"text": ""},
        clock=lambda: current[0], wait=wait,
    )
    assert [event["audio_end_s"] for event in result["events"] if not event["final"]] == list(range(3, 29, 3))
    assert [event["audio_end_s"] for event in result["events"] if event["final"]] == [29, 31]
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_partial_revisions_and_unmatched_end_are_counted_separately():
    events = [
        {"segment": 0, "final": False, "text": "はい", "display_s": 3},
        {"segment": 0, "final": False, "text": "はあ", "display_s": 6},
        {"segment": 0, "final": True, "text": "はあ、ええ", "display_s": 8},
    ]
    metrics = transcript_metrics([{"start": 0, "end": 7, "speaker": "d", "text": "はあ、はい"}], events)
    assert metrics["rewrites"] == 1
    assert metrics["partial_transitions"] == 2
    assert metrics["delays_s"] == []


def test_native_text_commits_only_the_finally_stable_prefix():
    partials = [
        {"text": "そう", "display_s": 1.5},
        {"text": "はい", "display_s": 2},
        {"text": "はいいいえ", "display_s": 3},
    ]
    events = stable_events(partials)
    assert [(event["text"], event["display_s"]) for event in events] == [("はい", 2), ("いいえ", 3)]


def test_streaming_diarization_keeps_overlap_and_uses_release_timestamp():
    probabilities = np.array([[0.8, 0.1], [0.7, 0.9], [0.1, 0.8], [0.1, 0.1]])
    events = activity_segments(probabilities, [0.12, 0.24, 0.38, 0.47], 0.1, 0.4, 0.5)
    assert [event["speaker"] for event in events] == ["speaker_0", "speaker_1"]
    assert [event["end"] for event in events] == pytest.approx([0.2, 0.3])
    assert [event["released_s"] for event in events] == [0.38, 0.47]
