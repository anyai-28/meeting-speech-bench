import numpy as np
import pytest

from bench.meeting import arrange, attribute_words, room_mix


def test_arrange_uses_speech_bounds_and_preserves_overlap():
    rate = 1000
    first = np.r_[np.zeros(100), np.full(400, 0.3), np.zeros(200)]
    second = np.r_[np.zeros(50), np.full(200, 0.3), np.zeros(30)]
    third = np.r_[np.zeros(40), np.full(100, 0.3), np.zeros(30)]

    tracks, reference = arrange(
        [("a", "最初", 0.2, first), ("b", "はい", -0.15, second),
         ("a", "続き", 0.2, third)], rate,
    )

    intervals = [(row["start"], row["end"]) for row in reference]
    assert np.asarray(intervals) == pytest.approx(np.array([
        [0.2, 0.6], [0.45, 0.65], [0.85, 0.95],
    ]))
    assert [row["text"] for row in reference] == ["最初", "はい", "続き"]
    assert tracks["a"][450] == pytest.approx(0.3)
    assert tracks["b"][450] == pytest.approx(0.3)
    assert np.count_nonzero(tracks["a"]) == 500


def test_arrange_rejects_a_silent_turn():
    with pytest.raises(ValueError, match="無音"):
        arrange([("a", "発話", 0.2, np.zeros(300))], 1000)


def test_room_mix_preserves_all_six_speakers_at_distinct_times():
    rate = 16_000
    stems = {}
    for index, speaker in enumerate("abcdef"):
        wave = np.zeros(6 * rate, dtype=np.float32)
        wave[rate * index + rate // 4] = 1
        stems[speaker] = wave

    result = room_mix(stems, rate, snr_db=80)
    assert result.shape == (6 * rate,)
    for second in range(6):
        start = rate * second + rate // 4
        assert np.max(np.abs(result[start:start + rate // 8])) > 0.001


def test_attribute_words_uses_overlap_and_keeps_unassigned_text():
    words = [
        {"word": "窓", "start": 0.0, "end": 1.2},
        {"word": "を", "start": 1.2, "end": 1.2},
        {"word": "開ける", "start": 5.0, "end": 5.2},
    ]
    segments = [("a", 0.0, 0.5), ("b", 0.5, 2.0)]

    assert attribute_words(words, segments) == [
        {"speaker": "b", "text": "窓", "start": 0.0, "end": 1.2},
        {"speaker": "b", "text": "を", "start": 1.2, "end": 1.2},
        {"speaker": "UNASSIGNED", "text": "開ける", "start": 5.0, "end": 5.2},
    ]
