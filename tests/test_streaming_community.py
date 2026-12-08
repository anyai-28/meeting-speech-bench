import numpy as np

from bench.streaming import RATE
from bench.streaming_community import buffered_diarization


def test_buffered_diarization_links_embeddings_only_after_each_segment_is_final():
    wave = np.zeros(7 * RATE, np.float32)
    wave[:RATE] = 0.02
    wave[3 * RATE:4 * RATE] = 0.03
    clock = [0.0]
    calls = []

    def wait(seconds):
        clock[0] += seconds

    def infer(window):
        calls.append(clock[0])
        clock[0] += 0.25
        label = f"local_{len(calls)}"
        return {"segments": [(label, 0.0, 1.0)], "exclusive": [(label, 0.0, 1.0)]}

    def embed(window):
        return np.array([0.9, 0.1]) if window[0] < 0.025 else np.array([0.8, 0.2])

    result = buffered_diarization(wave, infer, embed, clock=lambda: clock[0], wait=wait)
    assert calls == [2.2, 5.2]
    assert [event["start"] for event in result["events"]] == [0, 3]
    assert [event["speaker"] for event in result["events"]] == ["speaker_0", "speaker_0"]
    assert [event["released_s"] for event in result["events"]] == [2.45, 5.45]


def test_simultaneous_local_speakers_never_share_a_global_label():
    wave = np.full(2 * RATE, 0.02, np.float32)
    clock = [0.0]
    labels = [("a", 0.0, 1.5), ("b", 0.5, 2.0)]
    result = buffered_diarization(
        wave, lambda window: {"segments": labels, "exclusive": [("a", 0, 1), ("b", 1, 2)]},
        lambda window: np.array([0.9, 0.1]), clock=lambda: clock[0],
        wait=lambda _: None,
    )
    assert [event["speaker"] for event in result["events"]] == ["speaker_0", "speaker_1"]
