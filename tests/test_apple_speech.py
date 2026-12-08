from bench.apple_speech import streaming_events


def test_apple_streaming_preserves_display_timestamp_and_separates_final_segments():
    events = [
        {"start": 0.1, "end": 1.0, "text": "はい", "display_s": 1.2, "final": False},
        {"start": 0.1, "end": 1.3, "text": "はい、", "display_s": 1.6, "final": True},
        {"start": 1.5, "end": 2.0, "text": "次です", "display_s": 2.2, "final": False},
        {"start": 1.5, "end": 2.4, "text": "では次です", "display_s": 2.7, "final": True},
    ]
    assert [(e["segment"], e["display_s"], e["final"]) for e in streaming_events(events)] == [
        (0, 1.2, False), (0, 1.6, True), (1, 2.2, False), (1, 2.7, True),
    ]
