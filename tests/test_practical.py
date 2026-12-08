import pytest
from matplotlib.figure import Figure

from bench.practical import figure, limits, streamed


def test_practical_limits_use_runtime_headroom_cpu_and_available_memory():
    measured = {
        "worst_rtf": 0.70, "cpu_avg_percent": 15, "cpu_peak_percent": 35,
        "median": 3, "p90": 5, "memory_gib": 3, "coverage": 0.75,
    }
    assert limits(measured) == {
        "rtf": True, "cpu": True, "latency": True, "8GiB": False, "16GiB": True,
    }


def test_missing_or_unrepresentative_values_cannot_pass_a_practical_limit():
    measured = {
        "worst_rtf": None, "cpu_avg_percent": 10, "cpu_peak_percent": None,
        "median": 2, "p90": 4, "memory_gib": None, "coverage": 0.25,
    }
    assert limits(measured) == {
        "rtf": None, "cpu": None, "latency": None, "8GiB": None, "16GiB": None,
    }


def test_streaming_cpu_is_weighted_by_observation_span_and_gpu_by_readings():
    common = {
        "model": "whisper", "method": "buffered", "audio_s": 80,
        "processing_s": 20, "delays_s": [], "reference_turns": 3,
        "error": {"errors": 1, "characters": 100}, "cpu_peak_percent": 40,
    }
    result, = streamed([
        {**common, "cpu_activity_s": 80, "cpu_avg_percent": 10,
         "gpu_util_samples": 40, "gpu_util_avg_percent": 15},
        {**common, "cpu_activity_s": 200, "cpu_avg_percent": 20,
         "gpu_util_samples": 160, "gpu_util_avg_percent": 35},
    ], {})
    assert result["cpu_avg_percent"] == pytest.approx(4800/280)
    assert result["gpu_util_avg_percent"] == 31


def test_apple_speech_footprint_and_cpu_include_observed_recognizer():
    apple = {
        "model": "apple-speech", "method": "native", "audio_s": 80,
        "processing_s": 20, "delays_s": [1, 2], "reference_turns": 2,
        "error": {"errors": 1, "characters": 100}, "cpu_avg_percent": 1, "cpu_peak_percent": 5,
        "peak_bytes": 200 * 2**20, "helper_peak_bytes": 400 * 2**20, "helper_observed": True,
    }
    result, = streamed([apple], {"apple-speech": {**apple, "peak_bytes": 250 * 2**20}})
    assert result["memory_gib"] == pytest.approx(650 / 1024)
    assert result["limits"]["cpu"] is True
    assert result["limits"]["8GiB"] is True

    missing, = streamed([{**apple, "helper_observed": False, "helper_peak_bytes": None}], {})
    assert missing["memory_gib"] is None
    assert missing["limits"]["cpu"] is None


def test_meeting_memory_limit_preserves_native_advantage_when_offline_peak_is_higher():
    native = {
        "model": "nemotron-asr", "method": "native", "audio_s": 80,
        "processing_s": 20, "delays_s": [1, 2], "reference_turns": 2,
        "error": {"errors": 1, "characters": 100}, "cpu_avg_percent": 3, "cpu_peak_percent": 7,
        "peak_bytes": 3.5 * 2**30,
    }
    result, = streamed([native], {"nemotron-asr": {**native, "peak_bytes": 5.5 * 2**30}})
    assert result["meeting_memory_gib"] == 3.5
    assert result["meeting_limits"]["8GiB"] is False
    assert result["meeting_limits"]["16GiB"] is True
    assert result["limits"]["16GiB"] is False


def test_tradeoff_figure_marks_real_time_reference_and_keeps_labels_in_its_panels(tmp_path, monkeypatch):
    def check(fig, *_args, **_kwargs):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for ax in fig.axes:
            assert any(tuple(line.get_xdata()) == (1, 1) for line in ax.lines)
            boxes = [text.get_window_extent(renderer) for text in ax.texts]
            for index, box in enumerate(boxes):
                assert ax.bbox.x0 <= box.x0 < box.x1 <= ax.bbox.x1
                assert not any(box.overlaps(other) for other in boxes[index + 1:])

    monkeypatch.setattr(Figure, "savefig", check)
    load = {
        "whisper-coreml": {"audio_s": 50, "processing_s": 30, "peak_bytes": 4 * 2**30},
        "sortformer-coreml": {"audio_s": 50, "processing_s": 0.5, "peak_bytes": 2**30},
        "community": {"audio_s": 50, "processing_s": 22, "peak_bytes": 4 * 2**30},
        "whisper": {"audio_s": 50, "processing_s": 30, "peak_bytes": 4 * 2**30},
        "reazon": {"audio_s": 50, "processing_s": 30, "peak_bytes": 4 * 2**30},
        "kotoba": {"audio_s": 50, "processing_s": 30, "peak_bytes": 4 * 2**30},
        "parakeet": {"audio_s": 50, "processing_s": 30, "peak_bytes": 4 * 2**30},
        "qwen06": {"audio_s": 50, "processing_s": 30, "peak_bytes": 4 * 2**30},
        "qwen17": {"audio_s": 50, "processing_s": 30, "peak_bytes": 4 * 2**30},
        "nemotron-asr": {"audio_s": 50, "processing_s": 30, "peak_bytes": 4 * 2**30},
    }
    figure([
        ("文字誤り率", 30, {"whisper-coreml": 8, "whisper": 8,
                        "reazon": 8, "kotoba": 8, "qwen06": 8, "qwen17": 8,
                        "nemotron-asr": 8, "parakeet": 15}),
        ("話者分離誤り率", 18, {"sortformer-coreml": 40, "community": 20}),
        ("話者付き文字誤り率", 18, {"sortformer-coreml": 50, "community": 25}),
    ], load, tmp_path / "practical.png")
