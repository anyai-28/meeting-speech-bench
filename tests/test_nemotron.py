from pathlib import Path
from types import SimpleNamespace

from bench.nemotron import diarization_runner, streaming_asr_runner


def test_nemotron_diarization_uses_offline_preset_and_all_speaker_channels():
    def diarize(**kwargs):
        assert kwargs == {"audio": ["meeting.wav"], "batch_size": 1, "verbose": False}
        return [["1.25 2.50 speaker_7", "1.75 3.00 speaker_2"]]

    settings = SimpleNamespace()
    model = SimpleNamespace(sortformer_modules=settings, diarize=diarize,
                            _check_streaming_parameters=lambda: None)
    infer = diarization_runner(model)
    assert vars(settings) == dict(spkcache_len=264, fifo_len=40, chunk_len=340,
                                  chunk_right_context=40, spkcache_update_period=300)
    assert infer(Path("meeting.wav")) == {
        "segments": [("speaker_7", 1.25, 2.5), ("speaker_2", 1.75, 3.0)]
    }


def test_nemotron_streaming_preserves_and_then_resets_cache():
    class AudioBuffer:
        def __init__(self, **kwargs):
            self.last = False

        def append_audio_file(self, filename):
            self.filename = filename

        def __iter__(self):
            yield f"{self.filename} first", 5
            self.last = True
            yield f"{self.filename} second", 3

        def is_buffer_empty(self):
            return self.last

    settings, calls = [], []

    def stream(**kwargs):
        calls.append(kwargs)
        text = SimpleNamespace(text=kwargs["processed_signal"])
        return "tokens", [text], "next channel", "next time", "next length", [text]

    encoder = SimpleNamespace(
        set_default_att_context_size=lambda context: settings.append(context),
        get_initial_cache_state=lambda batch_size: ("reset channel", "reset time", "reset length"),
        streaming_cfg=SimpleNamespace(drop_extra_pre_encoded=2),
    )
    model = SimpleNamespace(
        encoder=encoder, conformer_stream_step=stream,
        set_inference_prompt=lambda lang: settings.append(lang),
        decoding=SimpleNamespace(set_strip_lang_tags=lambda strip: settings.append(strip)),
    )
    infer = streaming_asr_runner(model, AudioBuffer)
    assert settings == [[56, 6], "ja-JP", True]
    assert infer(Path("first.wav"))["text"] == "first.wav second"
    assert infer(Path("second.wav"))["text"] == "second.wav second"
    assert [c["cache_last_channel"] for c in calls] == ["reset channel", "next channel"] * 2
    assert [c["previous_hypotheses"] is None for c in calls] == [True, False] * 2
    assert [c["keep_all_outputs"] for c in calls] == [False, True] * 2
    assert [c["drop_extra_pre_encoded"] for c in calls] == [0, 2] * 2
