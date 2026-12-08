import numpy as np

from bench.benchmark_metrics import allocated_words, audio_chunks, normalize_numbers


def test_numbers_preserve_normalization_and_convert_quantities():
    assert normalize_numbers("一万二千五百円、１２％、三点五度、十二月６日") == "12500円12パーセント3.5度12月6日"
    assert normalize_numbers("七夕、万葉、千早さん、2人／二人") == "七夕万葉千早さん2人2人"
    assert normalize_numbers("1万2,500円 と 12,500円") == "12500円と12500円"


def test_audio_chunks_cover_recording_and_prefer_real_silence():
    rate = 100
    audio = np.ones(5700)
    audio[2470:2530] = 0
    chunks = audio_chunks(audio, rate)
    assert chunks[0] == (0, 2500)
    assert chunks[-1][-1] == len(audio)
    assert all(left[1] == right[0] for left, right in zip(chunks, chunks[1:]))
    assert all(0 < end - start <= 26 * rate for start, end in chunks)


def test_audio_chunks_can_use_a_model_specific_window():
    chunks = audio_chunks(np.ones(3300), 100, target_seconds=15)
    assert chunks == [(0, 1500), (1500, 3000), (3000, 3300)]


def test_other_asr_text_uses_whisper_time_anchors_and_keeps_insertions():
    words = [{"word": "あ", "start": 1, "end": 2}, {"word": "う", "start": 5, "end": 6}]
    spans = allocated_words("あいう", words, 8)
    assert [x["word"] for x in spans] == list("あいう")
    assert spans[0]["start"] == 1
    assert spans[-1]["end"] == 6
    assert spans[1]["start"] >= 2
    assert spans[1]["end"] <= 5
