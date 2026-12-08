import numpy as np
import pytest

from bench.rttm import speech_bounds, to_rttm, parse_rttm


def test_speech_bounds_trims_silence():
    sr = 16000
    sil = np.zeros(int(0.5 * sr), dtype=np.float32)
    t = np.arange(int(1.0 * sr)) / sr
    tone = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    wav = np.concatenate([sil, tone, sil])
    s, e = speech_bounds(wav, sr)
    assert s == pytest.approx(0.5, abs=0.03)
    assert e == pytest.approx(1.5, abs=0.03)


def test_speech_bounds_all_silent_returns_none():
    assert speech_bounds(np.zeros(16000, dtype=np.float32), 16000) is None


def test_rttm_roundtrip():
    segs = [("A", 1.0, 2.5), ("B", 2.0, 3.0)]
    text = to_rttm(segs, uri="m01")
    lines = text.strip().splitlines()
    assert lines[0] == "SPEAKER m01 1 1.000 1.500 <NA> <NA> A <NA> <NA>"
    assert parse_rttm(text) == [("A", 1.0, 2.5), ("B", 2.0, 3.0)]
