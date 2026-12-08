"""クリーンな発話を配置し、同じ会議の3条件と正解を作る。"""

import argparse
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np

from bench.rttm import speech_bounds, to_rttm


def arrange(turns, rate):
    """各波形の発話開始が指定の間隔になるように配置する。"""
    tracks = defaultdict(list)
    reference = []
    cursor = 0
    size = 0
    for speaker, text, gap, wave in turns:
        bounds = speech_bounds(wave, rate)
        if bounds is None:
            raise ValueError(f"無音の発話: {speaker} {text}")
        first, last = (round(t * rate) for t in bounds)
        start = cursor + round(gap * rate)
        end = start + last - first
        offset = start - first
        if offset < 0:
            raise ValueError(f"波形の開始が負: {speaker} {text}")
        tracks[speaker].append((offset, wave))
        size = max(size, offset + len(wave))
        cursor = max(cursor, end)
        reference.append({"speaker": speaker, "text": text, "start": start / rate, "end": end / rate})

    stems = {speaker: np.zeros(size, dtype=np.float32) for speaker in tracks}
    for speaker, placed in tracks.items():
        for start, wave in placed:
            stems[speaker][start:start + len(wave)] += wave
    return stems, sorted(reference, key=lambda row: row["start"])


def attribute_words(words, segments):
    """単語時刻との重なりが最長の話者を採用する。"""
    labeled = []
    for word in words:
        start, end = word["start"], word["end"]
        if start == end:
            speaker = next((spk for spk, a, b in segments if a <= start < b), "UNASSIGNED")
        else:
            candidates = [(max(0, min(end, b) - max(start, a)), spk) for spk, a, b in segments]
            overlap, speaker = max(candidates, key=lambda item: item[0], default=(0, "UNASSIGNED"))
            if overlap == 0:
                speaker = "UNASSIGNED"
        labeled.append({"speaker": speaker, "text": word["word"], "start": start, "end": end})
    return labeled


def room_mix(stems, rate, snr_db=15, seed=192):
    import pyroomacoustics as pra
    from scipy.signal import fftconvolve

    room = pra.ShoeBox([6, 4.5, 2.8], fs=rate, materials=pra.Material(0.35), max_order=8)
    room.add_microphone([2.8, 2.2, 1.2])
    locations = (
        [1.5, 1.3, 1.3], [4.2, 1.8, 1.3], [3.6, 3.5, 1.2],
        [1.3, 3.6, 1.35], [2.8, 1.1, 1.25], [4.5, 3.3, 1.3],
    )
    for location in locations[:len(stems)]:
        room.add_source(location)
    room.compute_rir()
    wet = sum(fftconvolve(wave, rir)[:len(wave)] for wave, rir in zip(stems.values(), room.rir[0], strict=True))
    rng = np.random.default_rng(seed)
    frequencies = np.fft.rfftfreq(len(wet), d=1 / rate)
    spectrum = np.fft.rfft(rng.standard_normal(len(wet)))
    spectrum[0] = 0
    spectrum[1:] /= np.sqrt(frequencies[1:])
    pink_noise = np.fft.irfft(spectrum, n=len(wet))
    ratio = np.linalg.norm(wet) / np.linalg.norm(pink_noise) * 10 ** (-snr_db / 20)
    return wet + ratio * pink_noise


def write_conditions(stems, output, rate, ffmpeg, snr_db=15, seed=192):
    import soundfile as sf

    clean = sum(stems.values())
    room = room_mix(stems, rate, snr_db, seed)
    output.mkdir(parents=True, exist_ok=True)
    clean_path = output / "clean.wav"
    sf.write(clean_path, clean * (0.9 / np.max(np.abs(clean))), rate)
    sf.write(output / "room.wav", room * (0.9 / np.max(np.abs(room))), rate)

    encoded = output / "online.opus"
    subprocess.run([
        ffmpeg, "-nostdin", "-v", "error", "-y", "-i", str(clean_path),
        "-af", "highpass=f=300,lowpass=f=3400", "-c:a", "libopus", "-application", "voip",
        "-b:a", "12k", str(encoded),
    ], check=True)
    subprocess.run([
        ffmpeg, "-nostdin", "-v", "error", "-y", "-i", str(encoded),
        "-ar", str(rate), str(output / "online.wav"),
    ], check=True)
    return len(clean) / rate


def write_reference(output, reference, name):
    (output / "reference.json").write_text(json.dumps(reference, ensure_ascii=False, indent=2))
    segments = [(row["speaker"], row["start"], row["end"]) for row in reference]
    (output / "reference.rttm").write_text(to_rttm(segments, name))


def main():
    import soundfile as sf
    from scipy.signal import resample_poly

    from bench.meeting_script import TURNS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("turns", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ffmpeg", default="/opt/homebrew/bin/ffmpeg")
    args = parser.parse_args()
    rate = 16000
    turns = []
    for i, (speaker, text, gap) in enumerate(TURNS):
        wave, source_rate = sf.read(args.turns / f"turn-{i:02}.wav", dtype="float32")
        turns.append((speaker, text, gap, resample_poly(wave, rate, source_rate)))

    stems, reference = arrange(turns, rate)
    duration = write_conditions(stems, args.output, rate, args.ffmpeg)
    write_reference(args.output, reference, "meeting")
    print(json.dumps({"audio_s": duration, "turns": len(reference)}))


if __name__ == "__main__":
    main()
