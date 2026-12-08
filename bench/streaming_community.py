"""確定区間のCommunity-1出力を、過去の話者埋め込みに結び付ける。"""

from time import perf_counter, sleep

import numpy as np
from scipy.optimize import linear_sum_assignment

from bench.streaming import RATE, buffered_windows

LINK_COSINE = 0.6


def single_speaker_intervals(segments):
    boundaries = sorted({point for _, start, end in segments for point in (start, end)})
    intervals = []
    for left, right in zip(boundaries, boundaries[1:]):
        speakers = {speaker for speaker, start, end in segments if start < right and end > left}
        if len(speakers) == 1:
            intervals.append((next(iter(speakers)), left, right))
    return intervals


def observations(wave, prediction, embed):
    vectors = {}
    exclusive = prediction.get("exclusive")
    if exclusive is None:
        exclusive = single_speaker_intervals(prediction["segments"])
    for speaker in dict.fromkeys(speaker for speaker, _, _ in prediction["segments"]):
        clips = [
            wave[round(start * RATE):round(end * RATE)]
            for name, start, end in exclusive if name == speaker
        ]
        if sum(map(len, clips)) < RATE * 0.4:
            continue
        clip = np.concatenate(clips)[:2 * RATE]
        vector = embed(clip)
        norm = np.linalg.norm(vector)
        if np.isfinite(norm) and norm > 0:
            vectors[speaker] = vector / norm
    return vectors


def link_speakers(vectors, history):
    if not vectors or not history:
        return {}
    local, previous = list(vectors), list(history)
    centers = np.stack([history[id] / np.linalg.norm(history[id]) for id in previous])
    similarities = np.stack([vectors[speaker] for speaker in local]) @ centers.T
    # 各話者に「新規ID」の選択肢を用意し、区間内の対応は一対一にする。
    scores = np.hstack([similarities, np.full((len(local), len(local)), LINK_COSINE)])
    rows, columns = linear_sum_assignment(scores, maximize=True)
    return {local[i]: previous[j] for i, j in zip(rows, columns, strict=True)
            if j < len(previous) and similarities[i, j] >= LINK_COSINE}


def buffered_diarization(wave, infer, embed, clock=perf_counter, wait=sleep):
    origin = clock()
    history, events = {}, []
    processing, next_id = 0.0, 0
    for _, _, start, _, bounds in buffered_windows(wave, origin, clock, wait, partials=False):
        if bounds is None:
            continue
        left, right = bounds
        started = clock()
        clip = wave[start + left:start + right]
        prediction = infer(clip)
        vectors = observations(clip, prediction, embed)
        matches = link_speakers(vectors, history)
        for name in dict.fromkeys(name for name, _, _ in prediction["segments"]):
            if name not in matches:
                matches[name] = f"speaker_{next_id}"
                next_id += 1
            if name in vectors:
                id = matches[name]
                history[id] = history.get(id, 0) + vectors[name]
        released = clock()
        processing += released - started
        offset = (start + left) / RATE
        for name, begin, end in prediction["segments"]:
            end = min(end, len(clip) / RATE)
            if begin < end:
                events.append({"speaker": matches[name], "start": offset + begin, "end": offset + end,
                               "released_s": released - origin})
    return {"events": events, "processing_s": processing, "audio_s": len(wave) / RATE}
