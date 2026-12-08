"""音声到着時刻を再現し、部分表示と確定を記録する。"""

from difflib import SequenceMatcher
from os.path import commonprefix
from time import perf_counter, sleep

import numpy as np

from bench.metrics import cer
from bench.textnorm import normalize

RATE = 16_000
FRAME = 1_600
PACKET = FRAME
MAXIMUM_SAMPLES = 29 * RATE
QUIET = 0.005
TAIL = 12 * FRAME


def rms_frames(wave):
    full = len(wave) // FRAME * FRAME
    levels = np.sqrt(np.mean(np.square(wave[:full].reshape(-1, FRAME)), axis=1))
    if full < len(wave):
        levels = np.append(levels, np.sqrt(np.mean(np.square(wave[full:]))))
    return levels


def voiced_slice(wave):
    active = np.flatnonzero(rms_frames(wave) >= QUIET)
    voiced_samples = np.sum(np.minimum((active + 1) * FRAME, len(wave)) - active * FRAME)
    if voiced_samples < 4 * FRAME:
        return None
    return int(active[0] * FRAME), min(int((active[-1] + 6) * FRAME), len(wave))


def buffered_windows(wave, origin, clock, wait, partials=True):
    packet_ends = range(PACKET, len(wave), PACKET)
    current_start, last_display = 0, 0
    segment = 0
    for received in (*packet_ends, len(wave)):
        wait(max(0, origin + received / RATE - clock()))
        while current_start < received:
            end = min(received, current_start + MAXIMUM_SAMPLES)
            piece = wave[current_start:end]
            length = len(piece)
            final = (
                end == len(wave) or length == MAXIMUM_SAMPLES
                or (length >= 2 * RATE and bool(np.all(rms_frames(piece[-TAIL:]) < QUIET)))
            )
            if not final and (not partials or length < (last_display + 1) * 3 * RATE):
                break
            bounds = voiced_slice(piece) if final else (0, length)
            yield segment, final, current_start, end, bounds
            if final:
                current_start, last_display = end, 0
                segment += 1
            else:
                last_display = length // (3 * RATE)
                break


def buffered_asr(wave, infer, clock=perf_counter, wait=sleep):
    origin = clock()
    processing_time = 0.0
    events = []
    for segment, final, start, end, bounds in buffered_windows(wave, origin, clock, wait):
        text, words = "", []
        if bounds:
            left, right = bounds
            started = clock()
            result = infer(wave[start + left:start + right])
            processing_time += clock() - started
            text = result["text"]
            offset = (start + left) / RATE
            if final:
                words = [
                    {**item, "start": item["start"] + offset, "end": item["end"] + offset}
                    for item in result.get("words", [])
                ]
        events.append({
            "segment": segment, "final": final, "text": text, "words": words,
            "audio_start_s": start / RATE, "audio_end_s": end / RATE,
            "display_s": clock() - origin,
        })
    return {"events": events, "processing_s": processing_time, "audio_s": len(wave) / RATE}


def transcript_metrics(ref, events):
    prev_text = ""
    prev_segment = None
    rewrites = transitions = 0
    final_text, times = [], []
    for event in events:
        text = normalize(event["text"])
        if prev_text and prev_segment == event["segment"]:
            transitions += 1
            rewrites += not text.startswith(prev_text)
        if event["final"]:
            final_text.append(text)
            times.extend([event["display_s"]] * len(text))
        prev_text = "" if event["final"] else text
        prev_segment = event["segment"]
    reference = "".join(normalize(turn["text"]) for turn in ref)
    transcript = "".join(final_text)
    matches = SequenceMatcher(a=reference, b=transcript, autojunk=False).get_matching_blocks()
    emissions = {a + i: times[b + i] for a, b, length in matches for i in range(length)}
    delays = []
    ref_position = 0
    for turn in ref:
        ref_position += len(normalize(turn["text"]))
        if ref_position - 1 in emissions:
            delays.append(emissions[ref_position - 1] - turn["end"])
    result = cer(reference, transcript)
    return {
        "error": {"errors": result.errors, "characters": result.length},
        "delays_s": delays, "reference_turns": len(ref), "rewrites": rewrites,
        "partial_transitions": transitions,
    }


def stable_events(partials):
    """最終出力まで変わらなかった接頭辞を、最初に表示された時刻に割り当てる。"""
    if not partials:
        return []
    final = normalize(partials[-1]["text"])
    pending = final
    result = []
    for previous, current in zip(reversed(partials[:-1]), reversed(partials[1:])):
        stable = commonprefix([pending, normalize(previous["text"])])
        if len(stable) < len(pending):
            result.append({"text": pending[len(stable):], "display_s": current["display_s"]})
        pending = stable
    if pending:
        result.append({"text": pending, "display_s": partials[0]["display_s"]})
    return [{**item, "segment": i, "final": True} for i, item in enumerate(reversed(result))]
