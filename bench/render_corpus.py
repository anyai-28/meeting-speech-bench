"""発話WAVから会議の3条件、正解、雑音のみの評価区間を作る。"""

import argparse
import json
import shutil
from pathlib import Path

import soundfile as sf
from scipy.signal import resample_poly

from bench.corpus import MEETINGS, PRIMARY, SECONDARY, includes, load_turns, overlap_seconds
from bench.meeting import arrange, write_conditions, write_reference

CONDITIONS = ("clean", "room", "online")
RATE = 16000


def render_meeting(meeting, source, output, ffmpeg):
    if shutil.disk_usage(source).free < 10 * 2**30:
        raise OSError("空きディスクが10 GiBを下回りました")
    script = load_turns(meeting)
    raw_turns = []
    for turn in script:
        wave, sr = sf.read(source / f"{turn.id}.wav", dtype="float32")
        raw_turns.append((turn.speaker, turn.text, turn.gap, resample_poly(wave, RATE, sr)))
    stems, ref = arrange(raw_turns, RATE)

    pauses = []
    for turn, row in zip(script, ref, strict=True):
        if turn.pause:
            end = round(row["start"] - 1, 3)
            start = round(end - 10, 3)
            assert all(not (r["start"] < end and r["end"] > start) for r in ref)
            pauses.append((start, end))
            for stem in stems.values():
                # 実際の発話区間を保ち、残響用に前後0.5秒分のクリーンな余白も確保する。
                stem[round((start - 0.5) * RATE):round((end + 0.5) * RATE)] = 0

    seed = 192 + int(meeting.id[:2])
    duration = write_conditions(stems, output, RATE, ffmpeg, meeting.snr_db, seed)
    write_reference(output, ref, meeting.id)
    for condition in CONDITIONS:
        with sf.SoundFile(output / f"{condition}.wav") as wav:
            if wav.frames != round(duration * RATE):
                raise ValueError(f"条件間の音声長が不一致: {condition}")
            for i, (start, end) in enumerate(pauses, 1):
                wav.seek(round(start * RATE))
                crop = wav.read(round((end - start) * RATE), dtype="float32")
                sf.write(output / f"{condition}-pause{i}.wav", crop, RATE)

    summary = {
        "id": meeting.id, "topic": meeting.label, "voices": list(stems),
        "speaker_count": meeting.people, "group": meeting.group, "room_snr_db": meeting.snr_db,
        "overlap_s": round(overlap_seconds(ref), 3), "overlap_plan": "many" if meeting.overlap > 1 else "few",
        "duration_s": duration, "turn_count": len(ref), "pauses": pauses,
    }
    (output / "metadata.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("engine", choices=[PRIMARY, SECONDARY])
    parser.add_argument("meeting", nargs="*")
    parser.add_argument("--ffmpeg", default="/opt/homebrew/bin/ffmpeg")
    args = parser.parse_args()
    for meeting in MEETINGS:
        if args.meeting and meeting.id not in args.meeting:
            continue
        if not includes(meeting, args.engine):
            continue
        target = args.root / "meetings" / args.engine / meeting.id
        summary = render_meeting(meeting, args.root / args.engine, target, args.ffmpeg)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
