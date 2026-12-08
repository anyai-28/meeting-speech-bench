"""ローカルの1モデルを読み込み、指定した入力群に対して順番に実行する。"""

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import soundfile as sf

from bench.activity import physical_footprint
from bench.benchmark_metrics import audio_chunks
from bench.corpus import MEETINGS, PRIMARY, SECONDARY, includes, load_turns
from bench.evaluate import COHERE_ASR, NEMOTRON_ASR, load_runner
from bench.render_corpus import CONDITIONS

BASE_ASR = ("whisper", "kotoba", "qwen06", "qwen17", "parakeet", "reazon")
ASR = BASE_ASR + NEMOTRON_ASR + COHERE_ASR
EXTRA_ASR = ("apple-speech", "whisper-coreml", "parakeet-coreml")
DIARIZATION = ("community", "pyannote31", "sortformer", "nemotron-diar")
CHUNK_SECONDS = {"kotoba": 15, "qwen06": 25, "qwen17": 25, "parakeet": 25}


def chunk_seconds(model, mode, engine):
    if mode != "meetings":
        return None
    if model == "reazon" and engine in (PRIMARY, SECONDARY):
        return 8
    return CHUNK_SECONDS.get(model)


def peak_footprint(run, pid=None):
    pid = pid or os.getpid()
    stop = Event()
    peak = 0

    def read_footprint():
        nonlocal peak
        peak = max(peak, physical_footprint(pid))

    def sample_until_done():
        while not stop.wait(0.05):
            read_footprint()

    read_footprint()
    thread = Thread(target=sample_until_done, daemon=True)
    thread.start()
    try:
        result = run()
    finally:
        stop.set()
        thread.join()
        read_footprint()
    return result, peak


def split_recognition(path, infer, temp, target_seconds):
    wave, rate = sf.read(path, dtype="float32")
    limits = audio_chunks(wave, rate, target_seconds)
    if len(limits) == 1:
        return infer(path)
    results = []
    chunk_path = temp / "recognition-chunk.wav"
    for start, end in limits:
        sf.write(chunk_path, wave[start:end], rate)
        result = infer(chunk_path)
        results.append({"text": result["text"], "start": start / rate, "end": end / rate})
    return {"text": "".join(item["text"] for item in results), "chunks": results}


def cases(args):
    root, mode, engine = args.root, args.mode, args.engine
    if mode == "fleurs":
        base = root / "fleurs"
        for filename in json.loads((base / "sample.json").read_text()):
            yield base / "wav" / filename, Path(filename).with_suffix(".json"), None
        return

    for meeting in MEETINGS:
        if args.meeting and meeting.id not in args.meeting:
            continue
        if not includes(meeting, engine):
            continue
        if args.model == "sortformer" and meeting.people > 4:
            continue
        base = root / "meetings" / engine / meeting.id
        if mode == "readings":
            for turn in load_turns(meeting):
                if not args.only or turn.id in args.only:
                    yield root / engine / f"{turn.id}.wav", Path(meeting.id) / f"{turn.id}.json", None
            continue
        for condition in CONDITIONS:
            if mode == "pauses":
                for idx in (1, 2):
                    name = f"{condition}-pause{idx}"
                    yield base / f"{name}.wav", Path(meeting.id) / f"{name}.json", None
            else:
                count = meeting.people if args.oracle or args.paired else None
                yield base / f"{condition}.wav", Path(meeting.id) / f"{condition}.json", count


def nemotron_count(root, engine, filename, meeting):
    path = root / "runs" / engine / "meetings" / "nemotron-diar" / meeting / filename
    result = json.loads(path.read_text())
    count = len({segment[0] for segment in result["segments"]})
    if count == 0:
        raise ValueError(f"Nemotronが話者を検出しませんでした: {meeting}/{filename}")
    return count, result["processing_s"]


def paired_targets(base, relative, count, hybrid=False):
    estimate = base / "meetings" / relative
    specified = [(base / "meetings-oracle" / relative, count, False)]
    if hybrid:
        specified.append((base / "meetings-hybrid" / relative, None, True))
    pending = [(output, size, source, True) for output, size, source in specified if not output.is_file()]
    write_estimate = not estimate.is_file()
    if write_estimate or pending:
        return [(estimate, None, False, write_estimate), *pending]
    return []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("mode", choices=["meetings", "pauses", "readings", "fleurs"])
    parser.add_argument("model", choices=ASR + DIARIZATION)
    parser.add_argument("--engine", choices=[PRIMARY, SECONDARY], default=PRIMARY)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--meeting", nargs="+")
    parser.add_argument("--only", nargs="+", help="再認識する発話ID")
    speaker_modes = parser.add_mutually_exclusive_group()
    speaker_modes.add_argument("--oracle", action="store_true")
    speaker_modes.add_argument("--paired", action="store_true")
    parser.add_argument("--hybrid", action="store_true", help="Nemotronの推定人数をCommunity-1へ渡す")
    args = parser.parse_args()
    if (args.oracle or args.paired) and args.model not in ("community", "pyannote31"):
        parser.error("人数指定はpyannoteの2モデルに対応")
    if args.hybrid and args.model != "community":
        parser.error("Nemotronの人数を渡す対象はCommunity-1のみ")
    if args.hybrid and args.oracle:
        parser.error("正解人数だけを使う場合は --hybrid を指定できません")
    if args.mode != "meetings" and args.model in DIARIZATION:
        parser.error("話者分離は会議のみ")

    mode = args.mode + ("-oracle" if args.oracle else "-hybrid" if args.hybrid and not args.paired else "")
    base = args.root / "runs" / args.engine
    root = base / mode / args.model
    work = []
    for path, relative, count in cases(args):
        target = root / relative
        if args.paired:
            targets = paired_targets(base, args.model / relative, count, args.hybrid)
            work.extend((path, *item) for item in targets)
        elif args.only or not target.is_file():
            work.append((path, target, count, args.hybrid, True))
    if not work:
        return
    for path, _, _, _, _ in work:
        if not path.is_file():
            raise FileNotFoundError(path)

    started = perf_counter()
    infer = load_runner(args.model, args.device, word_timestamps=args.mode == "meetings",
                        share_diar_features=args.paired, reazon_wrapper=args.model == "reazon")
    load_seconds = perf_counter() - started
    target_seconds = chunk_seconds(args.model, args.mode, args.engine)
    with tempfile.TemporaryDirectory(dir=args.root) as directory:
        for path, output, count, hybrid, write in work:
            if shutil.disk_usage(args.root).free < 10 * 2**30:
                raise OSError("空きディスクが10 GiBを下回りました")
            if hybrid:
                count, source_time = nemotron_count(args.root, args.engine, output.name, path.parent.name)
            started = perf_counter()
            if args.model in ("community", "pyannote31"):
                result, peak = peak_footprint(lambda: infer(path, num_speakers=count))
            elif target_seconds is not None:
                result, peak = peak_footprint(lambda: split_recognition(
                    path, infer, Path(directory), target_seconds,
                ))
                result["chunk_target_s"] = target_seconds
            else:
                result, peak = peak_footprint(lambda: infer(path))
            result.update({
                "processing_s": perf_counter() - started, "audio_s": sf.info(path).duration,
                "peak_bytes": peak, "load_s": load_seconds, "device": args.device,
                "shared_frontend": bool(args.paired and count is not None),
            })
            if hybrid:
                result["input_speaker_count"] = count
                result["source_processing_s"] = source_time
            if not write:
                continue
            output.parent.mkdir(parents=True, exist_ok=True)
            temporary = output.with_suffix(".tmp")
            temporary.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False))
            temporary.replace(output)
            print(json.dumps({"result": str(output), **{
                k: result[k] for k in ("processing_s", "audio_s", "peak_bytes")
            }}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
