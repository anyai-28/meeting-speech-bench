"""一つの会議から発話境界まで切り出し、逐次・事後の出力時刻を保存する。"""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter

import soundfile as sf

from bench.activity import Activity, gpu_driver_reader
from bench.corpus import MEETINGS, PRIMARY
from bench.evaluate import NEMOTRON_ASR, load_runner
from bench.render_corpus import CONDITIONS
from bench.run_benchmark import ASR, chunk_seconds, peak_footprint, split_recognition
from bench.streaming import RATE, buffered_asr
from bench.sherpa_diarization import SHERPA_MODELS, make_pipeline, recognize

NATIVE_DIAR = ("nemotron-diar", "sortformer")
BUFFER_DIAR = ("community", "pyannote31", *SHERPA_MODELS)
STREAM_DIAR = (*NATIVE_DIAR, *BUFFER_DIAR, "sortformer-coreml")
DEVICES = {"whisper": "metal", "kotoba": "mps", "qwen06": "mps", "qwen17": "mps",
           "cohere": "metal", "cohere-nano": "metal"}


def excerpt(folder, condition, seconds):
    wave, rate = sf.read(folder / f"{condition}.wav", dtype="float32")
    if rate != RATE or wave.ndim != 1:
        raise ValueError("入力は16 kHz・モノラルが必要です")
    turns = json.loads((folder / "reference.json").read_text())
    duration = min(seconds, len(wave) / RATE)
    for i in range(len(turns) - 1, 0, -1):
        end = max(row["end"] for row in turns[:i])
        if end < duration and end <= turns[i]["start"]:
            boundary = min(duration, turns[i]["start"], end + 1.2)
            return wave[:round(boundary * RATE)], turns[:i]
    raise ValueError("発話を切らずに収まる区間がありません")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("meeting", choices=[meeting.id for meeting in MEETINGS])
    parser.add_argument("condition", choices=CONDITIONS)
    from bench.coreml_asr import COREML_ASR, SpeechProcess, runtime_command

    parser.add_argument("model", choices=ASR + NATIVE_DIAR + BUFFER_DIAR + COREML_ASR)
    parser.add_argument("method", choices=["buffered", "native", "offline"])
    parser.add_argument("--seconds", type=float, default=90)
    args = parser.parse_args()
    if args.method == "native" and args.model not in NEMOTRON_ASR + NATIVE_DIAR:
        parser.error("ネイティブ逐次の対象はNemotronとSortformerのみ")
    if args.model in NATIVE_DIAR and args.method != "native":
        parser.error("事後話者分離は本計測のランナーを使う")
    if args.model in BUFFER_DIAR and args.method != "buffered":
        parser.error("この話者分離モデルの逐次処理は共通バッファのみ")
    if args.model == "sortformer" and next(m.people for m in MEETINGS if m.id == args.meeting) > 4:
        parser.error("Sortformer v2の対象は4話者以下")
    if shutil.disk_usage(args.root).free < 10 * 2**30:
        raise OSError("空きディスクが10 GiBを下回りました")
    source = args.root / "meetings" / PRIMARY / args.meeting
    wave, ref = excerpt(source, args.condition, args.seconds)
    device = DEVICES.get(args.model, "cpu")
    child = None
    with ExitStack() as context:
        started = perf_counter()
        if args.model in COREML_ASR:
            command, _ = runtime_command(args.root, args.model)
            service = context.enter_context(SpeechProcess(command))
            infer = service.infer
            child = service.process.pid
            device = "Core ML"
        elif args.model in SHERPA_MODELS:
            pipeline = make_pipeline(args.root / "sherpa-assets", args.model[-1].upper())
            infer = lambda path: recognize(pipeline, *sf.read(path, dtype="float32"))
        else:
            infer = load_runner(args.model, device, reazon_wrapper=args.model == "reazon",
                                native_streaming=args.method == "native", eager_whisper=True)
        if args.model in BUFFER_DIAR:
            from bench.reference_voices import load_embedder

            speaker_embedding = load_embedder(legacy_checkpoint=args.model == "pyannote31")
        load_s = perf_counter() - started
        folder = context.enter_context(TemporaryDirectory(dir=args.root))
        directory = Path(folder)
        path = directory / "stream.wav"
        metal = []

        def infer_clip(clip):
            sf.write(path, clip, RATE)
            result = infer(path)
            if result.get("gpu_peak_bytes") is not None:
                metal.append(result["gpu_peak_bytes"])
            return result

        def run():
            if args.method == "native":
                return infer(wave)
            if args.method == "buffered":
                if args.model in BUFFER_DIAR:
                    from bench.streaming_community import buffered_diarization

                    return buffered_diarization(wave, infer_clip, speaker_embedding)
                return buffered_asr(wave, infer_clip)
            sf.write(path, wave, RATE)
            seconds = chunk_seconds(args.model, "meetings", PRIMARY)
            started = perf_counter()
            result = split_recognition(path, infer, directory, seconds) if seconds else infer(path)
            return {**result, "processing_s": perf_counter() - started, "audio_s": len(wave) / RATE}

        with Activity(child, gpu_driver_reader(device)) as activity:
            result, peak = peak_footprint(run, pid=child)
        measured = activity.metrics()
        if metal:
            measured["gpu_peak_bytes"] = max(metal)
    result.update({"model": args.model, "method": args.method, "device": device,
                   "reference": ref, "peak_bytes": peak, "meeting": args.meeting,
                   "condition": args.condition, "load_s": load_s, **measured})
    directory = args.root / "streaming" / args.meeting / args.condition
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{args.model}-{args.method}.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False))
    temporary.replace(target)
    print(target)


if __name__ == "__main__":
    main()
