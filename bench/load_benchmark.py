"""同じ会議抜粋で実行資源とモデル初期化を単独計測する。"""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter

import soundfile as sf

from bench.activity import Activity, gpu_driver_reader
from bench.apple_speech import infer as apple_infer, save, timed_json
from bench.corpus import PRIMARY
from bench.coreml_asr import COREML_ASR, SpeechProcess, runtime_command
from bench.evaluate import checkpoint_path, load_runner
from bench.run_benchmark import ASR, DIARIZATION, EXTRA_ASR, chunk_seconds, peak_footprint, split_recognition
from bench.run_streaming import DEVICES, excerpt
from bench.sherpa_diarization import EMBEDDINGS, SHERPA_MODELS, make_pipeline, recognize
from bench.streaming import RATE

MODELS = (*ASR, *EXTRA_ASR, *DIARIZATION, *SHERPA_MODELS, "sortformer-coreml")
DEVICE_LABELS = {
    "apple-speech": "macOS Speech（実割当は非公開）",
    "whisper-coreml": "Core ML（GPU／ANE／CPU）",
    "parakeet-coreml": "Core ML（ANE／CPU）",
    "sortformer-coreml": "Core ML（自動）",
}


def bytes_on_disk(*paths):
    visited = set()
    total = 0
    for path in paths:
        path = path.resolve(strict=True)
        for file in path.rglob("*") if path.is_dir() else (path,):
            if file.is_file():
                record = file.stat()
                key = (record.st_dev, record.st_ino)
                if key not in visited:
                    total += record.st_size
                    visited.add(key)
    return total


def apple_asset_paths(output):
    prefix = "n/System/Library/AssetsV2/com_apple_MobileAsset_UAF_Speech_AutomaticSpeechRecognition/"
    bundles = set()
    for line in output.splitlines():
        if line.startswith(prefix):
            asset, separator, _ = line[1:].partition("/.AssetData/")
            if separator and asset.endswith(".asset"):
                bundles.add(Path(asset) / ".AssetData")
    return sorted(bundles)


def cached_bytes(root, model):
    if model == "apple-speech":
        listing = root / "apple-assets-files.txt"
        assets = apple_asset_paths(listing.read_text()) if listing.is_file() else []
        return bytes_on_disk(*assets) if assets else None
    if model in SHERPA_MODELS:
        weights = root / "sherpa-assets"
        return bytes_on_disk(weights / "sherpa-onnx-pyannote-segmentation-3-0/model.onnx",
                             weights / EMBEDDINGS[model[-1].upper()])
    if model in COREML_ASR:
        command, weights = runtime_command(root, model)
        return bytes_on_disk(weights, *command[2:])
    if model == "sortformer-coreml":
        weights = Path((root / "stack-assets/sortformer-cache-path.txt").read_text().strip())
        return bytes_on_disk(weights / "v3/fp16/SortformerNvidiaHigh_v2.mlmodelc")
    checkpoint = checkpoint_path(model)
    if checkpoint.suffix == ".nemo":
        return bytes_on_disk(checkpoint)
    paths = [checkpoint.parent]
    if model == "pyannote31":
        from huggingface_hub import hf_hub_download

        paths += [Path(hf_hub_download(repo, "pytorch_model.bin", local_files_only=True))
                  for repo in ("pyannote/segmentation-3.0", "pyannote/wespeaker-voxceleb-resnet34-LM")]
    return bytes_on_disk(*paths)


def measure_python(root, model, device, audio, wave, directory, people):
    def run():
        started = perf_counter()
        if model in SHERPA_MODELS:
            pipeline = make_pipeline(root / "sherpa-assets", model[-1].upper())
            infer = lambda _: recognize(pipeline, wave, RATE)
        else:
            runner = load_runner(model, device, reazon_wrapper=model == "reazon", eager_whisper=True)
            infer = (lambda path: runner(path, num_speakers=people)) if people is not None else runner
        load_s = perf_counter() - started
        seconds = chunk_seconds(model, "meetings", PRIMARY)
        started = perf_counter()
        result = split_recognition(audio, infer, directory, seconds) if seconds else infer(audio)
        return {**result, "processing_s": perf_counter() - started, "load_s": load_s}

    with Activity(gpu_bytes=gpu_driver_reader(device)) as activity:
        result, peak = peak_footprint(run)
    return {**activity.metrics(), **result, "peak_bytes": peak}


def measure_swift(root, model, audio):
    assets = root / "stack-assets"
    if model in COREML_ASR:
        command, _ = runtime_command(root, model)
        with SpeechProcess(command) as service:
            with Activity(service.process.pid) as activity:
                result, peak = peak_footprint(lambda: service.infer(audio), pid=service.process.pid)
            return {**activity.metrics(), **result, "load_s": service.load_s,
                    "peak_bytes": max(peak, service.load_peak_bytes)}
    if model == "apple-speech":
        result = apple_infer(root / "stack-bin/apple-speech", "offline", audio, 600, measure_helper=True)
        return {**result, "processing_s": result["elapsed_s"]}
    weights = Path((assets / "sortformer-cache-path.txt").read_text().strip())
    return timed_json([assets / "fluid-run/.build/release/CompareSortformer", "offline",
                       weights / "v3/fp16/SortformerNvidiaHigh_v2.mlmodelc", audio], 600)


def measure(root, model, meeting, condition, seconds, people):
    wave, reference = excerpt(root / "meetings" / PRIMARY / meeting, condition, seconds)
    device = DEVICES.get(model, "cpu")
    with TemporaryDirectory(dir=root) as scratch:
        directory = Path(scratch)
        audio = directory / "input.wav"
        sf.write(audio, wave, RATE)
        if model in DEVICE_LABELS:
            result = measure_swift(root, model, audio)
        else:
            result = measure_python(root, model, device, audio, wave, directory, people)
    if model in ("whisper", "whisper-coreml") and result.get("gpu_peak_bytes", 0) == 0:
        result["gpu_peak_bytes"] = result.get("mlx_peak_bytes")
    try:
        size = cached_bytes(root, model)
    except FileNotFoundError:
        size = None
    return {**result, "audio_s": len(wave) / RATE, "reference": reference, "model": model,
            "device": DEVICE_LABELS.get(model, device), "model_bytes": size,
            "meeting": meeting, "condition": condition, "input_speakers": people}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--meeting", default="01-progress")
    parser.add_argument("--condition", default="room")
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--people", type=int)
    parser.add_argument("--label")
    args = parser.parse_args()
    if shutil.disk_usage(args.root).free < 10 * 2**30:
        raise OSError("空きディスクが10 GiBを下回りました")
    target = args.root / "serial-load" / f"{args.label or args.model}.json"
    if not target.exists():
        save(target, measure(args.root, args.model, args.meeting, args.condition, args.seconds, args.people))
