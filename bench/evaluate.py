"""キャッシュ済みの音声認識・話者分離モデルを短い WAV で実行する。"""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
os.environ["NEMO_TELEMETRY_ENABLED"] = "0"

REPOS = {
    "whisper": "clementrahula/whisper-large-v3-turbo-mlx",
    "kotoba": "kotoba-tech/kotoba-whisper-v2.2",
    "qwen06": "Qwen/Qwen3-ASR-0.6B",
    "qwen17": "Qwen/Qwen3-ASR-1.7B",
    "parakeet": "nvidia/parakeet-tdt_ctc-0.6b-ja",
    "haas": "third-intelligence/Haas-ja-v1.0",
    "reazon": "reazon-research/reazonspeech-nemo-v2",
    "community": "pyannote/speaker-diarization-community-1",
    "pyannote31": "pyannote/speaker-diarization-3.1",
    "sortformer": "nvidia/diar_streaming_sortformer_4spk-v2",
    "nemotron-diar": "nvidia/Nemotron-3-Diarization",
    "nemotron-asr": "nvidia/nemotron-3.5-asr-streaming-0.6b",
    "cohere": "CohereLabs/cohere-transcribe-2.0",
    "cohere-nano": "CohereLabs/cohere-transcribe-2.0-nano",
}
REVISIONS = {
    "nemotron-diar": "52a432672732425e4c19765b9fec9b5810e6f4ba",
    "nemotron-asr": "ea30d66debe3740a08b573244286791d423d6b3e",
    "cohere": "48365bd792a8542f8a833ee468c261106a9dc80d",
    "cohere-nano": "5c711e69110b7a9759876fe2e1ad4d831ab7bdc8",
}
NEMOTRON_ASR = ("nemotron-asr",)
COHERE_ASR = ("cohere", "cohere-nano")


def pyannote_runner(pipe, name, share_features):
    import soundfile as sf
    import torch

    def segments(annotation):
        return [(speaker, turn.start, turn.end) for turn, _, speaker in annotation.itertracks(yield_label=True)]

    pipe.training = share_features
    previous_path, file = None, None

    def infer(path, num_speakers=None):
        nonlocal previous_path, file
        if not share_features or previous_path != path:
            wave, rate = sf.read(path, dtype="float32", always_2d=True)
            file = {"waveform": torch.from_numpy(wave.T), "sample_rate": rate, "uri": path.stem}
            previous_path = path
        process = pipe.apply if share_features else pipe
        diarization = process(file, num_speakers=num_speakers)
        if name == "community":
            return {
                "segments": segments(diarization.speaker_diarization),
                "exclusive": segments(diarization.exclusive_speaker_diarization),
            }
        return {"segments": segments(diarization)}

    return infer


def checkpoint_path(name):
    from huggingface_hub import hf_hub_download

    repo = REPOS[name]
    if name in ("community", "pyannote31"):
        filename = "config.yaml"
    elif name in ("whisper", "kotoba", "qwen06", "qwen17", *COHERE_ASR):
        filename = "config.json"
    else:
        filename = f"{repo.split('/')[-1]}.nemo"
    return Path(hf_hub_download(repo, filename, revision=REVISIONS.get(name), local_files_only=True))


def load_cohere_runner(checkpoint):
    import mlx.core as mx
    from mlx_audio.stt import load

    model = load(str(checkpoint))

    def infer(path):
        result = model.generate(str(path), language="ja", transcript_mode="verbatim", word_timestamps=False)
        return {"text": result.text, "mlx_peak_bytes": mx.get_peak_memory()}

    return infer


def load_runner(name, device, word_timestamps=True, share_diar_features=False, reazon_wrapper=False,
                native_streaming=False, eager_whisper=False):
    import soundfile as sf

    cached = checkpoint_path(name)
    checkpoint = cached.parent

    if name in COHERE_ASR:
        return load_cohere_runner(checkpoint)

    if name == "whisper":
        import mlx.core as mx
        import mlx_whisper
        if eager_whisper:
            from mlx_whisper.transcribe import ModelHolder

            ModelHolder.get_model(str(checkpoint), mx.float16)

        def infer(path):
            result = mlx_whisper.transcribe(
                str(path), path_or_hf_repo=str(checkpoint), language="ja", word_timestamps=word_timestamps,
                temperature=0.0,
            )
            words = [word for segment in result["segments"] for word in segment.get("words", [])]
            return {"text": result["text"], "words": words, "mlx_peak_bytes": mx.get_peak_memory()}

        return infer

    import torch

    torch.set_num_threads(1 if name in NEMOTRON_ASR else 6)

    if name == "kotoba":
        from transformers import pipeline

        pipe = pipeline("automatic-speech-recognition", model=str(checkpoint), device=device)

        def infer(path):
            wave, rate = sf.read(path, dtype="float32")
            return pipe({"array": wave, "sampling_rate": rate}, generate_kwargs={"language": "ja", "task": "transcribe"})

        return infer

    if name in ("qwen06", "qwen17"):
        from qwen_asr import Qwen3ASRModel

        model = Qwen3ASRModel.from_pretrained(
            str(checkpoint), local_files_only=True, device_map=device, dtype=torch.float32,
            attn_implementation="eager", max_inference_batch_size=1, max_new_tokens=256,
        )

        def infer(path):
            wave, rate = sf.read(path, dtype="float32")
            return {"text": model.transcribe((wave, rate), language="Japanese")[0].text}

        return infer

    if name in ("community", "pyannote31"):
        from huggingface_hub.constants import HF_HUB_CACHE

        os.environ["PYANNOTE_CACHE"] = HF_HUB_CACHE
        from pyannote.audio import Pipeline

        if name == "pyannote31":
            from pyannote.audio.core.task import Problem, Resolution, Specifications
            from torch.torch_version import TorchVersion

            with torch.serialization.safe_globals([Problem, Resolution, Specifications, TorchVersion]):
                pipe = Pipeline.from_pretrained(str(cached))
        else:
            pipe = Pipeline.from_pretrained(str(cached))
        pipe.to(torch.device(device))
        return pyannote_runner(pipe, name, share_diar_features)

    from nemo.collections.asr.models import ASRModel, SortformerEncLabelModel

    model_file = str(cached)
    if native_streaming and name in ("nemotron-diar", "sortformer"):
        from bench.streaming_nemo import native_diar_runner

        model = SortformerEncLabelModel.restore_from(model_file, map_location=device).eval()
        return native_diar_runner(model, name)
    if name == "nemotron-diar":
        from bench.nemotron import diarization_runner

        model = SortformerEncLabelModel.restore_from(model_file, map_location=device).eval()
        return diarization_runner(model)

    if name == "sortformer":
        model = SortformerEncLabelModel.restore_from(model_file, map_location=device).eval()

        def infer(path):
            result = model.diarize(audio=[str(path)], batch_size=1, verbose=False)[0]
            segments = []
            for row in result:
                start, end, speaker = row.split()
                segments.append((speaker, float(start), float(end)))
            return {"segments": segments}

        return infer

    model = ASRModel.restore_from(model_file, map_location=device).eval()
    if name in NEMOTRON_ASR:
        from nemo.collections.asr.parts.submodules.rnnt_decoding import RNNTDecodingConfig
        from nemo.collections.asr.parts.utils.streaming_utils import CacheAwareStreamingAudioBuffer

        from bench.nemotron import streaming_asr_runner

        model.float()
        model.change_decoding_strategy(RNNTDecodingConfig(fused_batch_size=-1))
        if native_streaming:
            from bench.streaming_nemo import native_asr_runner

            return native_asr_runner(model, CacheAwareStreamingAudioBuffer)
        return streaming_asr_runner(model, CacheAwareStreamingAudioBuffer)

    if name == "reazon" and reazon_wrapper:
        from reazonspeech.nemo.asr import audio_from_path, transcribe

        def infer(path):
            return {"text": transcribe(model, audio_from_path(str(path))).text}

        return infer

    def infer(path):
        result = model.transcribe([str(path)], batch_size=1, verbose=False)[0]
        return {"text": result if isinstance(result, str) else result.text}

    return infer


def main():
    import soundfile as sf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=REPOS)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    started = perf_counter()
    runner = load_runner(args.model, args.device)
    load = perf_counter() - started
    print(json.dumps({"load_s": load}), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    for path in args.files:
        started = perf_counter()
        result = runner(path)
        result["elapsed_s"] = perf_counter() - started
        result["audio_s"] = sf.info(path).duration
        result["load_s"] = load
        print(json.dumps({"name": path.stem, **result}, ensure_ascii=False), flush=True)
        (args.output / f"{path.stem}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
