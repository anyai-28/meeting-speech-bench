"""sherpa-onnxで埋め込みとクラスタ数を変え、同じ録音を評価する。"""

import argparse
import json
from pathlib import Path
import shutil
from time import perf_counter, sleep

import soundfile as sf

from bench.corpus import MEETINGS, PRIMARY
from bench.render_corpus import CONDITIONS
from bench.run_benchmark import nemotron_count, peak_footprint

EMBEDDINGS = {
    "A": "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx",
    "B": "wespeaker_en_voxceleb_resnet34_LM.onnx",
}
MODES = ("estimate", "oracle", "hybrid")
SHERPA_MODELS = ("sherpa-a", "sherpa-b")


def settings(library, weights, variant, speakers):
    segmentation = library.OfflineSpeakerSegmentationPyannoteModelConfig(
        model=str(weights / "sherpa-onnx-pyannote-segmentation-3-0/model.onnx"),
    )
    return library.OfflineSpeakerDiarizationConfig(
        segmentation=library.OfflineSpeakerSegmentationModelConfig(
            pyannote=segmentation, num_threads=1, provider="cpu",
        ),
        embedding=library.SpeakerEmbeddingExtractorConfig(
            model=str(weights / EMBEDDINGS[variant]), num_threads=1, provider="cpu",
        ),
        clustering=library.FastClusteringConfig(
            num_clusters=-1 if speakers is None else speakers, threshold=0.5,
        ),
        min_duration_on=0.3, min_duration_off=0.5,
    )


def make_pipeline(weights, variant):
    import sherpa_onnx

    config = settings(sherpa_onnx, weights, variant, None)
    if not config.validate():
        raise ValueError("sherpa-onnxのモデル設定が無効")
    return sherpa_onnx.OfflineSpeakerDiarization(config)


def recognize(pipeline, wave, rate):
    if wave.ndim != 1 or rate != pipeline.sample_rate:
        raise ValueError("sherpa-onnxの入力は16 kHzモノラルが必要")
    prediction = pipeline.process(wave)
    segments = [(f"speaker_{s.speaker}", s.start, s.end)
                for s in prediction.sort_by_start_time() if s.start < s.end]
    return {"segments": segments, "audio_s": len(wave) / rate}


def run(root, output, weights, variant, meetings, modes, deadline):
    import sherpa_onnx

    started = perf_counter()
    pipeline = make_pipeline(weights, variant)
    load_s = perf_counter() - started
    layout = f"sherpa-{variant.lower()}-default"

    for mode in modes:
        for meeting in meetings:
            for condition in CONDITIONS:
                case = Path(meeting.id) / f"{condition}.json"
                target = output / layout / mode / case
                if target.exists():
                    continue
                if shutil.disk_usage(root).free < 10 * 2**30:
                    raise OSError("空きディスクが10 GiBを下回りました")
                count = meeting.people if mode == "oracle" else None
                result = {}
                if mode == "hybrid":
                    prerequisite = root / "runs" / PRIMARY / "meetings/nemotron-diar" / case
                    while not prerequisite.is_file() and perf_counter() < deadline:
                        sleep(5)
                    if not prerequisite.is_file():
                        return
                    count, source_time = nemotron_count(root, PRIMARY, case.name, meeting.id)
                    result["source_processing_s"] = source_time
                if perf_counter() >= deadline:
                    return
                pipeline.set_config(settings(sherpa_onnx, weights, variant, count))
                source = (root / "meetings" / PRIMARY / case).with_suffix(".wav")

                def infer():
                    return recognize(pipeline, *sf.read(source, dtype="float32"))

                started = perf_counter()
                prediction, peak = peak_footprint(infer)
                result.update(prediction, processing_s=perf_counter()-started,
                              peak_bytes=peak, input_speaker_count=count,
                              device="cpu", version=sherpa_onnx.__version__, load_s=load_s)
                target.parent.mkdir(parents=True, exist_ok=True)
                temp = target.with_suffix(".tmp")
                temp.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False))
                temp.replace(target)
                print(target, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("variant", choices=EMBEDDINGS)
    parser.add_argument("--meeting", nargs="+", choices=[m.id for m in MEETINGS])
    parser.add_argument("--mode", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--budget", type=float, default=7200, help="実行時間の上限（秒）")
    args = parser.parse_args()
    run(args.root, args.output, args.weights, args.variant,
        [m for m in MEETINGS if not args.meeting or m.id in args.meeting], args.mode,
        perf_counter()+args.budget)
