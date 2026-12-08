"""逐次評価の記録からCER、DER、確定の遅れとcpCERを集計する。"""

import argparse
import json
from pathlib import Path

import numpy as np
from pyannote.core import Segment, Timeline
from pyannote.metrics.diarization import DiarizationErrorRate

from bench.benchmark_tables import ASR, LABELS, table
from bench.corpus import PRIMARY
from bench.collect_benchmark import attributed_score, recognition_score, diarization_score
from bench.metrics import _annotation
from bench.run_streaming import STREAM_DIAR
from bench.sherpa_diarization import SHERPA_MODELS
from bench.streaming import transcript_metrics

METHODS = {"buffered": "共通バッファ", "native": "ネイティブ"}


def diarization_metrics(reference, events, duration):
    ref = [(row["speaker"], row["start"], row["end"]) for row in reference]
    pred = [(row["speaker"], row["start"], row["end"]) for row in events]
    metric = DiarizationErrorRate(collar=0, skip_overlap=False)
    mapping = metric.optimal_mapping(_annotation(ref), _annotation(pred),
                                     uem=Timeline([Segment(0, duration)]))
    delays = []
    for speaker, start, end in ref:
        selected = min(
            (row for row in events if mapping.get(row["speaker"]) == speaker
             and max(start, row["start"]) < min(end, row["end"])
             and abs(row["end"] - end) <= 0.5),
            key=lambda row: abs(row["end"] - end),
            default=None,
        )
        if selected:
            delays.append(selected["released_s"] - end)
    return {"der": diarization_score(ref, pred, duration, 0), "delays_s": delays,
            "reference_turns": len(ref)}


def collect(root):
    rows = []
    for path in sorted(root.glob("*/*/*.json")):
        result = json.loads(path.read_text())
        if result["model"] not in (*ASR, *STREAM_DIAR):
            continue
        ref = result["reference"]
        if result["method"] == "offline":
            metrics = recognition_score("".join(turn["text"] for turn in ref), result["text"])
        elif result["model"] in STREAM_DIAR:
            metrics = diarization_metrics(ref, result["events"], result["audio_s"])
            model = result["model"]
            if model in SHERPA_MODELS:
                base = root.parent / "stack-runs" / f"{model}-default" / "estimate"
            elif model == "sortformer-coreml":
                base = root.parent / "stack-runs/sortformer-coreml/estimate"
            else:
                base = root.parent / "runs" / PRIMARY / "meetings" / model
            offline = base / result["meeting"] / f'{result["condition"]}.json'
            if offline.is_file():
                segments = json.loads(offline.read_text())["segments"]
                reference_intervals = [(row["speaker"], row["start"], row["end"]) for row in ref]
                metrics["offline_der"] = diarization_score(reference_intervals, segments, result["audio_s"], 0)
        else:
            metrics = transcript_metrics(ref, result["events"])
            for key in ("rewrites", "partial_transitions"):
                if key in result:
                    metrics[key] = result[key]
        rows.append({**{key: result.get(key) for key in (
                         "meeting", "condition", "model", "method", "device", "audio_s", "processing_s",
                         "peak_bytes", "cpu_avg_percent", "cpu_peak_percent", "cpu_activity_s",
                         "gpu_util_avg_percent", "gpu_util_peak_percent", "gpu_util_samples",
                         "gpu_peak_bytes", "helper_observed", "helper_peak_bytes", "load_s")},
                     **metrics})
    pairs = []
    for folder in sorted(root.glob("*/*")):
        whisper_path = folder / "whisper-buffered.json"
        diar_path = folder / "sortformer-native.json"
        if not whisper_path.exists() or not diar_path.exists():
            continue
        whisper = json.loads(whisper_path.read_text())
        words = [word for event in whisper["events"] for word in event["words"]]
        speaker = json.loads(diar_path.read_text())
        assert speaker["audio_s"] == whisper["audio_s"]
        segments = [(event["speaker"], event["start"], event["end"]) for event in speaker["events"]]
        text = "".join(event["text"] for event in whisper["events"] if event["final"])
        score = attributed_score(whisper["reference"], text, words, segments, whisper["audio_s"], True)
        pairs.append({"meeting": whisper["meeting"], "condition": whisper["condition"],
                      "asr": "whisper", "method": "buffered", "diar": "sortformer", **score})
    return {"rows": rows, "pairs": pairs}


def accuracy(rows):
    if not rows:
        return "—"
    return f'{100 * sum(r["errors"] for r in rows) / sum(r["characters"] for r in rows):.2f}%'


def latency(rows):
    delays = [value for row in rows for value in row["delays_s"]]
    coverage = f'{len(delays)}/{sum(row["reference_turns"] for row in rows)}'
    if not delays:
        return ["—", "—", coverage]
    median, high = np.quantile(delays, [0.5, 0.9])
    return [f"{median:.2f}", f"{high:.2f}", coverage]


def rtf(rows):
    return f'{sum(row["processing_s"] for row in rows) / sum(row["audio_s"] for row in rows):.3f}'


def der(rows, key):
    results = [row[key] for row in rows if key in row]
    if not results:
        return "—"
    scored = sum(row["scored_s"] for row in results)
    errors = sum(row[field] for row in results for field in ("confusion_s", "miss_s", "false_alarm_s"))
    return f"{100*errors/scored:.2f}%"


def summary(data):
    rows, pairs = data["rows"], data["pairs"]
    asr_rows = []
    for model in ASR:
        for method, label in METHODS.items():
            samples = [row for row in rows if row["model"] == model and row["method"] == method]
            if not samples:
                continue
            keys = {(row["meeting"], row["condition"]) for row in samples}
            offline = [row for row in rows if row["model"] == model and row["method"] == "offline"
                       and (row["meeting"], row["condition"]) in keys]
            transitions = sum(row["partial_transitions"] for row in samples)
            rewrites = sum(row["rewrites"] for row in samples)
            asr_rows.append([
                LABELS[model], label, len(samples), accuracy([r["error"] for r in samples]), accuracy(offline),
                *latency(samples), rtf(samples),
                f"{100*rewrites/transitions:.1f}% ({rewrites}/{transitions})" if transitions else "—",
            ])
    diar_rows = []
    for model in STREAM_DIAR:
        samples = [row for row in rows if row["model"] == model]
        if samples:
            diar_rows.append([LABELS[model], METHODS[samples[0]["method"]], len(samples),
                              der(samples, "der"), der(samples, "offline_der"),
                              *latency(samples), rtf(samples)])
    return {
        "asr": table(["モデル", "方式", "件数", "逐次CER", "事後CER", "遅れ中央値・秒",
                      "遅れP90・秒", "対応発話", "処理秒/音声秒", "途中表示の変更"], asr_rows),
        "diar": table(["モデル", "方式", "件数", "逐次DER", "事後DER", "遅れ中央値・秒", "遅れP90・秒", "対応発話",
                       "処理秒/音声秒"], diar_rows),
        "cpcer": table(["会議", "条件", "音声認識", "話者分離", "cpCER"], [
            [r["meeting"], r["condition"], LABELS[r["asr"]], LABELS[r["diar"]], accuracy([r])]
            for r in pairs
        ]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = collect(args.root / "streaming")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "streaming-results.json").write_text(json.dumps(data, ensure_ascii=False, indent=2))
    (args.output / "streaming-tables.json").write_text(json.dumps(summary(data), ensure_ascii=False, indent=2))
