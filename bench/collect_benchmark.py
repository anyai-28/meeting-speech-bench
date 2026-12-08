"""音声を含まない本計測の結果JSONを作る。"""

import argparse
import json
import re
from itertools import groupby
from pathlib import Path

from pyannote.core import Segment, Timeline
from pyannote.metrics.diarization import DiarizationErrorRate

from bench.benchmark_metrics import allocated_words, normalize_numbers
from bench.corpus import PRIMARY, SECONDARY, V3
from bench.evaluate import COHERE_ASR
from bench.meeting import attribute_words
from bench.metrics import _annotation, _edit_distance, cer, cpcer, ErrorRate
from bench.readings import inspect
from bench.render_corpus import CONDITIONS
from bench.rttm import parse_rttm
from bench.run_benchmark import ASR, BASE_ASR, DIARIZATION, EXTRA_ASR
from bench.sherpa_diarization import SHERPA_MODELS
from bench.textnorm import normalize, strip_whisper_markers


def read(path):
    return json.loads(path.read_text()) if path.is_file() else None


def cpcer_recognizers(available, alternate, primary_v3, diar, mode):
    models = ["whisper", alternate]
    if primary_v3 and diar in ("community", "sherpa-a") and mode in ("estimate", "oracle"):
        models.extend(COHERE_ASR)
    return [model for model in models if model in available]


def fleurs_result(root, primary, model, filename):
    def result_path(engine):
        return root / "runs" / engine / "fleurs" / model / Path(filename).with_suffix(".json")

    return read(result_path(primary)) or read(result_path("qwen"))


def recognition_score(reference, prediction):
    raw = cer(reference, prediction)
    norm_ref = normalize_numbers(reference)
    norm_hyp = normalize_numbers(prediction)
    return {
        "errors": raw.errors, "characters": raw.length,
        "numeric_errors": _edit_distance(norm_ref, norm_hyp), "numeric_characters": len(norm_ref),
    }


def diarization_score(ref, hyp, duration, collar):
    metric = DiarizationErrorRate(collar=collar, skip_overlap=False)
    scored = metric(_annotation(ref), _annotation(hyp), uem=Timeline([Segment(0, duration)]), detailed=True)
    return {
        "scored_s": float(scored["total"]), "confusion_s": float(scored["confusion"]),
        "miss_s": float(scored["missed detection"]), "false_alarm_s": float(scored["false alarm"]),
    }


def attributed_score(ref, prediction, words, segments, duration, native):
    if not words or normalize("".join(w["word"] for w in words)) != normalize(prediction) or not native:
        words = allocated_words(prediction, words, duration)
    hyp = attribute_words(words, segments)
    runs = []
    for speaker, group in groupby(hyp, key=lambda row: row["speaker"]):
        rows = list(group)
        runs.append({
            "speaker": speaker, "text": "".join(row["text"] for row in rows),
            "start": rows[0]["start"], "end": max(row["end"] for row in rows),
        })
    if runs:
        score = cpcer(ref, runs)
    else:
        count = sum(len(normalize(r["text"])) for r in ref)
        score = ErrorRate(count, count)
    return {"errors": score.errors, "characters": score.length,
            "unassigned": sum(len(normalize(row["text"])) for row in runs if row["speaker"] == "UNASSIGNED")}


def duration_fields(row):
    fields = {key: row[key] for key in ("processing_s", "audio_s", "peak_bytes", "device")}
    fields["load_s"] = row.get("load_s")
    if "mlx_peak_bytes" in row:
        fields["device"] = "metal"
    return fields


def synthesis_runs(root):
    logs = root / "logs"
    records = []
    for engine in (PRIMARY, SECONDARY):
        for stage in ("design", "generation"):
            for path in sorted(logs.glob(f"{engine}-{stage}*.log")):
                raw = path.read_text()
                rows = [json.loads(line) for line in raw.splitlines() if line.startswith("{")]
                turns = [
                    {key: row[key] for key in ("name", "audio_s", "elapsed_s", "mps_driver_bytes")}
                    for row in rows if "audio_s" in row
                ]
                peak = re.search(r"(\d+)\s+peak memory footprint", raw)
                records.append({
                    "engine": engine, "stage": stage, "run": path.stem, "turns": turns,
                    "peak_footprint_bytes": int(peak.group(1)) if peak else None,
                })
    return records


def collect(root, cpcer_alternate=None):
    data = {field: [] for field in ("meetings", "asr", "diar", "cpcer", "hallucinations", "fleurs")}
    meeting_inputs = []
    for engine in (PRIMARY, SECONDARY):
        for folder in sorted((root / "meetings" / engine).glob("*")):
            meta = read(folder / "metadata.json")
            if not meta:
                continue
            data["meetings"].append({"engine": engine, **meta})
            ref = read(folder / "reference.json")
            truth = "".join(r["text"] for r in ref)
            rttm = parse_rttm((folder / "reference.rttm").read_text())
            runs = root / "runs" / engine
            for condition in CONDITIONS:
                filename = Path(meta["id"]) / f"{condition}.json"
                common = {
                    "engine": engine, "meeting": meta["id"], "condition": condition,
                    "group": meta["group"], "speakers": meta["speaker_count"],
                }
                asr_rows, diar_rows = {}, {}
                models = (*ASR, *EXTRA_ASR) if engine == PRIMARY else ASR
                for model in models:
                    if model in EXTRA_ASR:
                        row = read(root / "stack-runs" / model / filename)
                        pause_base = root / "stack-runs/pauses" / model
                    else:
                        row = read(runs / "meetings" / model / filename)
                        pause_base = runs / "pauses" / model
                    if row is not None:
                        if model == "whisper-coreml":
                            row["text"] = strip_whisper_markers(row["text"])
                        asr_rows[model] = row
                        data["asr"].append({
                            **common, "model": model, **recognition_score(truth, row["text"]),
                            **duration_fields(row), "chunks": len(row.get("chunks", [])) or None,
                            "chunk_target_s": row.get("chunk_target_s"),
                        })
                    for index in (1, 2):
                        pause = read(pause_base / meta["id"] / f"{condition}-pause{index}.json")
                        if pause is not None:
                            text = pause["text"].strip()
                            if model == "whisper-coreml":
                                text = strip_whisper_markers(text).strip()
                            data["hallucinations"].append({
                                **common, "model": model, "pause": index, "text": text,
                                "characters": len(text), "normalized_characters": len(normalize(text)),
                            })
                models = (*DIARIZATION, *SHERPA_MODELS, "sortformer-coreml") if engine == PRIMARY else DIARIZATION
                for model in models:
                    for mode, directory in (
                        ("estimate", "meetings"), ("oracle", "meetings-oracle"), ("hybrid", "meetings-hybrid"),
                    ):
                        if model in SHERPA_MODELS:
                            row = read(root / "stack-runs" / f"{model}-default" / mode / filename)
                        elif model == "sortformer-coreml":
                            row = read(root / "stack-runs/sortformer-coreml" / mode / filename)
                        else:
                            row = read(runs / directory / model / filename)
                        if row is None:
                            continue
                        diar_rows[(model, mode)] = row
                        data["diar"].append({
                            **common, "model": model, "mode": mode,
                            "predicted_speakers": len({t[0] for t in row["segments"]}),
                            "collar0": diarization_score(rttm, row["segments"], row["audio_s"], 0),
                            "collar025": diarization_score(rttm, row["segments"], row["audio_s"], 0.25),
                            "shared_frontend": row.get("shared_frontend", False),
                            **{key: row[key] for key in ("input_speaker_count", "source_processing_s") if key in row},
                            **duration_fields(row),
                        })
                meeting_inputs.append((common, ref, asr_rows, diar_rows))

    errors = {}
    expected = sum(row["engine"] == PRIMARY for row in data["meetings"]) * len(CONDITIONS)
    for model in BASE_ASR[1:]:
        rows = [r for r in data["asr"] if r["model"] == model and r["engine"] == PRIMARY]
        if rows and len(rows) == expected:
            errors[model] = sum(r["errors"] for r in rows) / sum(r["characters"] for r in rows)
    selected = cpcer_alternate or (min(errors, key=errors.get) if errors else None)
    data["cpcer_second_asr"] = selected
    for common, ref, asr_rows, diar_rows in meeting_inputs:
        whisper = asr_rows.get("whisper")
        if whisper is None:
            continue
        for (model, mode), dia in diar_rows.items():
            for asr in cpcer_recognizers(asr_rows, selected, V3 and common["engine"] == PRIMARY, model, mode):
                score = attributed_score(
                    ref, asr_rows[asr]["text"], whisper["words"], dia.get("exclusive", dia["segments"]),
                    asr_rows[asr]["audio_s"], asr == "whisper",
                )
                data["cpcer"].append({**common, "asr": asr, "diar": model, "mode": mode, **score})

    archive = read(root / "fleurs" / "sample.json") or {}
    data["fleurs_filenames"] = list(archive)
    for filename, ref in archive.items():
        for model in ASR:
            result = fleurs_result(root, PRIMARY, model, filename)
            if result is not None:
                data["fleurs"].append({
                    "file": filename, "model": model, **recognition_score(ref, result["text"]),
                    **duration_fields(result),
                })
    data["voices"] = {engine: read(root / f"reference-{engine}.json") for engine in (PRIMARY, SECONDARY)}
    data["readings"] = {engine: inspect(root, engine, []) for engine in (PRIMARY, SECONDARY)}
    data["synthesis"] = synthesis_runs(root)
    data["repairs"] = [
        json.loads(path.read_text()) for path in sorted((root / "repairs").glob("*.json"))
    ]
    data["reviews"] = [
        json.loads(path.read_text()) for path in sorted((root / "reviews").glob("*.json"))
    ]
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("--cpcer-alternate", choices=[m for m in ASR[1:] if m not in COHERE_ASR],
                        help="Whisperと組み合わせる第2のASRを比較用に固定する")
    args = parser.parse_args()
    result = collect(args.root, args.cpcer_alternate)
    args.result.parent.mkdir(parents=True, exist_ok=True)
    args.result.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
