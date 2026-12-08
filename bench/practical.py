"""同じ録音の精度・単独処理時間・実時間負荷を集計する。"""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from bench.benchmark_tables import ASR, DIARIZATION, LABELS, diar, error, select, table
from bench.corpus import PRIMARY
from bench.streaming_tables import METHODS

GIB = 2**30
THRESHOLDS = {
    "worst_rtf": 0.70, "cpu_avg_percent": 15, "cpu_peak_percent": 35,
    "median": 3, "p90": 5, "8GiB": 2, "16GiB": 4, "coverage": 0.5,
}


def limits(measured):
    def below(*fields):
        values = [measured[field] for field in fields]
        if any(value is None for value in values):
            return None
        return all(value <= THRESHOLDS[field] for value, field in zip(values, fields, strict=True))

    footprint = measured["memory_gib"]
    return {
        "rtf": below("worst_rtf"),
        "cpu": below("cpu_avg_percent", "cpu_peak_percent"),
        "latency": below("median", "p90") if measured["coverage"] >= THRESHOLDS["coverage"] else None,
        **{budget: footprint <= THRESHOLDS[budget] if footprint is not None else None
           for budget in ("8GiB", "16GiB")},
    }


def memory_bound(record):
    peak = record.get("peak_bytes")
    if peak is None or record.get("model") != "apple-speech":
        return peak
    helper = record.get("helper_peak_bytes")
    return peak + helper if helper is not None else None


def streamed(rows, load):
    grouped = defaultdict(list)
    for row in rows:
        if row["method"] != "offline":
            grouped[row["model"], row["method"]].append(row)
    result = []
    for (model, method), runs in grouped.items():
        duration = sum(row["audio_s"] for row in runs)
        delays = [delay for row in runs for delay in row["delays_s"]]
        expected = sum(row["reference_turns"] for row in runs)
        median, p90 = np.quantile(delays, (0.5, 0.9)) if delays else (None, None)

        def values(key):
            return [row[key] for row in runs if row.get(key) is not None]

        def average(key, weight, default):
            observations = [(row[key], row.get(weight) or default(row))
                            for row in runs if row.get(key) is not None]
            return (sum(value * span for value, span in observations) / sum(span for _, span in observations)
                    if observations else None)

        footprints = [memory_bound(row) for row in runs]
        meeting_peak = max((value for value in footprints if value is not None), default=None)
        offline_peak = memory_bound(load.get(model, {}))
        footprint = max((value for value in (meeting_peak, offline_peak) if value is not None), default=None)
        helper_seen = model != "apple-speech" or all(row.get("helper_observed") for row in runs)
        frame = [row for row in runs if row.get("der") is not None]
        measured = {
            "model": model, "method": method, "cases": len(runs),
            "error": sum(diar([{"collar0": row["der"]} for row in frame]))
            if frame else error([row["error"] for row in runs]),
            "error_kind": "DER" if frame else "CER",
            "rtf": sum(row["processing_s"] for row in runs) / duration,
            "worst_rtf": max(row["processing_s"] / row["audio_s"] for row in runs),
            "cpu_avg_percent": average("cpu_avg_percent", "cpu_activity_s", lambda row: row["audio_s"]),
            "cpu_peak_percent": max(values("cpu_peak_percent"), default=None),
            "gpu_util_avg_percent": average("gpu_util_avg_percent", "gpu_util_samples", lambda _: 1),
            "gpu_util_peak_percent": max(values("gpu_util_peak_percent"), default=None),
            "gpu_peak_gib": max(values("gpu_peak_bytes")) / GIB if values("gpu_peak_bytes") else None,
            "stream_peak_gib": max(values("peak_bytes")) / GIB if values("peak_bytes") else None,
            "helper_peak_gib": max(values("helper_peak_bytes")) / GIB if values("helper_peak_bytes") else None,
            "memory_gib": footprint / GIB if footprint is not None and helper_seen else None,
            "meeting_memory_gib": meeting_peak / GIB if meeting_peak is not None and helper_seen else None,
            "median": median, "p90": p90, "coverage": len(delays) / expected if expected else 0,
            "matched": len(delays), "expected": expected,
        }
        measured["limits"] = limits(measured)
        measured["meeting_limits"] = limits({**measured, "memory_gib": measured["meeting_memory_gib"]})
        if not helper_seen:
            measured["limits"]["cpu"] = None
            measured["meeting_limits"]["cpu"] = None
        result.append(measured)
    return result


def comparable_accuracy(rows, models, selector, metric, load):
    grouped = {model: selector(rows, model) for model in models if model in load}
    grouped = {model: cases for model, cases in grouped.items() if cases}
    shared = set.intersection(*[{(r["meeting"], r["condition"]) for r in rows}
                               for rows in grouped.values()]) if grouped else set()
    return len(shared), {
        model: metric([row for row in rows if (row["meeting"], row["condition"]) in shared])
        for model, rows in grouped.items()
    } if shared else {}


def load_table(load):
    def mib(value):
        return f"{value / GIB:.2f}" if value is not None else "—"

    rows = []
    for model in (*ASR, *DIARIZATION):
        record = load.get(model, {})
        device = {"cpu": "CPU", "mps": "MPS", "metal": "MLX Metal"}.get(record.get("device"), record.get("device", "—"))
        ane = ("候補" if model.endswith("-coreml") else "不明" if model == "apple-speech" else "なし")
        rtf = record["processing_s"] / record["audio_s"] if record else None
        rows.append([LABELS[model], device, ane, format_number(record.get("load_s")), mib(record.get("model_bytes")),
                     format_number(rtf, 3), mib(record.get("peak_bytes")), mib(record.get("helper_peak_bytes")),
                     mib(record.get("gpu_peak_bytes"))])
    return table(["モデル", "実行デバイス／設定", "ANE", "初期化・秒", "重み・GiB", "事後処理秒/音声秒",
                  "ピークGiB", "補助プロセスGiB", "GPUピークGiB"], rows)


def format_number(value, digits=2):
    return f"{value:.{digits}f}" if value is not None else "—"


def stream_load_table(rows):
    def status(value):
        return "○" if value is True else "×" if value is False else "—"

    def pair(row, left, right):
        return f"{format_number(row[left], 1)} / {format_number(row[right], 1)}"

    return table(["モデル／方式", "件数", "CPU平均 / 最大 %", "GPU平均 / 最大 %", "物理 / 補助 / GPU GiB",
                  "最悪RTF", "遅れ中央値 / P90 秒", "RTF・CPU・遅れ",
                  "会議中 8 / 16 GiB", "事後も含む 8 / 16 GiB"], [
        [
            f'{LABELS[r["model"]]}／{METHODS[r["method"]]}', r["cases"],
            pair(r, "cpu_avg_percent", "cpu_peak_percent"), pair(r, "gpu_util_avg_percent", "gpu_util_peak_percent"),
            " / ".join(format_number(r[k]) for k in ("stream_peak_gib", "helper_peak_gib", "gpu_peak_gib")),
            format_number(r["worst_rtf"], 3), pair(r, "median", "p90"),
            " / ".join(status(r["limits"][k]) for k in ("rtf", "cpu", "latency")),
            " / ".join(status(r["meeting_limits"][k]) for k in ("8GiB", "16GiB")),
            " / ".join(status(r["limits"][k]) for k in ("8GiB", "16GiB")),
        ] for r in rows
    ])


def place_labels(ax, points):
    from matplotlib.transforms import Bbox

    renderer = ax.figure.canvas.get_renderer()
    occupied = []
    for _, x, y, size in points:
        px, py = ax.transData.transform((x, y))
        radius = renderer.points_to_pixels(size**0.5 / 2 + 1)
        occupied.append(Bbox.from_bounds(px - radius, py - radius, 2 * radius, 2 * radius))
    if legend := ax.get_legend():
        occupied.append(legend.get_window_extent(renderer))

    for name, x, y, size in points:
        is_right = ax.transData.transform((x, y))[0] > ax.bbox.x0 + ax.bbox.width / 2
        direction = -1 if is_right else 1
        gap = size**0.5 / 2 + 5
        label = ax.annotate(name, (x, y), xytext=(direction * gap, 10),
                            textcoords="offset points", va="center", fontsize=8.5)
        label.set_in_layout(False)
        offsets = [(side * gap, height) for height in (10, -10, 24, -24, 38, -38, 52, -52, 66, -66)
                   for side in (direction, -direction)]
        for dx, dy in offsets:
            label.set_position((dx, dy))
            label.set_horizontalalignment("right" if dx < 0 else "left")
            box = label.get_window_extent(renderer).expanded(1.04, 1.16)
            if (ax.bbox.contains(box.x0, box.y0) and ax.bbox.contains(box.x1, box.y1)
                    and not any(box.overlaps(other) for other in occupied)):
                occupied.append(box)
                break
        else:
            label.set_position(offsets[0])
            label.set_horizontalalignment("right" if direction < 0 else "left")


def figure(paths, load, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font = next((name for name in ("Hiragino Sans", "Noto Sans CJK JP", "IPAexGothic")
                 if name in font_manager.fontManager.get_font_names()), "sans-serif")
    abbreviations = {
        "whisper": "Whisper MLX", "kotoba": "Kotoba", "qwen06": "Qwen 0.6B", "qwen17": "Qwen 1.7B",
        "parakeet": "Parakeet NeMo", "reazon": "ReazonSpeech",
        "nemotron-asr": "Nemotron ASR",
        "cohere": "Cohere 2（2B）", "cohere-nano": "Cohere 2 Nano",
        "apple-speech": "Apple Speech", "whisper-coreml": "WhisperKit", "parakeet-coreml": "Parakeet Core ML",
        "community": "Community-1", "pyannote31": "pyannote 3.1", "sortformer": "Sortformer NeMo",
        "nemotron-diar": "Nemotron", "sherpa-a": "sherpa ERes2Net", "sherpa-b": "sherpa WeSpeaker",
        "sortformer-coreml": "Sortformer Core ML",
    }
    with plt.rc_context({"font.family": font, "font.size": 10}):
        fig, axes = plt.subplots(1, 3, figsize=(18, 6), layout="constrained")
        guide = {"color": "#666666", "linestyle": "--", "linewidth": 1}
        panels = []
        for ax, (label, count, scores) in zip(axes, paths, strict=True):
            points = []
            for model, value in sorted(scores.items(), key=lambda item: item[1]):
                reference = load[model]
                x = reference["processing_s"] / reference["audio_s"]
                memory = (memory_bound(reference) or 0) / GIB
                size = 35 + memory*35
                ax.scatter(x, value, s=size, alpha=0.75,
                           color="#43796a" if model.endswith("-coreml") or model == "apple-speech" else "#246c94")
                points.append((abbreviations[model], x, value, size))
            ax.axvline(1, **guide)
            ax.set_xscale("log")
            ax.margins(x=0.22, y=0.21)
            ax.set_title(f"{label}（共通{count}条件）")
            ax.set_xlabel("単独実行の処理秒 / 音声秒")
            ax.set_ylabel("誤り率（%）")
            ax.grid(alpha=0.2)
            panels.append((ax, points))
        axes[-1].plot([], [], label="音声長と同じ処理時間", **guide)
        axes[-1].scatter([], [], s=105, label="ピーク2 GiB", color="#777777")
        axes[-1].scatter([], [], s=175, label="ピーク4 GiB", color="#777777")
        axes[-1].scatter([], [], s=35, label="Apple標準・Core ML", color="#43796a")
        axes[-1].scatter([], [], s=35, label="その他の実行系", color="#246c94")
        axes[-1].legend(frameon=False)
        fig.suptitle("日本語会議での精度と処理負荷")
        fig.canvas.draw()
        for ax, points in panels:
            place_labels(ax, points)
        fig.savefig(output, dpi=180)
        plt.close(fig)


def read_load(folder):
    supported = {*ASR, *DIARIZATION, "community-oracle", "community-hybrid"}
    return {path.stem: json.loads(path.read_text()) for path in folder.glob("*.json")
            if path.stem in supported}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    target = args.root / "deliverables"
    load = read_load(args.root / "serial-load")
    data = json.loads((target / "results.json").read_text())
    stream_path = target / "streaming-results.json"
    streaming = streamed(json.loads(stream_path.read_text())["rows"], load) if stream_path.is_file() else []
    asr = comparable_accuracy(select(data["asr"], engine=PRIMARY), ASR, lambda r, m: select(r, model=m), error, load)
    der = comparable_accuracy(select(data["diar"], engine=PRIMARY, mode="estimate"), DIARIZATION,
                              lambda r, m: select(r, model=m), lambda r: sum(diar(r)), load)
    cpcer = comparable_accuracy(select(data["cpcer"], engine=PRIMARY, mode="estimate", asr="whisper"), DIARIZATION,
                                lambda r, m: select(r, diar=m), error, load)
    accuracy = [("文字誤り率 CER", *asr), ("話者分離誤り率 DER", *der), ("話者付き文字誤り率 cpCER", *cpcer)]
    if all(rows for _, _, rows in accuracy):
        figure(accuracy, load, target / "practical-tradeoffs.png")
    (target / "practical-results.json").write_text(json.dumps({
        "offline": load, "streaming": streaming, "accuracy": accuracy, "thresholds": THRESHOLDS,
    }, ensure_ascii=False, indent=2, allow_nan=False))
    (target / "practical-tables.json").write_text(json.dumps({
        "offline": load_table(load), "stream": stream_load_table(streaming),
    }, ensure_ascii=False, indent=2))
