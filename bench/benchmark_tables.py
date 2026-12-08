"""集計JSONから記事用の表と図を作る。"""

import argparse
import json
from collections import Counter
from pathlib import Path

from bench.corpus import PRIMARY, SECONDARY, V3
from bench.evaluate import COHERE_ASR
from bench.run_benchmark import ASR as CORE_ASR, DIARIZATION as CORE_DIARIZATION, EXTRA_ASR
from bench.sherpa_diarization import SHERPA_MODELS

ASR = (*CORE_ASR, *EXTRA_ASR)
DIARIZATION = (*CORE_DIARIZATION, *SHERPA_MODELS, "sortformer-coreml")

LABELS = {
    "whisper": "Whisper large-v3-turbo", "kotoba": "Kotoba Whisper v2.2",
    "qwen06": "Qwen3-ASR 0.6B", "qwen17": "Qwen3-ASR 1.7B",
    "parakeet": "Parakeet JA (NVIDIA)",
    "reazon": "ReazonSpeech NeMo v2", "community": "Community-1",
    "pyannote31": "pyannote 3.1", "sortformer": "Sortformer v2",
    "nemotron-diar": "Nemotron-3-Diarization",
    "nemotron-asr": "Nemotron 3.5 ASR Streaming 0.6B (NVIDIA)",
    "cohere": "Cohere Transcribe 2（2B）", "cohere-nano": "Cohere Transcribe 2 Nano（450M）",
    "sherpa-a": "sherpa-onnx segmentation-3.0 ＋ ERes2Net",
    "sherpa-b": "sherpa-onnx segmentation-3.0 ＋ WeSpeaker ResNet34",
    "sortformer-coreml": "Sortformer v2（FluidAudio / Core ML）",
    "apple-speech": "Apple SpeechTranscriber",
    "whisper-coreml": "Whisper large-v3-turbo（WhisperKit / Core ML）",
    "parakeet-coreml": "Parakeet JA（FluidAudio / Core ML）",
}
FIGURE_LABELS = {
    **LABELS,
    "sherpa-a": "sherpa-onnx／ERes2Net",
    "sherpa-b": "sherpa-onnx／WeSpeaker ResNet34",
    "sortformer-coreml": "Sortformer v2／FluidAudio",
}
CONDITIONS = ("clean", "room", "online")
MODE_LABELS = {"estimate": "推定", "oracle": "正解人数", "hybrid": "Nemotron推定人数"}
MODES = tuple(MODE_LABELS)
ENGINE_LABELS = {"qwen": "Qwen合成", "irodori": "Irodori合成", "voxcpm": "VoxCPM2合成"}


def select(rows, **filters):
    return [row for row in rows if all(row[key] == value for key, value in filters.items())]


def ratio(rows, numerator, denominator):
    return sum(row[numerator] for row in rows) / sum(row[denominator] for row in rows)


def error(rows, numeric=False):
    prefix = "numeric_" if numeric else ""
    return 100 * ratio(rows, prefix + "errors", prefix + "characters")


def diar(rows, collar="collar0"):
    parts = [row[collar] for row in rows]
    total = sum(row["scored_s"] for row in parts)
    return [100 * sum(row[key] for row in parts) / total for key in ("confusion_s", "miss_s", "false_alarm_s")]


def pct(rows, metric=error):
    return f"{metric(rows):.2f}%" if rows else "—"


def table(head, rows):
    return "\n".join(" | ".join(["", *(str(cell) for cell in row), ""]).strip() for row in [
        head, ["---"] * len(head), *rows,
    ])


def asr_table(rows):
    out = []
    for model in ASR:
        models = select(rows, model=model)
        groups = [select(models, condition=condition) for condition in CONDITIONS] + [models]
        cells = [f"{pct(group)} / {pct(group, lambda rs: error(rs, True))}" for group in groups]
        out.append([LABELS[model], *cells, len(models)])
    return table(["モデル", "雑音なし", "会議室", "オンライン", "全体CER", "件数"], out)


def revision_asr_table(previous, current):
    def cases(data, model):
        return {(row["meeting"], row["condition"]): row
                for row in select(data["asr"], engine="qwen", model=model)}

    rows = []
    for model in CORE_ASR:
        old, new = cases(previous, model), cases(current, model)
        matched = sorted(old.keys() & new.keys())
        before = [old[key] for key in matched]
        after = [new[key] for key in matched]
        rows.append([
            LABELS[model], len(matched), pct(before), pct(after),
            f"{error(after) - error(before):+.2f}" if matched else "—",
            pct(before, lambda data: error(data, True)), pct(after, lambda data: error(data, True)),
        ])
    return table(["モデル", "共通条件", "改訂前CER", "改訂後CER", "差（ポイント）",
                  "改訂前・数詞正規化", "改訂後・数詞正規化"], rows)


def revision_ranking(previous, current, engine, models, model_key, metric):
    def grouped(rows, selected_engine):
        return {model: {(r["meeting"][:2], r["condition"]): r
                        for r in select(rows, engine=selected_engine, **{model_key: model})}
                for model in models}

    before, after = grouped(previous, "qwen"), grouped(current, engine)
    candidates = [m for m in models if before[m].keys() & after[m].keys()]
    shared = set.intersection(*(before[m].keys() & after[m].keys() for m in candidates)) if candidates else set()
    rows = []
    if shared:
        old = {m: metric([before[m][key] for key in shared]) for m in candidates}
        new = {m: metric([after[m][key] for key in shared]) for m in candidates}
        former_rank = {m: i for i, m in enumerate(sorted(old, key=old.get), 1)}
        rows = [
            [LABELS[m], len(shared), f"{old[m]:.2f}%", f"{new[m]:.2f}%", f"{new[m] - old[m]:+.2f}",
             former_rank[m], i]
            for i, m in enumerate(sorted(new, key=new.get), 1)
        ]
    return table(["モデル", "条件数", "第2版", "第3版", "差（ポイント）", "第2版順位", "第3版順位"], rows)


def diar_table(rows, details=False):
    out = []
    for model in DIARIZATION:
        for mode in MODES:
            cases = select(rows, model=model, mode=mode)
            if not cases:
                continue
            parts = diar(cases)
            count = Counter(r["predicted_speakers"] for r in cases)
            header = [LABELS[model], MODE_LABELS[mode]]
            if details:
                out.append([*header, " / ".join(f"{p:.2f}%" for p in parts), sum(
                            r["predicted_speakers"] == r["speakers"] for r in cases
                        ), ", ".join(f"{k}人×{v}" for k, v in sorted(count.items())),
                        len(cases)])
            else:
                out.append([*header, *[pct(select(cases, condition=c), lambda rs: sum(diar(rs))) for c in CONDITIONS],
                            f"{sum(parts):.2f}%", f"{sum(diar(cases, 'collar025')):.2f}%"])
    head = ["モデル", "人数"]
    if details:
        head += ["取違 / 見逃 / 誤検", "人数一致件数", "出力話者数（件数）", "件数"]
    else:
        head += ["雑音なし", "会議室", "オンライン", "全体DER", "DER 0.25秒"]
    return table(head, out)


def diar_count_table(rows):
    def cell(model, people):
        if model in ("sortformer", "sortformer-coreml") and people > 4:
            return "対象外"
        cases = select(rows, model=model, mode="estimate", speakers=people)
        if not cases:
            return "—"
        matching = sum(row["predicted_speakers"] == people for row in cases)
        return f"{sum(diar(cases)):.2f}% / {matching}/{len(cases)}"

    return table(["モデル", "3人", "4人", "5人", "6人"], [
        [LABELS[model], *(cell(model, count) for count in range(3, 7))]
        for model in DIARIZATION
    ])


def cpcer_table(rows, second):
    out = []
    for asr in ("whisper", second, *COHERE_ASR):
        if asr is None:
            continue
        for model in DIARIZATION:
            for mode in MODES:
                cases = select(rows, asr=asr, diar=model, mode=mode)
                if cases:
                    out.append([LABELS[asr], LABELS[model], MODE_LABELS[mode],
                                *[pct(select(cases, condition=c)) for c in CONDITIONS], pct(cases),
                                *[pct(select(cases, group=g)) for g in ("distinct", "similar")], len(cases)])
    return table(["ASR", "話者分離", "人数", "雑音なし", "会議室", "オンライン", "全体cpCER",
                  "区別しやすい組", "似た声を含む組", "件数"], out)


def room_noise_table(rows):
    def positives(cases):
        return f"{sum(r['characters'] > 0 for r in cases)}/{len(cases)}"
    return table(["モデル", "雑音なし", "会議室の雑音のみ", "オンライン"], [
        [LABELS[model], *[positives(select(rows, model=model, condition=c)) for c in CONDITIONS]]
        for model in ASR
    ])


def cohort_table(asr, dia):
    return table(["モデル", "区別しやすい組", "似た声を含む組"], [
        *[[LABELS[model], *[pct(select(asr, model=model, group=g)) for g in ("distinct", "similar")]]
          for model in ASR],
        *[[LABELS[model] + ("（人数推定）" if mode == "estimate" else f"（{MODE_LABELS[mode]}）"),
           *[pct(select(dia, model=model, mode=mode, group=g), lambda rs: sum(diar(rs)))
             for g in ("distinct", "similar")]]
          for model in DIARIZATION for mode in MODES
          if select(dia, model=model, mode=mode)],
    ])


def comparison(data, models, dataset, measure):
    def case_key(row):
        return row["meeting"], row["condition"], row.get("chunk_target_s")

    out = []
    for model in models:
        other = select(data[dataset], engine=SECONDARY, model=model)
        main = select(data[dataset], engine=PRIMARY, model=model)
        if dataset == "diar":
            other = select(other, mode="estimate")
            main = select(main, mode="estimate")
        comparable = {case_key(row) for row in other} & {case_key(row) for row in main}
        main = [row for row in main if case_key(row) in comparable]
        other = [row for row in other if case_key(row) in comparable]
        out.append([LABELS[model], pct(main, measure), pct(other, measure), len(other)])
    return table(["モデル", ENGINE_LABELS[PRIMARY], ENGINE_LABELS[SECONDARY], "条件数"], out)


def fleurs_table(data, synth):
    by_fleurs = {m: select(data["fleurs"], model=m) for m in CORE_ASR}
    by_synth = {m: select(synth, model=m) for m in CORE_ASR}
    expected = len({row["meeting"] for row in synth}) * len(CONDITIONS)
    common = [m for m in CORE_ASR if len(by_fleurs[m]) == 100 and len(by_synth[m]) == expected > 0]
    def ranks(groups):
        sorted_models = sorted(common, key=lambda m: error(groups[m]))
        return {m: rank for rank, m in enumerate(sorted_models, 1)}
    first, second = ranks(by_fleurs), ranks(by_synth)
    return table(["モデル", "FLEURS CER", "FLEURS 数詞正規化", "FLEURS 件数",
                  "FLEURS順位（共通）", f"{ENGINE_LABELS[PRIMARY]}順位（共通）"], [
        [LABELS[m], pct(by_fleurs[m]), pct(by_fleurs[m], lambda rs: error(rs, True)),
         len(by_fleurs[m]), first.get(m, "—"), second.get(m, "—")] for m in CORE_ASR
    ])


def sections(data):
    qasr = select(data["asr"], engine=PRIMARY)
    qdia = select(data["diar"], engine=PRIMARY)
    return {
        "corpus": table(["会議", "題材", "声の組", "話者数", "長さ・秒", "発話数", "重なり秒", "室内SNR"],
            [[r["engine"] + " " + r["id"], r["topic"], "区別しやすい" if r["group"] == "distinct" else "似た声あり",
              r["speaker_count"], f'{r["duration_s"]:.2f}', r["turn_count"], f'{r["overlap_s"]:.2f}',
              f'{r["room_snr_db"]} dB'] for r in data["meetings"]]),
        "asr": asr_table(qasr),
        "diar": diar_table(qdia),
        "diar_details": diar_table(qdia, details=True),
        "diar_counts": diar_count_table(qdia),
        "groups": cohort_table(qasr, qdia),
        "cpcer": cpcer_table(select(data["cpcer"], engine=PRIMARY), data["cpcer_second_asr"]),
        "noise": room_noise_table(select(data["hallucinations"], engine=PRIMARY)),
        "compare_asr": comparison(data, [m for m in CORE_ASR if m not in COHERE_ASR], "asr", error),
        "compare_diar": comparison(data, CORE_DIARIZATION, "diar", lambda rs: sum(diar(rs))),
        "fleurs": fleurs_table(data, qasr),
    }


def cpcer_panel(asr, cp, models, settings, include_modes=False):
    if not models:
        return None
    estimates = [(model, mode) for model, mode in settings
                 if all(select(cp, asr=asr_model, diar=model, mode=mode) for asr_model in models)]
    if not estimates:
        return None
    cases = set.intersection(*[
        {(r["meeting"], r["condition"]) for r in select(cp, asr=asr_model, diar=model, mode=mode)}
        for asr_model in models for model, mode in estimates
    ])
    if not cases:
        return None
    asr = [r for r in asr if (r["meeting"], r["condition"]) in cases]
    cp = [r for r in cp if (r["meeting"], r["condition"]) in cases]
    series = [("文字誤り率（CER）", [error(select(asr, model=m)) for m in models])]
    for model, mode in estimates:
        label = f"{FIGURE_LABELS[model]}・{MODE_LABELS[mode]}" if include_modes else f"話者付き（{FIGURE_LABELS[model]}）"
        series.append((label, [error(select(cp, asr=m, diar=model, mode=mode)) for m in models]))
    return models, series, len(cases)


def figures(data, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib import font_manager

    installed = set(font_manager.fontManager.get_font_names())
    font = next((name for name in ("Hiragino Sans", "Noto Sans CJK JP", "IPAexGothic") if name in installed),
                "sans-serif")
    plt.rcParams.update({"font.family": font, "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    files = []
    asr = select(data["asr"], engine=PRIMARY)
    cp = select(data["cpcer"], engine=PRIMARY)
    models = [m for m in ("whisper", data["cpcer_second_asr"]) if m and select(cp, asr=m, mode="estimate")]
    panels = [cpcer_panel(asr, cp, models, [(d, "estimate") for d in DIARIZATION])]
    cohere = [m for m in COHERE_ASR if select(cp, asr=m)]
    if cohere:
        settings = [(d, mode) for d in ("community", "sherpa-a") for mode in ("estimate", "oracle")]
        panels.append(cpcer_panel(asr, cp, [*models, *cohere], settings, include_modes=True))
    panels = [panel for panel in panels if panel is not None]
    if panels:
        fig, axes = plt.subplots(len(panels), 1, figsize=(10.0, 5.0 * len(panels)), layout="constrained", squeeze=False)
        colors = ["#246c94", "#bd672f", "#7c4b91", "#739031", "#a6485c", "#43796a", "#666e92", "#8b7353"]
        for ax, (models, series, number_of_cases) in zip(axes[:, 0], panels, strict=True):
            xs = np.arange(len(models))
            spacing = min(0.20, 0.84 / len(series))
            for i, ((label, values), color) in enumerate(zip(series, colors)):
                bars = ax.bar(xs + (i - (len(series) - 1) / 2) * spacing, values,
                              width=spacing * 0.90, color=color, label=label)
                ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
            ax.set_xticks(xs, [LABELS[m] for m in models], fontsize=9)
            ax.set_xlabel("音声認識モデル")
            ax.set_ylabel("文字誤り率（%）")
            ax.set_title(f"文字誤り率と話者付き文字誤り率（共通{number_of_cases}条件）")
            ax.set_xlim(-0.55, len(models) - 0.45)
            ax.set_ylim(0, max(v for _, values in series for v in values) * 1.38)
            ax.legend(frameon=False, ncol=2, loc="upper left")
            ax.grid(axis="y", alpha=0.2)
        fig.savefig(output / "cer-cpcer.png", dpi=180)
        plt.close(fig)
        files.append("cer-cpcer.png")

    dia = select(data["diar"], engine=PRIMARY, mode="estimate")
    plotted_diar = [m for m in DIARIZATION if select(dia, model=m)]
    cases = set.intersection(*[
        {(r["meeting"], r["condition"]) for r in select(dia, model=m)} for m in plotted_diar
    ]) if plotted_diar else set()
    if cases:
        dia = [r for r in dia if (r["meeting"], r["condition"]) in cases]
        fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
        xs = np.arange(len(plotted_diar))
        plotted = []
        for i, (partition, label, color) in enumerate((
            ("distinct", "区別しやすい組", "#246c94"),
            ("similar", "似た声を含む組", "#bd672f"),
        )):
            values = [sum(diar(rows)) if (rows := select(dia, model=m, group=partition)) else float("nan")
                      for m in plotted_diar]
            plotted.extend(value for value in values if np.isfinite(value))
            bars = ax.bar(xs + (i - 0.5) * 0.32, values, width=0.29, color=color, label=label)
            ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=10)
        axis_labels = {
            "nemotron-diar": "Nemotron-3\nDiarization",
            "sherpa-b": "sherpa-onnx\nWeSpeaker\nResNet34",
        }
        ax.set_xticks(xs, [axis_labels.get(m, FIGURE_LABELS[m].replace("／", "\n")) for m in plotted_diar],
                      fontsize=10)
        ax.set_xlabel("話者分離モデル")
        ax.set_ylabel("話者分離誤り率（DER、%）")
        ax.set_title(f"声の組ごとの話者分離誤り率（共通{len(cases)}条件）")
        ax.set_ylim(0, max(1, max(plotted)) * 1.28)
        ax.legend(frameon=False, loc="upper left")
        ax.grid(axis="y", alpha=0.2)
        fig.savefig(output / "der-voice-groups.png", dpi=180)
        plt.close(fig)
        files.append("der-voice-groups.png")
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--previous", type=Path, help="改訂前の集計JSON")
    args = parser.parse_args()
    data = json.loads(args.data.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    tables = sections(data)
    if args.previous:
        previous = json.loads(args.previous.read_text())
        if V3:
            tables["revision_asr"] = revision_ranking(previous["asr"], data["asr"], PRIMARY, ASR, "model", error)
            tables["revision_diar"] = revision_ranking(
                select(previous["diar"], mode="estimate"), select(data["diar"], mode="estimate"),
                PRIMARY, DIARIZATION, "model", lambda rows: sum(diar(rows)),
            )
            tables["revision_cpcer"] = revision_ranking(
                select(previous["cpcer"], mode="estimate", asr="whisper"),
                select(data["cpcer"], mode="estimate", asr="whisper"),
                PRIMARY, DIARIZATION, "diar", error,
            )
        else:
            tables["revision_asr"] = revision_asr_table(previous, data)
    (args.output / "tables.json").write_text(json.dumps(tables, ensure_ascii=False, indent=2))
    (args.output / "hallucinations.json").write_text(json.dumps(
        [row for row in data["hallucinations"] if row["characters"]],
        ensure_ascii=False, indent=2,
    ))
    (args.output / "reading-flags.json").write_text(json.dumps({
        "flagged": {
            engine: [
                row for row in rows
                if row["both_large"] or row["name_only"]
                or any(any(terms.values()) for terms in row.get("entity_mismatches", {}).values())
            ]
            for engine, rows in data["readings"].items()
        },
        "repairs": data["repairs"],
        "manual_reviews": data["reviews"],
    }, ensure_ascii=False, indent=2))
    print(json.dumps(figures(data, args.output)))
