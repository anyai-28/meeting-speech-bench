import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator

from bench.benchmark_tables import diar as diar_parts, error, select
from bench.run_streaming import STREAM_DIAR


CORE_ML = {"apple-speech", "whisper-coreml", "parakeet-coreml", "sortformer-coreml"}
NATIVE = {"apple-speech", "nemotron-asr"}
NAMES = {
    "whisper": "Whisper（MLX）", "whisper-coreml": "WhisperKit",
    "apple-speech": "Apple標準", "parakeet-coreml": "Parakeet（FluidAudio）",
    "qwen06": "Qwen3-ASR 0.6B", "qwen17": "Qwen3-ASR 1.7B",
    "parakeet": "Parakeet（NVIDIA）", "nemotron-asr": "Nemotron ASR（NVIDIA）",
    "kotoba": "Kotoba Whisper v2.2", "reazon": "ReazonSpeech NeMo v2",
    "cohere": "Cohere 2（2B）", "cohere-nano": "Cohere 2 Nano",
    "sortformer": "Sortformer v2（NeMo）", "sortformer-coreml": "Sortformer v2（FluidAudio）",
    "nemotron-diar": "Nemotron-3-Diarization", "community": "Community-1", "pyannote31": "pyannote 3.1",
    "sherpa-a": "sherpa-onnx＋ERes2Net", "sherpa-b": "sherpa-onnx＋WeSpeaker",
}
LONG_NAMES = {
    "whisper": "Whisper large-v3-turbo（MLX）", "whisper-coreml": "Whisper large-v3-turbo（WhisperKit）",
    "apple-speech": "Apple標準（SpeechTranscriber）", "parakeet-coreml": "Parakeet JA（FluidAudio）",
    "parakeet": "Parakeet JA（NVIDIA）", "nemotron-asr": "Nemotron 3.5 ASR Streaming 0.6B（NVIDIA）",
    "cohere": "Cohere Transcribe 2（2B）", "cohere-nano": "Cohere Transcribe 2 Nano（450M）",
}
DIAR_NAMES = {
    "community": "pyannote Community-1",
    "sherpa-b": "sherpa-onnx＋WeSpeaker ResNet34",
    "sortformer-coreml": "Streaming Sortformer v2（FluidAudio 版）",
    "sortformer": "Streaming Sortformer v2（NeMo 版）",
}
PAGE, INK, MUTED, GRID = "#FAFBFD", "#14253C", "#47596C", "#D9E1E9"
BLUE, OCHRE = "#25649C", "#A44D13"
TRADE_LABEL_OFFSETS = {
    "whisper": (-12, -13), "whisper-coreml": (8, -3), "apple-speech": (10, -11),
    "parakeet-coreml": (9, 10), "parakeet": (-12, 9), "nemotron-asr": (-12, 12),
    "qwen06": (-12, 19), "qwen17": (14, 11), "kotoba": (-9, -19), "reazon": (51, -16),
    "cohere": (9, 2), "cohere-nano": (-12, 13),
    "sortformer": (10, 12), "sortformer-coreml": (9, -17), "nemotron-diar": (3, 21),
    "community": (-10, 10), "pyannote31": (-10, 10), "sherpa-a": (-9, 10), "sherpa-b": (40, -15),
}


def load_data(root):
    practical = json.loads((root / "practical-results.json").read_text())
    results = json.loads((root / "results.json").read_text())
    (_, asr_count, asr), (_, diar_count, diar), _ = practical["accuracy"]
    stream = {r["model"]: (r["median"], r["error"]) for r in practical["streaming"]
              if r["model"] in asr and r["method"] == ("native" if r["model"] in NATIVE else "buffered")}
    stream_rows = json.loads((root / "streaming-results.json").read_text())["rows"]
    stream_diar = {}
    for model in STREAM_DIAR:
        samples = select(stream_rows, model=model)
        der = sum(diar_parts(samples, "der"))
        offline_der = sum(diar_parts(samples, "offline_der"))
        delay = median(value for row in samples for value in row["delays_s"])
        stream_diar[model] = der, offline_der, delay, samples[0]["method"]
    cpcer = {}
    for model in ("sherpa-a", "community"):
        groups = [select(results["cpcer"], engine="voxcpm", asr="whisper", diar=model, mode=mode)
                  for mode in ("estimate", "oracle", "hybrid")]
        assert all(len(group) == asr_count for group in groups)
        cpcer[model] = [error(group) for group in groups]
    asr_3_4 = [r for r in select(results["asr"], engine="voxcpm", model="whisper")
               if 3 <= r["speakers"] <= 4]
    cases = {(r["meeting"], r["condition"]) for r in asr_3_4}
    assert len(cases) == len(asr_3_4) == diar_count
    diar_errors = {}
    for model in diar:
        der_rows = [r for r in select(results["diar"], engine="voxcpm", mode="estimate", model=model)
                    if (r["meeting"], r["condition"]) in cases]
        cpcer_rows = [r for r in select(results["cpcer"], engine="voxcpm", mode="estimate", asr="whisper", diar=model)
                      if (r["meeting"], r["condition"]) in cases]
        for rows in (der_rows, cpcer_rows):
            assert len(rows) == diar_count and {(r["meeting"], r["condition"]) for r in rows} == cases
        diar_errors[model] = sum(diar_parts(der_rows)), error(cpcer_rows)
    minutes = {model: r["processing_s"] / r["audio_s"] * 60
               for model, r in practical["offline"].items() if model in asr or model in diar}
    return dict(asr=asr, diar=diar, cpcer=cpcer, diar_errors=diar_errors, cer_3_4=error(asr_3_4),
                minutes=minutes, stream=stream, stream_diar=stream_diar, counts=(asr_count, diar_count))


def color(model):
    return OCHRE if model in CORE_ML else BLUE


def canvas(height, title, subtitle):
    fig = plt.figure(figsize=(10, height), dpi=160)
    fig.text(.07, .937, title, size=19, weight="bold", va="top")
    fig.text(.07, .872, subtitle, size=10, color=MUTED, va="top")
    return fig


def style(axis, grid="y"):
    axis.grid(axis=grid, color=GRID, linewidth=.8)
    axis.tick_params(length=0, pad=6)
    axis.set_axisbelow(True)
    for name, spine in axis.spines.items():
        if name in ("top", "right"):
            spine.set_visible(False)
        spine.set_color(GRID)


def save(fig, target, name):
    fig.savefig(target / f"article-{name}.png", facecolor=PAGE)
    plt.close(fig)


def tradeoffs(data, target):
    asr_count, diar_count = data["counts"]
    fig = canvas(6.1, "日本語会議での速度と精度",
                 "事後処理の誤り率と、共通の59.94秒の抜粋から換算した処理時間")
    for left, key, title, limits in (
        (.081, "asr", f"文字起こし（CER） ／ {asr_count}件", (2.5, 13.8)),
        (.573, "diar", f"話者分離（DER） ／ 3〜4人の会議{diar_count}件", (21, 54)),
    ):
        ax = fig.add_axes((left, .24, .39, .53))
        ax.set_title(title, loc="left", pad=12, size=12, weight="bold")
        ax.set(xscale="log", xlim=(.085, 70), ylim=limits, ylabel="誤り率（%）")
        ax.set_xticks([.1, .3, 1, 3, 10, 30, 60])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.tick_params(axis="x", which="minor", bottom=False)
        style(ax, "both")
        for model, y in data[key].items():
            x = data["minutes"][model]
            ax.scatter(x, y, s=48, c=color(model), linewidth=.9, edgecolor=PAGE, zorder=3)
            dx, dy = TRADE_LABEL_OFFSETS[model]
            alignment = "left" if dx > 0 else "right"
            if model in {"reazon", "sherpa-b"}:
                alignment = "center"
            ax.annotate(NAMES[model], (x, y), xytext=(dx, dy), textcoords="offset points",
                        va="center", ha=alignment, fontsize=8.8,
                        arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": .65,
                                    "shrinkA": 2, "shrinkB": 3.5},
                        bbox={"facecolor": PAGE, "edgecolor": "none", "pad": .25}, zorder=4)
        ax.text(.02, .04, "左下ほど速くて正確", transform=ax.transAxes, color=MUTED, size=8.5)
    fig.text(.52, .125, "1時間の会議を処理するのにかかる時間（分）", ha="center", size=10)
    handles = [plt.Line2D([], [], marker="o", color=c, linestyle="none", markersize=6, label=label)
               for c, label in ((OCHRE, "Apple標準・Core ML"), (BLUE, "その他の実行系"))]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.52, .035), ncol=2, frameon=False)
    save(fig, target, "tradeoffs")


def asr_bars(data, target):
    fig = canvas(6.15, "事後の文字誤り率", "VoxCPM2の10会議 × 3音条件 ／ 全体CER（30条件）")
    ax = fig.add_axes((.399, .16, .535, .62))
    ordered = sorted(data["asr"], key=data["asr"].get)
    values = [data["asr"][model] for model in ordered]
    bars = ax.barh(range(len(ordered)), values, color=[color(m) for m in ordered], height=.60)
    ax.set_yticks(range(len(ordered)), [LONG_NAMES.get(m, NAMES[m]) for m in ordered], fontsize=9.5)
    ax.invert_yaxis()
    ax.bar_label(bars, [f"{v:.2f}%" for v in values], padding=5, size=10, weight="bold")
    ax.set(xlabel="文字誤り率（%）", xlim=(0, 13.2))
    ax.xaxis.set_major_locator(MultipleLocator(2))
    style(ax, "x")
    for index, text in enumerate(ax.get_yticklabels()):
        if ordered[index] in CORE_ML:
            text.set_color(OCHRE)
    fig.text(.07, .051, "橙色   Apple標準・Core ML", color=OCHRE, size=9)
    fig.text(.30, .051, "青色   その他の実行系", color=BLUE, size=9)
    save(fig, target, "asr-bars")


def diar_count(data, target):
    fig = canvas(4.9, "話者数の渡し方と文字起こしの精度", "Whisper large-v3-turbo（MLX）と組み合わせた全体cpCER ／ 共通30条件")
    ax = fig.add_axes((.088, .19, .85, .57))
    width = .29
    for offset, (model, values), shade in zip((-.17, .17), data["cpcer"].items(), (BLUE, OCHRE), strict=True):
        bars = ax.bar([i + offset for i in range(3)], values, width, color=shade, label=NAMES[model])
        ax.bar_label(bars, [f"{v:.2f}%" for v in values], padding=5, size=10, weight="bold")
    ax.set_xticks(range(3), ["人数を推定", "正しい人数を渡す", "Nemotronの推定人数を渡す"])
    ax.set(xlim=(-.52, 2.52), ylim=(0, 54), ylabel="話者付き文字誤り率（%）")
    style(ax)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.13), ncol=2, frameon=False, borderaxespad=0)
    save(fig, target, "diar-count")


def diar_errors(data, target):
    _, count = data["counts"]
    fig = canvas(5.75, "話者分離の誤りと、文字起こしと組み合わせたときの誤り",
                 f"VoxCPM2の3〜4人の会議{count}件 ／ 人数はモデルが推定 ／ 文字起こしは Whisper large-v3-turbo（MLX 版）")
    ax = fig.add_axes((.34, .20, .60, .57))
    errors = data["diar_errors"]
    ordered = sorted(errors, key=lambda model: errors[model][0])
    for index, (label, shade) in enumerate((
        ("話者分離誤り率（DER）", BLUE), ("話者付き文字誤り率（cpCER）", OCHRE),
    )):
        values = [errors[model][index] for model in ordered]
        bars = ax.barh([i + (index - .5) * .36 for i in range(len(ordered))],
                       values, height=.30, color=shade, label=label)
        ax.bar_label(bars, fmt="%.2f%%", padding=5, size=9.5, weight="bold")
    ax.set_yticks(range(len(ordered)), [DIAR_NAMES.get(model, NAMES[model]) for model in ordered], fontsize=9.5)
    ax.invert_yaxis()
    ax.set(xlabel="誤り率（%）", xlim=(0, 80))
    ax.xaxis.set_major_locator(MultipleLocator(10))
    style(ax, "x")
    baseline = data["cer_3_4"]
    ax.axvline(baseline, color=INK, linestyle="--", linewidth=1.15)
    ax.annotate(f"話者を見ない文字誤り率 {baseline:.1f}%", (baseline, 1), xycoords=ax.get_xaxis_transform(),
                xytext=(0, 8), textcoords="offset points", ha="left", va="bottom", color=MUTED, size=9)
    fig.legend(loc="lower center", bbox_to_anchor=(.64, .029), ncol=2, frameon=False)
    save(fig, target, "diar-errors")


def streaming(data, target):
    fig = canvas(5.2, "逐次文字起こしの精度と確定の遅れ", "同じ4つの会議抜粋で比較 ／ ◆ ネイティブ方式   ● 共通バッファ方式")
    ax = fig.add_axes((.088, .194, .85, .61))
    ax.set(xlim=(-1.0, 47), ylim=(2.0, 39), xlabel="確定までの遅れ・中央値（秒）", ylabel="逐次CER（%）")
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.yaxis.set_major_locator(MultipleLocator(5))
    style(ax, "both")
    for model, (x, y) in data["stream"].items():
        point_size = 49 if model in {"cohere", "cohere-nano"} else 72
        ax.scatter(x, y, marker="D" if model in NATIVE else "o", color=color(model), s=point_size, zorder=3)
        if model == "parakeet":
            ax.annotate(NAMES[model], (x, y), xytext=(24, -2), textcoords="offset points",
                        fontsize=9.5, va="center",
                        arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": .65, "shrinkB": 5})
            continue
        if model == "cohere-nano":
            ax.annotate(NAMES[model], (x, y), xytext=(-10, 0), textcoords="offset points",
                        fontsize=9.5, va="center", ha="right",
                        arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": .65, "shrinkB": 4})
            continue
        right = model not in {"whisper-coreml", "parakeet-coreml", "reazon", "apple-speech", "cohere"}
        above = model not in {"qwen17", "cohere"}
        offsets = {"apple-speech": (-9, -3), "cohere": (-10, -4)}
        ax.annotate(NAMES[model], (x, y), xytext=offsets.get(model, (8 if right else -8, 8 if above else -9)),
                    textcoords="offset points", fontsize=9.5, ha="left" if right else "right",
                    va="bottom" if above else "top")
    fig.text(.07, .05, "Nemotron ASRの遅れは、最終結果に残った文字が最初に表示されるまでの時間。",
             color=MUTED, size=9)
    save(fig, target, "streaming")


def streaming_diar(data, target):
    fig = canvas(5.2, "逐次話者分離の精度と確定の遅れ",
                 "会議冒頭の抜粋4本で比較 ／ Sortformerは最大4人のため3〜4人の2本 ／ ◆ ネイティブ方式   ● 共通バッファ方式")
    ax = fig.add_axes((.088, .194, .85, .61))
    ax.set(xlim=(-1, 32), ylim=(17, 56), xlabel="確定までの遅れ・中央値（秒）", ylabel="逐次DER（%）")
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.yaxis.set_major_locator(MultipleLocator(5))
    style(ax, "both")
    offsets = {
        "nemotron-diar": (8, 8), "sortformer": (-8, 8), "community": (8, 8),
        "pyannote31": (8, 8), "sherpa-a": (6, -7), "sherpa-b": (-8, 8),
        "sortformer-coreml": (8, 8),
    }
    for model, (der, offline_der, delay, method) in data["stream_diar"].items():
        shade = color(model)
        marker = "D" if method == "native" else "o"
        ax.vlines(delay, offline_der, der, color=shade, alpha=.55, linewidth=.8, zorder=2)
        ax.scatter(delay, offline_der, marker=marker, facecolor="white", edgecolor=shade,
                   s=27, linewidth=1, zorder=3)
        ax.scatter(delay, der, marker=marker, color=shade, s=72, zorder=3)
        dx, dy = offsets[model]
        ax.annotate(DIAR_NAMES.get(model, NAMES[model]), (delay, der), xytext=(dx, dy),
                    textcoords="offset points", fontsize=9.5, ha="left" if dx > 0 else "right",
                    va="bottom" if dy > 0 else "top")
    offline_handle = plt.Line2D([], [], marker="o", linestyle="none", markerfacecolor="white",
                                markeredgecolor=MUTED, markersize=5, label="白抜き＝同じ抜粋を事後処理した値")
    fig.legend(handles=[offline_handle], loc="lower left", bbox_to_anchor=(.07, .039), frameon=False,
               borderaxespad=0, borderpad=0, handletextpad=.35, fontsize=9, labelcolor=MUTED)
    save(fig, target, "streaming-diar")


def make_figures(data, target):
    target.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": ["Hiragino Sans", "DejaVu Sans"], "font.size": 9.5,
                         "figure.facecolor": PAGE, "axes.facecolor": PAGE, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED}):
        for figure in (tradeoffs, asr_bars, diar_count, diar_errors, streaming, streaming_diar):
            figure(data, target)


if __name__ == "__main__":
    root = Path(__file__).parent / "deliverables"
    make_figures(load_data(root), root / "article")
