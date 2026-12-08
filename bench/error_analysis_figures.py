"""発話別CERと文字誤りの内訳を記事用PNGにする。"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np

from bench.error_analysis import MODELS, TYPES

PAGE, INK, MUTED, GRID = "#FAFBFD", "#172740", "#4B5F72", "#D9E1E9"


def canvas(height, title, subtitle):
    fig = plt.figure(figsize=(10, height), dpi=160)
    fig.text(.07, .94, title, fontsize=19, weight="bold", va="top")
    fig.text(.07, .86, subtitle, fontsize=10, color=MUTED, va="top")
    return fig


def save(fig, target):
    fig.savefig(target, facecolor=PAGE)
    plt.close(fig)


def turn_heatmap(groups, target):
    fig = canvas(5.3, "発話の種類ごとの文字誤り率", "VoxCPM2の10会議 × 3音条件 ／ CER（%）")
    ax = fig.add_axes((.286, .19, .56, .55))
    counts = []
    rows = []
    for kind in TYPES:
        selected = [[r for r in items if kind in r["types"]] for items in groups]
        counts.append(len(selected[0]))
        rows.append([100 * sum(r["errors"] for r in items) / sum(r["characters"] for r in items)
                     for items in selected])
    palette = plt.get_cmap("YlGnBu")
    scale = PowerNorm(gamma=.62, vmin=0, vmax=55)
    image = ax.imshow(rows, cmap=palette, norm=scale, aspect="auto")
    ax.set_xticks(range(len(MODELS)), list(MODELS.values()))
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(TYPES)), [f"{label}（{count}件）" for label, count in zip(TYPES.values(), counts, strict=True)])
    ax.tick_params(length=0, pad=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i, row in enumerate(rows):
        for j, score in enumerate(row):
            r, g, b, _ = palette(scale(score))
            luminance = .2126*r + .7152*g + .0722*b
            ax.text(j, i, f"{score:.1f}", ha="center", va="center", color="white" if luminance < .49 else INK, weight="bold")
    bar = fig.colorbar(image, cax=fig.add_axes((.885, .19, .016, .55)), ticks=[0, 5, 10, 20, 35, 50])
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, pad=5)
    fig.text(.07, .079, "発話の種類は重複する。短い発話は正解文字数が少ないため、数文字の脱落でもCERが上がる。",
             fontsize=8.8, color=MUTED)
    save(fig, target)


def operations_bars(groups, target):
    fig = canvas(4.7, "文字誤りの内訳", "VoxCPM2の10会議 × 3音条件 ／ 正解文字数に対する割合")
    ax = fig.add_axes((.24, .23, .69, .53))
    points = range(len(MODELS))
    left = np.zeros(len(MODELS))
    chars = [sum(r["characters"] for r in rows) for rows in groups]
    for op, label, color in (("S", "置換", "#286699"), ("D", "削除", "#BA5E26"), ("I", "挿入", "#427964")):
        heights = [100 * sum(r["operations"][op] for r in rows) / n for rows, n in zip(groups, chars, strict=True)]
        ax.barh(points, heights, left=left, label=label, height=.58, color=color)
        left += heights
    for i, value in enumerate(left):
        ax.text(value+.12, i, f"{value:.2f}%", va="center", fontsize=9, weight="bold")
    ax.set_yticks(points, list(MODELS.values()))
    ax.set(xlim=(0, max(left) + 1), xlabel="正解文字数に対する誤り（%）")
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=8)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.legend(frameon=False, ncols=3, loc="upper left", bbox_to_anchor=(0, -.24))
    save(fig, target)


def figures(rows, target):
    groups = [[row for row in rows if row["model"] == model] for model in MODELS]
    target.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": ["Hiragino Sans", "DejaVu Sans"], "font.size": 10,
                         "figure.facecolor": PAGE, "axes.facecolor": PAGE, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED}):
        turn_heatmap(groups, target / "article-error-turn-types.png")
        operations_bars(groups, target / "article-error-operations.png")
