import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from article_figures import load_data, make_figures

ROOT = Path(__file__).parent / "deliverables"
data = load_data(ROOT)
assert {key: round(value, 2) for key, value in data["asr"].items()} == {
    "whisper-coreml": 4.07, "whisper": 4.91, "qwen17": 5.44, "apple-speech": 6.79,
    "parakeet-coreml": 6.98, "qwen06": 7.43, "parakeet": 11.21, "nemotron-asr": 11.88,
    "kotoba": 10.89, "reazon": 11.17,
    "cohere": 3.44, "cohere-nano": 3.93,
}
assert {key: round(value, 2) for key, value in data["diar"].items()} == {
    "community": 29.86, "pyannote31": 33.40, "sortformer": 45.60,
    "nemotron-diar": 47.01, "sherpa-a": 25.21, "sherpa-b": 45.14, "sortformer-coreml": 43.86,
}
assert {model: [round(value, 2) for value in vals] for model, vals in data["cpcer"].items()} == {
    "sherpa-a": [25.13, 13.72, 46.24], "community": [26.85, 14.19, 45.39],
}
assert {key: (round(x, 2), round(y, 2)) for key, (x, y) in data["stream"].items()} == {
    "apple-speech": (10.08, 7.20), "nemotron-asr": (0.56, 12.05), "whisper": (12.85, 13.66),
    "whisper-coreml": (42.41, 20.00), "parakeet-coreml": (11.68, 7.64), "parakeet": (12.37, 9.75),
    "qwen06": (13.53, 10.62), "qwen17": (18.27, 6.46),
    "kotoba": (12.77, 34.84), "reazon": (9.84, 32.67),
    "cohere": (12.02, 4.72), "cohere-nano": (11.64, 5.59),
}
assert {model: (round(der, 2), round(offline, 2), round(delay, 2), method)
        for model, (der, offline, delay, method) in data["stream_diar"].items()} == {
    "nemotron-diar": (49.79, 45.45, 0.49, "native"),
    "sortformer": (41.73, 23.95, 12.24, "native"),
    "community": (50.39, 29.65, 25.39, "buffered"),
    "pyannote31": (39.76, 29.35, 25.93, "buffered"),
    "sherpa-a": (38.54, 22.96, 18.46, "buffered"),
    "sherpa-b": (48.71, 41.01, 18.40, "buffered"),
    "sortformer-coreml": (32.14, 20.36, 0.98, "native"),
}
assert {model: (round(der, 2), round(cpcer, 2))
        for model, (der, cpcer) in data["diar_errors"].items()} == {
    "sherpa-a": (25.21, 27.98), "community": (29.86, 30.66), "pyannote31": (33.40, 38.65),
    "sortformer-coreml": (43.86, 64.76), "sherpa-b": (45.14, 71.39), "sortformer": (45.60, 65.56),
    "nemotron-diar": (47.01, 65.48),
}
assert round(data["cer_3_4"], 2) == 5.17
assert data["counts"] == (30, 18)
offline = json.loads((ROOT / "practical-results.json").read_text())["offline"]
assert data["minutes"] == {
    model: offline[model]["processing_s"] / offline[model]["audio_s"] * 60
    for model in (*data["asr"], *data["diar"])
}
with TemporaryDirectory() as directory:
    target = Path(directory)
    make_figures(data, target)
    assert {path.name for path in target.glob("*.png")} == {
        "article-tradeoffs.png", "article-asr-bars.png", "article-diar-count.png",
        "article-diar-errors.png", "article-streaming.png", "article-streaming-diar.png",
    }
    with Image.open(target / "article-streaming.png") as asr, Image.open(target / "article-streaming-diar.png") as diar:
        assert diar.size == asr.size == (1600, 832)
    for path in sorted(target.glob("*.png")):
        with Image.open(path) as image:
            assert image.size[0] == 1600 and image.getpixel((0, 0))[3] == 255, path.name
            assert image.getbbox() == (0, 0, *image.size)
            print(path.name, image.size)
