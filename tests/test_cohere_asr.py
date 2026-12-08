import sys
from types import ModuleType, SimpleNamespace

from matplotlib.axes import Axes

from bench import benchmark_tables
from bench.collect_benchmark import cpcer_recognizers, fleurs_result
from bench.evaluate import load_cohere_runner
from bench.run_benchmark import chunk_seconds


def test_cohere_uses_japanese_verbatim_and_lets_mlx_chunk(tmp_path, monkeypatch):
    generated = []

    def generate(path, **options):
        generated.append((path, options))
        return SimpleNamespace(text="えっと、はい。")

    core = ModuleType("mlx.core")
    core.get_peak_memory = lambda: 123
    stt = ModuleType("mlx_audio.stt")
    stt.load = lambda path: SimpleNamespace(generate=generate)
    mlx = ModuleType("mlx")
    mlx.core = core
    for name, module in (("mlx", mlx), ("mlx.core", core), ("mlx_audio.stt", stt)):
        monkeypatch.setitem(sys.modules, name, module)

    runner = load_cohere_runner(tmp_path)
    assert runner(tmp_path / "audio.wav") == {"text": "えっと、はい。", "mlx_peak_bytes": 123}
    assert generated == [(str(tmp_path / "audio.wav"), {
        "language": "ja", "transcript_mode": "verbatim", "word_timestamps": False,
    })]
    assert chunk_seconds("cohere", "meetings", "voxcpm") is None


def test_cohere_cpcer_limits_new_combinations_to_the_public_meetings():
    models = {"whisper", "qwen17", "cohere", "cohere-nano"}
    reference = ["whisper", "qwen17"]
    assert cpcer_recognizers(models, "qwen17", True, "sherpa-a", "oracle") == [*reference, "cohere", "cohere-nano"]
    assert cpcer_recognizers(models, "qwen17", True, "community", "estimate") == [*reference, "cohere", "cohere-nano"]
    assert cpcer_recognizers(models, "qwen17", True, "community", "hybrid") == reference
    assert cpcer_recognizers(models, "qwen17", True, "sherpa-b", "oracle") == reference
    assert cpcer_recognizers(models, "qwen17", False, "community", "estimate") == reference


def test_fleurs_finds_primary_and_archived_records(tmp_path):
    filename = "sample.wav"
    for engine, name in (("voxcpm", "cohere"), ("qwen", "whisper")):
        folder = tmp_path / "runs" / engine / "fleurs" / name
        folder.mkdir(parents=True)
        (folder / "sample.json").write_text('{"text":"はい"}')
        assert fleurs_result(tmp_path, "voxcpm", name, filename) == {"text": "はい"}


def test_cpcer_figure_adds_cohere_panel_without_removing_legacy_pairs(tmp_path, monkeypatch):
    axes_labels = []
    set_xticks = Axes.set_xticks

    def labels(self, ticks, values, **kwargs):
        axes_labels.append(list(values))
        return set_xticks(self, ticks, values, **kwargs)

    monkeypatch.setattr(Axes, "set_xticks", labels)
    monkeypatch.setattr(benchmark_tables, "PRIMARY", "voxcpm")
    case = {"engine": "voxcpm", "meeting": "01-progress", "condition": "clean",
            "errors": 10, "characters": 100}
    models = ("whisper", "qwen17", "cohere", "cohere-nano")
    pairs = [("community", "estimate"), ("community", "oracle"),
             ("sherpa-a", "estimate"), ("sherpa-a", "oracle")]
    data = {
        "cpcer_second_asr": "qwen17", "diar": [],
        "asr": [{**case, "model": model} for model in models],
        "cpcer": [{**case, "asr": model, "diar": diar, "mode": mode}
                  for model in models for diar, mode in pairs],
    }
    assert benchmark_tables.figures(data, tmp_path) == ["cer-cpcer.png"]
    assert axes_labels == [[benchmark_tables.LABELS[m] for m in models[:2]],
                           [benchmark_tables.LABELS[m] for m in models]]
