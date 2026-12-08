from matplotlib.axes import Axes
from matplotlib.figure import Figure

from bench.benchmark_tables import DIARIZATION, asr_table, comparison, diar_count_table, error, figures, revision_asr_table
from bench.benchmark_tables import revision_ranking


def test_comparison_matches_input_conditions_and_chunk_settings():
    def case(engine, condition, target, errors):
        return {
            "model": "reazon", "meeting": "01-progress", "engine": engine,
            "condition": condition, "chunk_target_s": target,
            "errors": errors, "characters": 100,
        }

    data = {"asr": [
        case("qwen", "clean", 8, 10),
        case("irodori", "clean", None, 70),
        case("qwen", "room", 8, 20),
        case("irodori", "room", 8, 30),
    ]}
    assert comparison(data, ["reazon"], "asr", error).splitlines()[-1] == (
        "| ReazonSpeech NeMo v2 | 20.00% | 30.00% | 1 |"
    )


def test_revision_comparison_uses_only_paired_qwen_conditions():
    def case(condition, errors, characters, engine="qwen"):
        return {"engine": engine, "meeting": "01-progress", "model": "whisper",
                "condition": condition, "errors": errors, "characters": characters,
                "numeric_errors": errors, "numeric_characters": characters}

    old = {"asr": [case("clean", 20, 100), case("room", 50, 100), case("room", 90, 100, "irodori")]}
    new = {"asr": [case("clean", 12, 80), case("online", 60, 100), case("room", 99, 100, "irodori")]}
    assert "| Whisper large-v3-turbo | 1 | 20.00% | 15.00% | -5.00 | 20.00% | 15.00% |" in revision_asr_table(old, new)


def test_revision_ranks_match_meeting_design_after_topic_and_engine_change():
    def case(engine, meeting, model, errors):
        return {"engine": engine, "meeting": meeting, "condition": "clean",
                "model": model, "errors": errors, "characters": 100}

    old = [case("qwen", "02-planning", "whisper", 8),
           case("qwen", "02-planning", "kotoba", 20)]
    new = [case("voxcpm", "02-retro", "whisper", 11),
           case("voxcpm", "02-retro", "kotoba", 6),
           case("qwen", "02-retro", "whisper", 1)]
    result = revision_ranking(old, new, "voxcpm", ("whisper", "kotoba"), "model", error)
    assert "| Kotoba Whisper v2.2 | 1 | 20.00% | 6.00% | -14.00 | 2 | 1 |" in result
    assert "| Whisper large-v3-turbo | 1 | 8.00% | 11.00% | +3.00 | 1 | 2 |" in result


def test_asr_table_includes_numeric_normalization_in_the_total():
    base = {"model": "whisper", "processing_s": 1, "audio_s": 10, "peak_bytes": 0}
    clean = {**base, "condition": "clean", "errors": 10, "characters": 100,
             "numeric_errors": 5, "numeric_characters": 100}
    room = {**base, "condition": "room", "errors": 10, "characters": 50,
            "numeric_errors": 4, "numeric_characters": 50}
    result = asr_table([clean, room])
    assert "| 13.33% / 6.00% | 2 |" in result
    assert "ピークGiB" not in result
    assert "処理秒/音声秒" not in result


def test_diarization_count_table_marks_sortformer_out_of_scope_above_four():
    assert "| Sortformer v2 | — | — | 対象外 | 対象外 |" in diar_count_table([])


def test_cpcer_figure_plots_the_fourth_diarization_model(tmp_path, monkeypatch):
    labels = []
    titles = []
    bar = Axes.bar
    set_title = Axes.set_title

    def record(self, *args, **kwargs):
        labels.append(kwargs["label"])
        return bar(self, *args, **kwargs)

    def record_title(self, title, *args, **kwargs):
        titles.append(title)
        return set_title(self, title, *args, **kwargs)

    monkeypatch.setattr(Axes, "bar", record)
    monkeypatch.setattr(Axes, "set_title", record_title)
    case = {"engine": "qwen", "meeting": "01-progress", "condition": "clean",
            "errors": 10, "characters": 100}
    data = {
        "cpcer_second_asr": None,
        "asr": [{**case, "model": "whisper"}],
        "cpcer": [
            {**case, "mode": "estimate", "asr": "whisper", "diar": model}
            for model in ("community", "pyannote31", "sortformer", "nemotron-diar")
        ],
        "diar": [{
            **case, "mode": "estimate", "model": "nemotron-diar", "group": "similar",
            "collar0": {"scored_s": 10, "confusion_s": 1, "miss_s": 1, "false_alarm_s": 1},
        }],
    }
    assert figures(data, tmp_path) == ["cer-cpcer.png", "der-voice-groups.png"]
    assert "話者付き（Nemotron-3-Diarization）" in labels
    assert "似た声を含む組" in labels
    assert titles == [
        "文字誤り率と話者付き文字誤り率（共通1条件）",
        "声の組ごとの話者分離誤り率（共通1条件）",
    ]


def test_voice_group_figure_model_labels_are_readable_with_all_candidates(tmp_path, monkeypatch):
    def check_labels(fig, *_args, **_kwargs):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        labels = fig.axes[0].get_xticklabels()
        widths = [label.get_window_extent(renderer) for label in labels]
        assert len(widths) == len(DIARIZATION)
        assert all(left.x1 < right.x0 for left, right in zip(widths, widths[1:]))

    monkeypatch.setattr(Figure, "savefig", check_labels)
    data = {"cpcer_second_asr": None, "asr": [], "cpcer": [], "diar": [
        {"engine": "qwen", "mode": "estimate", "model": model,
         "meeting": group, "condition": "clean", "group": group,
         "collar0": {"scored_s": 10, "confusion_s": 1, "miss_s": 1, "false_alarm_s": 1}}
        for model in DIARIZATION for group in ("distinct", "similar")
    ]}
    assert figures(data, tmp_path) == ["der-voice-groups.png"]
