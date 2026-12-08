from pathlib import Path
from types import SimpleNamespace

from bench.sherpa_diarization import settings


def test_sherpa_comparisons_vary_only_embedding_and_requested_cluster_count():
    names = (
        "OfflineSpeakerDiarizationConfig",
        "OfflineSpeakerSegmentationModelConfig",
        "OfflineSpeakerSegmentationPyannoteModelConfig",
        "SpeakerEmbeddingExtractorConfig",
        "FastClusteringConfig",
    )
    library = SimpleNamespace(**dict.fromkeys(names, dict))
    a = settings(library, Path("models"), "A", None)
    b = settings(library, Path("models"), "B", 6)
    assert a["embedding"]["model"].endswith("3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx")
    assert b["embedding"]["model"].endswith("wespeaker_en_voxceleb_resnet34_LM.onnx")
    assert a["segmentation"] == b["segmentation"] == {
        "pyannote": {"model": "models/sherpa-onnx-pyannote-segmentation-3-0/model.onnx"},
        "num_threads": 1, "provider": "cpu",
    }
    assert a["embedding"]["num_threads"] == b["embedding"]["num_threads"] == 1
    assert a["embedding"]["provider"] == b["embedding"]["provider"] == "cpu"
    assert a["clustering"] == {"num_clusters": -1, "threshold": 0.5}
    assert b["clustering"] == {"num_clusters": 6, "threshold": 0.5}
    assert a["min_duration_on"] == b["min_duration_on"] == 0.3
    assert a["min_duration_off"] == b["min_duration_off"] == 0.5
