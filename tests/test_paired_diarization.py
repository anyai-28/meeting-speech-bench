import numpy as np
import soundfile as sf
from pyannote.core import Annotation, Segment

from bench.evaluate import pyannote_runner
from bench.run_benchmark import paired_targets


def test_paired_diarization_reuses_only_the_current_recording(tmp_path):
    class Pipeline:
        def __init__(self):
            self.files = []

        def apply(self, file, num_speakers):
            self.files.append((file, num_speakers))
            result = Annotation()
            result[Segment(0, 1)] = "S"
            return result

    first, second = [tmp_path / f"{name}.wav" for name in ("first", "second")]
    for path in (first, second):
        sf.write(path, np.zeros(16000), 16000)
    pipeline = Pipeline()
    runner = pyannote_runner(pipeline, "pyannote31", share_features=True)

    assert runner(first)["segments"] == [("S", 0, 1)]
    runner(first, num_speakers=3)
    runner(second)
    assert [count for _, count in pipeline.files] == [None, 3, None]
    assert pipeline.files[0][0] is pipeline.files[1][0]
    assert pipeline.files[1][0] is not pipeline.files[2][0]


def test_all_three_speaker_counts_reuse_the_same_preprocessing(tmp_path):
    relative = "community/01-progress/clean.json"
    auto, oracle, hybrid = [tmp_path / mode / relative
                            for mode in ("meetings", "meetings-oracle", "meetings-hybrid")]
    assert paired_targets(tmp_path, relative, 4, True) == [
        (auto, None, False, True), (oracle, 4, False, True), (hybrid, None, True, True),
    ]
    for path in (auto, oracle):
        path.parent.mkdir(parents=True)
        path.touch()
    assert paired_targets(tmp_path, relative, 4, True) == [
        (auto, None, False, False), (hybrid, None, True, True),
    ]
    assert not paired_targets(tmp_path, relative, 4, False)
