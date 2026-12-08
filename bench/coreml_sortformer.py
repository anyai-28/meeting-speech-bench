"""FluidAudioのSortformer v2を同一録音で比較する。"""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import monotonic

import soundfile as sf

from bench.apple_speech import EXCERPTS, save, timed_json
from bench.corpus import MEETINGS as CORPUS, PRIMARY
from bench.render_corpus import CONDITIONS
from bench.run_streaming import excerpt
from bench.streaming import RATE

MEETINGS = tuple(m.id for m in CORPUS if m.people <= 4)
MODEL = "sortformer-coreml"


def run(root, binary, weights, mode, budget):
    deadline = monotonic() + budget
    variant = "SortformerNvidiaHigh_v2" if mode == "offline" else "Sortformer_v2"
    checkpoint = weights / "v3/fp16" / f"{variant}.mlmodelc"
    selected = MEETINGS if mode == "offline" else tuple(m for m in EXCERPTS if m in MEETINGS)
    for meeting in selected:
        folder = root / "meetings" / PRIMARY / meeting
        for condition in CONDITIONS if mode == "offline" else (EXCERPTS[meeting],):
            if shutil.disk_usage(root).free < 10 * 2**30:
                raise OSError("空きディスクが10 GiBを下回りました")
            if mode == "offline":
                target = root / "stack-runs" / MODEL / "estimate" / meeting / f"{condition}.json"
                if target.exists():
                    continue
                result = timed_json([binary, "offline", checkpoint, folder / f"{condition}.wav"],
                                    deadline - monotonic())
                result["segments"] = [(e["speaker"], e["start"], e["end"]) for e in result["events"]]
            else:
                target = root / "streaming" / meeting / condition / f"{MODEL}-native.json"
                if target.exists():
                    continue
                wave, reference = excerpt(folder, condition, 90)
                with TemporaryDirectory(dir=root) as scratch:
                    path = Path(scratch) / "input.wav"
                    sf.write(path, wave, RATE)
                    result = timed_json([binary, "paced", checkpoint, path], deadline - monotonic(),
                                        sample_activity=True)
                result.update(model=MODEL, method="native", meeting=meeting, condition=condition,
                              reference=reference)
            save(target, {**result, "device": "Core ML", "variant": variant})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("mode", choices=("offline", "stream"))
    parser.add_argument("--budget", type=float, default=420)
    args = parser.parse_args()
    run(args.root, args.binary, args.weights, args.mode, args.budget)
