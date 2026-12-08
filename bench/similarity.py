"""生成した20発話の話者埋め込みを比較する。"""

import argparse
import json
import os
from itertools import combinations
from pathlib import Path

import numpy as np

from bench.voices import CAPTIONS, PROBES


def cosine_groups(vectors, similar_pair):
    normalized = [(speaker, vector / np.linalg.norm(vector)) for speaker, vector in vectors]
    same, different, similar = [], [], []
    for (left, u), (right, v) in combinations(normalized, 2):
        score = float(u @ v)
        if left == right:
            same.append(score)
        else:
            different.append(score)
            if frozenset((left, right)) == similar_pair:
                similar.append(score)
    return same, different, similar


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["PYANNOTE_METRICS_ENABLED"] = "0"

    import soundfile as sf
    import torch
    from huggingface_hub import hf_hub_download
    from pyannote.audio import Inference, Model
    from scipy.signal import resample_poly

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("utterances", type=Path)
    args = parser.parse_args()

    torch.set_num_threads(6)
    checkpoint = hf_hub_download(
        "pyannote/wespeaker-voxceleb-resnet34-LM", "pytorch_model.bin", local_files_only=True,
    )
    inference = Inference(Model.from_pretrained(checkpoint), window="whole")
    vectors = []
    for speaker in CAPTIONS:
        for i in range(len(PROBES)):
            wave, rate = sf.read(args.utterances / f"{speaker}-{i}.wav", dtype="float32")
            signal = torch.from_numpy(resample_poly(wave, 16000, rate)).unsqueeze(0)
            embedding = inference({"waveform": signal, "sample_rate": 16000}).reshape(-1)
            if not np.isfinite(embedding).all() or not np.any(embedding):
                raise ValueError(f"無効な話者埋め込み: {speaker}-{i}")
            vectors.append((speaker, embedding))
    groups = cosine_groups(vectors, frozenset(("a", "b")))
    result = {}
    for name, group in zip(("same", "different", "similar"), groups, strict=True):
        result[name] = {"n": len(group), "mean": float(np.mean(group)), "min": min(group), "max": max(group)}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
