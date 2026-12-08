"""参照音声と合成した発話から、声の類似度を測る。"""

import argparse
import itertools
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from bench.corpus import MEETINGS, PRIMARY, SECONDARY, includes, load_turns


def load_embedder(legacy_checkpoint=False):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
    import torch
    from huggingface_hub import hf_hub_download
    from pyannote.audio import Inference, Model

    torch.set_num_threads(4)
    path = hf_hub_download("pyannote/wespeaker-voxceleb-resnet34-LM", "pytorch_model.bin", local_files_only=True)
    if legacy_checkpoint:
        from pyannote.audio.core.task import Problem, Resolution, Specifications
        from torch.torch_version import TorchVersion

        with torch.serialization.safe_globals([Problem, Resolution, Specifications, TorchVersion]):
            model = Model.from_pretrained(path)
    else:
        model = Model.from_pretrained(path)
    infer = Inference(model, window="whole")
    def embed_wave(wave):
        vector = infer({"waveform": torch.from_numpy(wave).unsqueeze(0), "sample_rate": 16000}).reshape(-1)
        return vector / np.linalg.norm(vector)

    return embed_wave


def read_vector(wav, embed_wave):
    wave, rate = sf.read(wav, dtype="float32")
    return embed_wave(resample_poly(wave, 16000, rate))


def embed(folder, embed_wave=None):
    if embed_wave is None:
        embed_wave = load_embedder()
    return {
        wav.stem[-1]: read_vector(wav, embed_wave)
        for wav in sorted(folder.glob("ref-?.wav"))
    }


def measure(folder, engine):
    vectors = embed(folder)
    results = []
    for meeting in MEETINGS:
        if not includes(meeting, engine):
            continue
        speakers = sorted({turn.speaker for turn in load_turns(meeting)})
        scores = {
            a + b: float(vectors[a] @ vectors[b])
            for a, b in itertools.combinations(speakers, 2)
        }
        results.append({"meeting": meeting.id, "group": meeting.group, "cosines": scores})
    return results


def measure_utterances(folder, engine):
    embed_wave = load_embedder()
    references = embed(folder, embed_wave)
    results = []
    for meeting in MEETINGS:
        if not includes(meeting, engine):
            continue
        turns = load_turns(meeting)
        for speaker in sorted({turn.speaker for turn in turns}):
            choice = next((turn for turn in turns
                           if turn.speaker == speaker and len(turn.text) >= 35 and turn.gap >= 0), None)
            if choice is None:
                continue
            embedding = read_vector(folder / f"{choice.id}.wav", embed_wave)
            same = float(references[speaker] @ embedding)
            closest, closest_score = max(
                ((other, float(anchor @ embedding)) for other, anchor in references.items() if other != speaker),
                key=lambda item: item[1],
            )
            results.append({"meeting": meeting.id, "speaker": speaker, "id": choice.id,
                            "same": same, "other_voice": closest, "closest_other": closest_score})
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("engine", choices=[PRIMARY, SECONDARY])
    parser.add_argument("--check-utterances", action="store_true")
    args = parser.parse_args()
    result = {"utterances": measure_utterances(args.folder, args.engine)} if args.check_utterances else measure(args.folder, args.engine)
    print(json.dumps(result, ensure_ascii=False, indent=2))
