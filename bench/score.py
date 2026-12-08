"""会議1条件の CER、DER、話者別の文字誤り率を算出する。"""

import argparse
import json
from itertools import groupby
from pathlib import Path

from bench.meeting import attribute_words
from bench.metrics import cer, cpcer, der
from bench.rttm import parse_rttm
from bench.textnorm import normalize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("asr", type=Path)
    parser.add_argument("diarization", type=Path)
    args = parser.parse_args()

    ref = json.loads((args.reference / "reference.json").read_text())
    rttm = parse_rttm((args.reference / "reference.rttm").read_text())
    asr = json.loads(args.asr.read_text())
    diarization = json.loads(args.diarization.read_text())
    hyp = attribute_words(asr["words"], diarization["exclusive"])
    text_rate = cer("".join(row["text"] for row in ref), asr["text"])
    runs = []
    for speaker, words in groupby(hyp, key=lambda row: row["speaker"]):
        words = list(words)
        runs.append({
            "speaker": speaker,
            "text": "".join(row["text"] for row in words),
            "start": words[0]["start"],
            "end": max(row["end"] for row in words),
        })
    speaker_rate = cpcer(ref, runs)
    print(json.dumps({
        "cer": {"errors": text_rate.errors, "characters": text_rate.length, "rate": text_rate.rate},
        "der": der(rttm, diarization["segments"], duration=asr["audio_s"]),
        "cpcer": {"errors": speaker_rate.errors, "characters": speaker_rate.length, "rate": speaker_rate.rate},
        "asr_characters": len(normalize(asr["text"])),
        "timed_characters": len(normalize("".join(row["text"] for row in hyp))),
        "unassigned_characters": len(normalize("".join(row["text"] for row in hyp if row["speaker"] == "UNASSIGNED"))),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
