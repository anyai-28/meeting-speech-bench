"""日本語ParakeetとWhisper turboのCore MLをローカルで呼び出す。"""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
from time import monotonic

import soundfile as sf

from bench.apple_speech import save
from bench.corpus import MEETINGS, PRIMARY
from bench.render_corpus import CONDITIONS
from bench.run_benchmark import peak_footprint
from bench.textnorm import strip_whisper_markers

COREML_ASR = ("parakeet-coreml", "whisper-coreml")


class SpeechProcess:
    def __init__(self, command):
        self.command = command

    def read(self):
        for line in self.process.stdout:
            if line.startswith("{"):
                return json.loads(line)
        raise RuntimeError(f"Core MLコマンドが終了しました（{self.process.poll()}）")

    def __enter__(self):
        self.process = subprocess.Popen(list(map(str, self.command)), stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, text=True)
        try:
            started, self.load_peak_bytes = peak_footprint(self.read, pid=self.process.pid)
            self.load_s = started["load_s"]
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()

    def infer(self, audio):
        print(audio, file=self.process.stdin, flush=True)
        result = self.read()
        if Path(self.command[0]).name == "CompareWhisper":
            result["text"] = strip_whisper_markers(result["text"])
        return result


def runtime_command(root, model):
    assets = root / "stack-assets"
    if model == "parakeet-coreml":
        weights = assets / "parakeet-local/parakeet-ja"
        return [assets / "fluid-run/.build/release/CompareParakeet", weights], weights
    weights = Path((assets / "whisperkit-cache-path.txt").read_text().strip())
    return [assets / "whisper-run/.build/release/CompareWhisper", weights,
            Path((assets / "whisperkit-tokenizer-path.txt").read_text().strip())], weights


def run(root, model, budget, pauses):
    deadline = monotonic() + budget
    command, _ = runtime_command(root, model)
    with SpeechProcess(command) as service:
        for meeting in MEETINGS:
            names = tuple(f"{c}-pause{i}" for c in CONDITIONS for i in (1, 2)) if pauses else CONDITIONS
            for condition in names:
                if monotonic() >= deadline:
                    return
                if shutil.disk_usage(root).free < 10 * 2**30:
                    raise OSError("空きディスクが10 GiBを下回りました")
                base = root / "stack-runs"
                target = (base / "pauses" if pauses else base) / model / meeting.id / f"{condition}.json"
                if target.is_file():
                    continue
                audio = root / "meetings" / PRIMARY / meeting.id / f"{condition}.wav"
                result, peak = peak_footprint(lambda: service.infer(audio), pid=service.process.pid)
                save(target, {**result, "device": "Core ML", "audio_s": sf.info(audio).duration,
                              "peak_bytes": peak, "load_s": service.load_s})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", choices=COREML_ASR)
    parser.add_argument("--pauses", action="store_true")
    parser.add_argument("--budget", type=float, default=7200)
    args = parser.parse_args()
    run(args.root, args.model, args.budget, args.pauses)
