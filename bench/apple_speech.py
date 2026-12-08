"""Apple SpeechTranscriberを会議の録音と同じ抜粋で計測する。"""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic

import soundfile as sf
import psutil

from bench.corpus import MEETINGS, PRIMARY
from bench.activity import Activity
from bench.render_corpus import CONDITIONS
from bench.run_streaming import excerpt
from bench.streaming import RATE

EXCERPTS = {
    MEETINGS[0].id: "clean", MEETINGS[3].id: "room",
    MEETINGS[6].id: "online", MEETINGS[9].id: "room",
}


def streaming_events(events):
    segments = {}
    result = []
    for event in events:
        sample = round(event["start"] * RATE)
        segment = segments.setdefault(sample, len(segments))
        result.append({**event, "segment": segment})
    return result


def speech_helper():
    helper = None

    def find():
        nonlocal helper
        if helper and helper.is_running():
            return helper
        for process in psutil.process_iter(["name"]):
            if process.info["name"] != "localspeechrecognition":
                continue
            try:
                if process.uids().effective == os.getuid() and process.exe().startswith(
                    "/System/Library/Frameworks/Speech.framework/"
                ):
                    helper = process
                    return helper
            except psutil.Error:
                continue
        return None

    return find


def timed_json(command, timeout, sample_activity=False, related_process=None):
    args = ["/usr/bin/time", "-l", *map(str, command)]
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                          start_new_session=True) as child:
        try:
            observation = Activity(child.pid, related_process=related_process) if sample_activity else nullcontext()
            with observation as activity:
                stdout, stderr = child.communicate(timeout=timeout)
        except BaseException:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL)
                child.communicate()
            raise
        if child.returncode:
            raise RuntimeError(stderr)
    result = json.loads(stdout)
    started = result.pop("stream_started_s", None)
    measurements = activity.metrics(since_wall=started) if activity else {}
    match = re.search(r"(\d+)\s+peak memory footprint", stderr)
    return {**measurements, **result, "peak_bytes": int(match[1]) if match else None}


def infer(executable, mode, audio, timeout, *, measure_helper=False):
    observe = mode == "paced" or measure_helper
    return timed_json([executable, mode, audio], timeout, sample_activity=observe,
                      related_process=speech_helper() if observe else None)


def save(target, result):
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False))
    temporary.replace(target)
    print(target, flush=True)


def run(root, binary, output, mode, selection, budget):
    deadline = monotonic() + budget
    for meeting in selection:
        folder = root / "meetings" / PRIMARY / meeting
        conditions = (EXCERPTS[meeting],) if mode == "stream" else CONDITIONS
        for condition in conditions:
            if shutil.disk_usage(root).free < 10 * 2**30:
                raise OSError("空きディスクが10 GiBを下回りました")
            if mode != "stream":
                names = (condition,) if mode == "offline" else (f"{condition}-pause1", f"{condition}-pause2")
                for name in names:
                    target = output / "apple-speech" / meeting / f"{name}.json"
                    if not target.exists():
                        audio = folder / f"{name}.wav"
                        result = infer(binary, "offline", audio, deadline - monotonic())
                        save(target, {**result, "processing_s": result["elapsed_s"], "device": "macOS Speech"})
                continue
            directory = output / meeting / condition
            common = {"meeting": meeting, "condition": condition, "model": "apple-speech", "device": "macOS Speech"}
            wave, reference = excerpt(folder, condition, 90)
            with TemporaryDirectory(dir=root) as scratch:
                audio = Path(scratch) / "input.wav"
                sf.write(audio, wave, RATE)
                for method in ("offline", "native"):
                    target = directory / f"apple-speech-{method}.json"
                    if target.exists():
                        continue
                    case = {**common, "method": method, "reference": reference}
                    if method == "offline":
                        result = infer(binary, "offline", audio, deadline - monotonic())
                        case.update(result, processing_s=result["elapsed_s"])
                    else:
                        result = infer(binary, "paced", audio, deadline - monotonic())
                        fast = infer(binary, "unpaced", audio, deadline - monotonic())
                        case.update(result, events=streaming_events(result["events"]),
                                    processing_s=fast["elapsed_s"], unpaced_peak_bytes=fast["peak_bytes"])
                    save(target, case)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("mode", choices=("offline", "pauses", "stream"))
    parser.add_argument("--meeting", nargs="+")
    parser.add_argument("--budget", type=float, default=1800)
    args = parser.parse_args()
    selection = args.meeting or (EXCERPTS if args.mode == "stream" else [m.id for m in MEETINGS])
    run(args.root, args.binary, args.output, args.mode, selection, args.budget)
