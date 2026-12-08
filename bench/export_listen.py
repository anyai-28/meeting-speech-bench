"""生成済みの会議と参照音声を試聴用のモノラルMP3にする。"""

import argparse
from pathlib import Path

from bench.corpus import PRIMARY, SECONDARY
import shutil
import subprocess

from bench.corpus import MEETINGS
from bench.render_corpus import CONDITIONS


def listen_jobs(root):
    for engine in (PRIMARY, SECONDARY):
        for meeting in MEETINGS:
            for condition in CONDITIONS:
                path = root / "meetings" / engine / meeting.id / f"{condition}.wav"
                if path.is_file():
                    yield path, f"{engine}-{meeting.id}-{condition}.mp3"
        for path in sorted((root / engine).glob("ref-*.wav")):
            yield path, f"{engine}-{path.stem}.mp3"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ffmpeg", default="/opt/homebrew/bin/ffmpeg")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for path, name in listen_jobs(args.root):
        if shutil.disk_usage(args.output).free < 10 * 2**30:
            raise OSError("空きディスクが10 GiBを下回りました")
        target = args.output / name
        temporary = target.with_suffix(".tmp")
        subprocess.run([
            args.ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(path),
            "-ac", "1", "-c:a", "libmp3lame", "-b:a", "48k", "-f", "mp3", str(temporary),
        ], check=True)
        temporary.replace(target)
