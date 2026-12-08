"""FLEURS日本語testの固定サンプルを音声アーカイブから取り出す。"""

import argparse
import csv
import json
import random
import shutil
import tarfile
from pathlib import Path


def extract(root):
    with (root / "test.tsv").open(newline="") as stream:
        recordings = {row[1]: row[2] for row in csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)}
    names = random.Random(192).sample(sorted(recordings), 100)
    selected = set(names)
    wavs = root / "wav"
    wavs.mkdir(exist_ok=True)
    with tarfile.open(root / "test.tar.gz", "r|gz") as archive:
        for member in archive:
            name = Path(member.name).name
            if member.isfile() and name in selected:
                with archive.extractfile(member) as source, (wavs / name).open("wb") as out:
                    shutil.copyfileobj(source, out)
                selected.remove(name)
    if selected:
        raise ValueError(f"FLEURSの音声が不足: {sorted(selected)}")
    (root / "sample.json").write_text(json.dumps({name: recordings[name] for name in names}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    extract(parser.parse_args().root)
