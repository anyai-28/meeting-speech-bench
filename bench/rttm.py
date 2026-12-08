"""発話区間の検出と RTTM 入出力。"""

import numpy as np


def speech_bounds(wav: np.ndarray, sr: int, rel_db: float = -35.0, abs_db: float = -60.0,
                  frame_s: float = 0.01):
    """前後の無音を除いた発話区間 (start_s, end_s) を返す。無音のみなら None。

    10ms 枠の RMS が「最大枠 RMS から rel_db 以内」かつ「abs_db 以上」の最初と最後の枠を発話とみなす。
    """
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    n = max(1, int(sr * frame_s))
    nf = len(wav) // n
    if nf == 0:
        return None
    frames = wav[: nf * n].astype(np.float64).reshape(nf, n)
    rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-20)
    db = 20 * np.log10(rms)
    peak = db.max()
    if peak < abs_db:
        return None
    active = np.where(db >= max(peak + rel_db, abs_db))[0]
    return active[0] * n / sr, (active[-1] + 1) * n / sr


def to_rttm(segs, uri: str) -> str:
    lines = [
        f"SPEAKER {uri} 1 {s:.3f} {e - s:.3f} <NA> <NA> {spk} <NA> <NA>"
        for spk, s, e in segs
    ]
    return "\n".join(lines) + "\n"


def parse_rttm(text: str):
    out = []
    for line in text.splitlines():
        p = line.split()
        if not p or p[0] != "SPEAKER":
            continue
        s, d = float(p[3]), float(p[4])
        out.append((p[7], round(s, 3), round(s + d, 3)))
    return out
