"""CER / cpCER / DER。"""

from dataclasses import dataclass

from bench.textnorm import normalize, to_char_tokens


@dataclass
class ErrorRate:
    errors: int
    length: int

    @property
    def rate(self) -> float:
        return self.errors / self.length if self.length else float("nan")


def _edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str) -> ErrorRate:
    r, h = normalize(ref), normalize(hyp)
    return ErrorRate(_edit_distance(r, h), len(r))


def _to_seglst(segs, session_id):
    return [
        {
            "session_id": session_id,
            "speaker": s["speaker"],
            "words": to_char_tokens(s["text"]),
            "start_time": float(s["start"]),
            "end_time": float(s["end"]),
        }
        for s in segs
    ]


def cpcer(ref_segs, hyp_segs, session_id: str = "s") -> ErrorRate:
    """concatenated minimum-permutation CER（meeteval の cpWER を文字単位で使う）。

    segs: [{"speaker", "text", "start", "end"}]
    """
    import meeteval

    r = meeteval.wer.cpwer(_to_seglst(ref_segs, session_id), _to_seglst(hyp_segs, session_id))
    res = r[session_id]
    return ErrorRate(int(res.errors), int(res.length))


def _annotation(segs):
    from pyannote.core import Annotation, Segment

    ann = Annotation()
    for i, (spk, s, e) in enumerate(segs):
        ann[Segment(float(s), float(e)), i] = spk
    return ann


def der(ref_segs, hyp_segs, collar: float = 0.0, skip_overlap: bool = False,
        duration: float | None = None) -> float:
    """Diarization Error Rate。segs: [(speaker, start, end)]。collar は pyannote と同じく両側合計の幅。"""
    from pyannote.core import Segment, Timeline
    from pyannote.metrics.diarization import DiarizationErrorRate

    m = DiarizationErrorRate(collar=collar, skip_overlap=skip_overlap)
    uem = Timeline([Segment(0, duration)]) if duration is not None else None
    return float(m(_annotation(ref_segs), _annotation(hyp_segs), uem=uem))


def der_detail(ref_segs, hyp_segs, collar: float = 0.0):
    from pyannote.metrics.diarization import DiarizationErrorRate

    m = DiarizationErrorRate(collar=collar)
    d = m(_annotation(ref_segs), _annotation(hyp_segs), detailed=True)
    return {k: float(v) for k, v in d.items()}
