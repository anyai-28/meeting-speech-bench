"""日本語の文字誤り率を測るための正規化。

方針（フィージビリティ段階の暫定案）:
- Unicode NFKC で全角英数を半角に、半角カナを全角にそろえる
- 英字は小文字にそろえる
- 句読点・括弧・記号・空白はすべて除く（ASR ごとに句読点の付け方が違うため）
- 数字に挟まれた "." は小数点として残し、"," は桁区切りとして除く
- 長音符「ー」は残す
- 数字の表記ゆれ（「三千」と「3000」）はここでは変換しない。台本側を算用数字で書き、
  漢数字との揺れは別途集計する（報告書を参照）
"""

import re
import unicodedata

_DECIMAL = re.compile(r"(?<=\d)\.(?=\d)")
_PLACEHOLDER = ""


def _is_kept(ch: str) -> bool:
    if ch == _PLACEHOLDER or ch == "ー":
        return True
    cat = unicodedata.category(ch)
    # L*: 文字, N*: 数字。それ以外（記号・句読点・空白）は除く
    return cat[0] in ("L", "N")


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).lower()
    t = t.replace("〜", "").replace("~", "")
    t = _DECIMAL.sub(_PLACEHOLDER, t)
    t = "".join(ch for ch in t if _is_kept(ch))
    return t.replace(_PLACEHOLDER, ".")


def to_char_tokens(text: str) -> str:
    """meeteval の単語単位の指標を文字単位で使うため、正規化した文字を空白で区切る。"""
    return " ".join(normalize(text))
def strip_whisper_markers(text):
    """APIの文字列に含まれる制御トークンと時刻を外す。"""
    import re

    return re.sub(r"<\|[^|]*\|>", "", text)
