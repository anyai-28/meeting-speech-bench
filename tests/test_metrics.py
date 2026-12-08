import pytest

from bench.metrics import cer, cpcer, der


def test_cer_perfect():
    r = cer("今日は晴れ。", "今日は晴れ")
    assert r.errors == 0 and r.length == 5 and r.rate == 0.0


def test_cer_sub_ins_del():
    # 参照 あいうえ(4) / 仮説 あかうえお: 置換1 + 挿入1
    r = cer("あいうえ", "あかうえお")
    assert r.errors == 2
    assert r.length == 4
    assert r.rate == pytest.approx(0.5)


def test_cer_empty_hyp():
    r = cer("あいう", "")
    assert r.errors == 3 and r.rate == 1.0


def _seg(spk, text, s, e):
    return {"speaker": spk, "text": text, "start": s, "end": e}


def test_cpcer_label_permutation_is_free():
    ref = [_seg("A", "おはよう", 0, 1), _seg("B", "こんにちは", 1, 2)]
    hyp = [_seg("spk1", "おはよう", 0, 1), _seg("spk0", "こんにちは", 1, 2)]
    r = cpcer(ref, hyp)
    assert r.errors == 0 and r.length == 9


def test_cpcer_wrong_speaker_counts_errors():
    ref = [_seg("A", "あい", 0, 1), _seg("B", "うえ", 1, 2)]
    # 全部 1 人に寄せられた: B の 2 文字が欠落 + 余分な話者に 0 → 誤り 2
    hyp = [_seg("x", "あい", 0, 1), _seg("x", "うえ", 1, 2)]
    r = cpcer(ref, hyp)
    assert r.length == 4
    assert r.errors == 4  # A に あいうえ を割当て → 挿入2、B は削除2


def test_der_perfect_and_permutation():
    ref = [("A", 0.0, 2.0), ("B", 2.0, 4.0)]
    hyp = [("s1", 0.0, 2.0), ("s0", 2.0, 4.0)]
    assert der(ref, hyp) == pytest.approx(0.0)


def test_der_half_missed():
    ref = [("A", 0.0, 2.0), ("B", 2.0, 4.0)]
    hyp = [("s1", 0.0, 2.0)]
    assert der(ref, hyp) == pytest.approx(0.5)
def test_der_respects_recording_duration():
    ref = [("A", 1, 2)]
    hyp = [("S0", 1, 2), ("S0", 3, 4)]
    assert der(ref, hyp, duration=2.5) == pytest.approx(0)

