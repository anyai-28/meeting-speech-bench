from bench.textnorm import normalize, to_char_tokens


def test_fullwidth_to_halfwidth_and_lower():
    assert normalize("ＡＢＣ１２３") == "abc123"


def test_remove_punctuation_and_spaces():
    assert normalize("はい、 そうです。 本当ですか？！") == "はいそうです本当ですか"


def test_remove_brackets_and_symbols():
    assert normalize("「議事録」…（仮）・案") == "議事録仮案"


def test_keep_digits_and_decimal_point_between_digits():
    # 小数点は数字に挟まれていれば残す
    assert normalize("売上は1.5倍、3,000円です。") == "売上は1.5倍3000円です"


def test_long_vowel_mark_is_kept():
    assert normalize("データーベース") == "データーベース"


def test_char_tokens():
    assert to_char_tokens("はい、AB") == "は い a b"
    assert to_char_tokens("、。") == ""
def test_whisper_control_tokens_are_removed_without_filtering_recognition_text():
    from bench.textnorm import strip_whisper_markers

    raw = "<|ja|><|transcribe|><|1.20|>ご視聴ありがとうございました。<|3.00|>"
    assert strip_whisper_markers(raw) == "ご視聴ありがとうございました。"
