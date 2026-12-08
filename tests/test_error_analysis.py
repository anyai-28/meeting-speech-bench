from bench.error_analysis import align_turns, categories, notation_counts, review_rows


def test_global_alignment_assigns_insertions_and_deleted_replies():
    rows = align_turns(["はい。", "納期は8日です。", "以上です。"], "納期は9日です。追記。以上です。")
    assert rows[0]["operations"] == {"D": 2, "I": 0, "S": 0}
    assert rows[1]["operations"] == {"D": 0, "I": 0, "S": 1}
    assert rows[2]["operations"] == {"D": 0, "I": 2, "S": 0}
    assert [row["hypothesis"] for row in rows] == ["", "納期は9日です。", "追記。以上です。"]


def test_categories_are_not_exclusive_and_use_timed_overlap():
    turns = [
        {"text": "はい。", "speaker": "a", "start": 0.0, "end": 1.1},
        {"text": "えっと、青葉ノートは20万円です。", "speaker": "b", "start": 1.0, "end": 3.0},
        {"text": "残りの資料は今朝まとめておきました。", "speaker": "b", "start": 3.0, "end": 6.0},
    ]
    assert categories(turns, 0) == ("short", "overlap")
    assert categories(turns, 1) == ("number", "name", "filler", "overlap")
    assert categories(turns, 2) == ("normal",)


def test_number_and_reviewed_spelling_reduce_errors_without_equating_different_values():
    assert notation_counts("一件で、分かりました。", "1件でわかりました。", {"分かり": "わかり"}) == {
        "numeric": 1, "spelling": 0,
    }
    assert notation_counts("予算は80万円です。", "予算は8万円です。", {})["spelling"] > 0


def test_review_separates_spelling_meaning_and_undecided():
    cases = [("分かりました。", "わかりました。"), ("800円です。", "80円です。"), ("入荷です。", "竜花です。")]
    rows = [{**align_turns([ref], hyp)[0], "text": ref, "turn": str(i), "model": "cohere", "condition": "clean"}
            for i, (ref, hyp) in enumerate(cases)]
    review = {"meaning_patterns": {"1": ["80円です"]}, "examples": {}, "inventions": {}}
    assert [row["classification"] for row in review_rows(rows, {"分かり": "わかり"}, review)["rows"]] == [
        "notation", "meaning", "uncertain",
    ]
