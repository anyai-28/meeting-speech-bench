from collections import Counter

from bench.corpus import MEETINGS, load_turns, overlap_seconds, synthesis_plan


def test_corpus_balance_and_two_silences():
    partitions = set()
    for item in MEETINGS:
        turns = load_turns(item)
        count = len({t.speaker for t in turns})
        partitions.add((count, item.group))
        assert count == item.people
        assert sum(t.pause for t in turns) == 2
        assert [t.gap for t in turns if t.pause] == [12, 12]
        assert sum(t.gap < 0 for t in turns) >= 2
    assert partitions == {(n, group) for n in range(3, 7) for group in ("distinct", "similar")}
    assert Counter(m.people for m in MEETINGS) == {3: 3, 4: 3, 5: 2, 6: 2}
    assert sum(m.group == "similar" for m in MEETINGS) == 5
    assert sum(m.irodori for m in MEETINGS) == 2
    for item in MEETINGS:
        if item.people >= 5:
            speakers = {t.speaker for t in load_turns(item)}
            assert ({"a", "b"} <= speakers) == (item.group == "similar")


def test_overlap_seconds_counts_triple_overlap_once():
    rows = [
        {"speaker": "a", "start": 0, "end": 4},
        {"speaker": "b", "start": 1, "end": 3},
        {"speaker": "c", "start": 2, "end": 5},
        {"speaker": "b", "start": 3, "end": 4},
    ]
    assert overlap_seconds(rows) == 3


def test_reference_and_synthesis_use_separate_text():
    turn = load_turns(MEETINGS[0])[0]
    assert "3週間" in turn.text
    assert "さんしゅうかん" in turn.reading
    assert tuple(synthesis_plan("qwen")["jobs"][0]) == (turn.id, turn.speaker, turn.reading)
    for meeting in MEETINGS:
        for turn in load_turns(meeting):
            assert turn.text and turn.reading
            assert not any(character.isdecimal() for character in turn.reading)


def test_reference_voice_seeds_reproduce_selected_synthetic_voices():
    assert synthesis_plan("qwen")["design_seeds"] == {"b": 620, "f": 860, "g": 861}
