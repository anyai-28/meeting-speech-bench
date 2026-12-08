import numpy as np
import pytest

from bench.similarity import cosine_groups


def test_cosine_groups_compares_each_unordered_pair_once():
    vectors = [
        ("a", np.array([2.0, 0.0])), ("a", np.array([3.0, 0.0])),
        ("b", np.array([1.0, 1.0])), ("c", np.array([0.0, 1.0])),
    ]
    same, different, similar = cosine_groups(vectors, frozenset(("a", "b")))
    diagonal = 2 ** -0.5
    assert same == pytest.approx([1])
    assert different == pytest.approx([diagonal, 0, diagonal, 0, diagonal])
    assert similar == pytest.approx([diagonal, diagonal])
