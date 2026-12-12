import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algorithms import (
    find_all, kmp_search, levenshtein_recursive, levenshtein_rolling,
    levenshtein_table, naive_search, prefix_function,
)


def test_prefix_function():
    assert prefix_function("ababa")[0] == [0, 0, 1, 2, 3]
    assert prefix_function("aaaa")[0] == [0, 1, 2, 3]
    assert prefix_function("")[0] == []


def test_search_overlap_and_edges():
    for text, pattern in [
        ("ababa", "aba"), ("", "a"), ("abc", "abcd"),
        ("abc", ""), ("aaaaa", "aa"), ("abc", "z")
    ]:
        expected = find_all(text, pattern)
        assert naive_search(text, pattern)[0] == expected
        assert kmp_search(text, pattern)[0] == expected


def test_levenshtein():
    cases = [
        ("kitten", "sitting", 3),
        ("", "abc", 3),
        ("abc", "", 3),
        ("abc", "abc", 0),
        ("a", "b", 1),
        ("ab", "ba", 2),
    ]
    for a, b, expected in cases:
        d1, _, _, _ = levenshtein_table(a, b)
        d2, _ = levenshtein_rolling(a, b)
        assert d1 == d2 == expected
        if len(a) <= 8 and len(b) <= 8:
            assert levenshtein_recursive(a, b)[0] == expected


def test_edit_script_cost():
    a, b = "cat", "cut"
    distance, _, edits, _ = levenshtein_table(a, b)
    assert distance == 1
    assert sum(e["operation"] in ("Замена", "Вставка", "Удаление") for e in edits) == distance
