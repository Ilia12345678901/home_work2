"""Алгоритмы поиска подстроки и сравнения последовательностей.

"""
from __future__ import annotations

from functools import lru_cache
from typing import Any


def prefix_function(pattern: str) -> tuple[list[int], int]:
    """Вычисляет префикс-функцию.

    pi[i] — длина наибольшего собственного префикса pattern[:i+1],
    который одновременно является его суффиксом.
    Время: O(M), дополнительная память: O(M).
    comparisons учитывают сравнения символов при построении массива.
    """
    n = len(pattern)
    pi = [0] * n
    comparisons = 0
    j = 0
    for i in range(1, n):
        while j > 0:
            comparisons += 1
            if pattern[i] == pattern[j]:
                break
            j = pi[j - 1]
        if j == 0:
            comparisons += 1
            if pattern[i] == pattern[0]:
                j += 1
        else:
            # Сравнение pattern[i] == pattern[j] уже выполнено в while.
            if pattern[i] == pattern[j]:
                j += 1
        pi[i] = j
    return pi, comparisons


def naive_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Наивный поиск всех, в том числе перекрывающихся, вхождений.

    Время: O(N*M), дополнительная память: O(K) для K найденных позиций.
    """
    n, m = len(text), len(pattern)
    if m == 0:
        return list(range(n + 1)), 0
    if m > n:
        return [], 0
    positions: list[int] = []
    comparisons = 0
    for start in range(n - m + 1):
        j = 0
        while j < m:
            comparisons += 1
            if text[start + j] != pattern[j]:
                break
            j += 1
        if j == m:
            positions.append(start)
    return positions, comparisons


def kmp_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Поиск всех вхождений алгоритмом КМП.

    Время: O(N+M), дополнительная память: O(M+K).
    comparisons включает построение префикс-функции и поиск.
    """
    n, m = len(text), len(pattern)
    if m == 0:
        return list(range(n + 1)), 0
    if m > n:
        return [], 0
    pi, comparisons = prefix_function(pattern)
    positions: list[int] = []
    j = 0
    for i in range(n):
        while j > 0:
            comparisons += 1
            if text[i] == pattern[j]:
                break
            j = pi[j - 1]
        if j == 0:
            comparisons += 1
            if text[i] == pattern[0]:
                j += 1
        else:
            if text[i] == pattern[j]:
                j += 1
        if j == m:
            positions.append(i - m + 1)
            j = pi[j - 1]
    return positions, comparisons


def find_all(text: str, pattern: str) -> list[int]:
    """Эталонный поиск всех вхождений через str.find()."""
    if pattern == "":
        return list(range(len(text) + 1))
    result: list[int] = []
    start = 0
    while True:
        pos = text.find(pattern, start)
        if pos == -1:
            break
        result.append(pos)
        start = pos + 1
    return result


def levenshtein_recursive(a: str, b: str) -> tuple[int, int]:
    """Наивная рекурсия без кэширования. Только для коротких строк (до ~10).

    Время экспоненциальное в худшем случае, глубина стека O(N+M).
    Возвращает расстояние и число рекурсивных вызовов.
    """
    calls = 0

    def rec(i: int, j: int) -> int:
        nonlocal calls
        calls += 1
        if i == 0:
            return j
        if j == 0:
            return i
        cost = 0 if a[i - 1] == b[j - 1] else 1
        return min(
            rec(i - 1, j) + 1,
            rec(i, j - 1) + 1,
            rec(i - 1, j - 1) + cost,
        )

    return rec(len(a), len(b)), calls


def levenshtein_table(a: str, b: str) -> tuple[int, list[list[int]], list[dict[str, Any]], int]:
    """Полная матрица Левенштейна и восстановление одного оптимального сценария.

    Время: O(N*M), память: O(N*M). Возвращает distance, matrix, edits, ops_count.
    """
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    ops = 0
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,       # удаление из a
                dp[i][j - 1] + 1,       # вставка в a
                dp[i - 1][j - 1] + cost # совпадение / замена
            )
            ops += 1

    edits: list[dict[str, Any]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if a[i - 1] == b[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + cost:
                if cost:
                    edits.append({"operation": "Замена", "from": a[i - 1], "to": b[j - 1]})
                else:
                    edits.append({"operation": "Совпадение", "from": a[i - 1], "to": b[j - 1]})
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            edits.append({"operation": "Удаление", "from": a[i - 1], "to": ""})
            i -= 1
        else:
            edits.append({"operation": "Вставка", "from": "", "to": b[j - 1]})
            j -= 1
    edits.reverse()
    return dp[n][m], dp, edits, ops


def levenshtein_rolling(a: str, b: str) -> tuple[int, int]:
    """Расстояние Левенштейна с двумя строками матрицы.

    Время: O(N*M), память: O(min(N,M)).
    Возвращает расстояние и число вычисленных ячеек.
    """
    # b — более короткая строка: ширина рабочих массивов минимальна.
    if len(b) > len(a):
        a, b = b, a
    previous = list(range(len(b) + 1))
    ops = 0
    for i, ca in enumerate(a, 1):
        current = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            current[j] = min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + cost,
            )
            ops += 1
        previous = current
    return previous[-1], ops


def levenshtein_trace(a: str, b: str) -> tuple[int, list[list[int]]]:
    """Удобная обёртка для визуализатора полной таблицы."""
    distance, matrix, _, _ = levenshtein_table(a, b)
    return distance, matrix
