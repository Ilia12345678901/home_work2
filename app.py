from __future__ import annotations

import random
import time
import tracemalloc
from statistics import mean, pstdev

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from algorithms import (
    find_all, kmp_search, levenshtein_recursive, levenshtein_rolling,
    levenshtein_table, naive_search, prefix_function,
)

st.set_page_config(page_title="Строки и динамическое программирование", page_icon="🧬", layout="wide")
st.title("🧬 Поиск подстрок и расстояние Левенштейна")
st.caption("Учебный интерактивный проект: префикс-функция, КМП и три реализации 2D-ДП.")

with st.sidebar:
    st.header("Навигация")
    page = st.radio("Раздел", [
        "Поиск подстроки", "Визуализация префикс-функции",
        "Расстояние Левенштейна", "Бенчмаркинг"
    ])
    st.divider()


def measure_memory(func, *args):
    tracemalloc.start()
    try:
        result = func(*args)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return result, peak / 1024

def make_text(length: int, alphabet: str, seed: int = 42) -> str:
    rng = random.Random(seed)
    return "".join(rng.choice(alphabet) for _ in range(length))

if page == "Поиск подстроки":
    st.header("Поиск всех вхождений")
    c1, c2 = st.columns(2)
    with c1:
        text = st.text_area("Текст", "ababaabababa", height=110)
    with c2:
        pattern = st.text_input("Паттерн", "aba")
    if st.button("Найти вхождения", type="primary"):
        naive, ncmp = naive_search(text, pattern)
        kmp, kcmp = kmp_search(text, pattern)
        builtin = find_all(text, pattern)
        if naive != kmp or kmp != builtin:
            st.error("Результаты алгоритмов расходятся — обнаружена ошибка.")
        else:
            st.success(f"Найдено вхождений: {len(kmp)}; индексы: {kmp}")
        m1, m2, m3 = st.columns(3)
        m1.metric("Наивные сравнения", ncmp)
        m2.metric("КМП сравнения", kcmp)
        m3.metric("str.find()", len(builtin), help="Встроенная реализация используется как эталон.")
        st.code(f"Текст:    {text}\nПаттерн:  {pattern}\nИндексы:  {kmp}")
        st.markdown("**Позиции совпадений (нумерация с нуля):**")
        if kmp:
            for pos in kmp:
                st.write(f"`{pos}` — `{text[pos:pos+len(pattern)]}`")
        else:
            st.info("Совпадений нет.")
    st.info("Пустой паттерн по принятому соглашению совпадает в позициях от 0 до N включительно.")

elif page == "Визуализация префикс-функции":
    st.header("Пошаговое построение префикс-функции")
    pattern = st.text_input("Строка (желательно до 30 символов)", "ababaca")
    if len(pattern) > 30:
        st.warning("Для пошагового разбора используйте строку длиной не более 30 символов.")
    else:
        pi, comparisons = prefix_function(pattern)
        st.latex(r"\pi[i]=\max\{k: 0<k<i+1,\ s[0:k]=s[i-k+1:i+1]\}")
        st.write("Индексы:", list(range(len(pattern))))
        st.write("Символы:", list(pattern))
        st.write("Префикс-функция:", pi)
        st.metric("Сравнения символов при построении", comparisons)
        frame = pd.DataFrame({"i": range(len(pattern)), "символ": list(pattern), "π[i]": pi})
        st.dataframe(frame, use_container_width=True, hide_index=True)
        if pattern:
            fig = go.Figure(go.Bar(x=list(range(len(pattern))), y=pi, text=pi, textposition="outside"))
            fig.update_layout(title="Значения префикс-функции", xaxis_title="Индекс i", yaxis_title="π[i]")
            st.plotly_chart(fig, use_container_width=True)
        st.subheader("Смысл значений")
        for i, value in enumerate(pi):
            prefix = pattern[:value] if value else "∅"
            suffix = pattern[i-value+1:i+1] if value else "∅"
            st.write(f"i={i}: π[{i}]={value}; совпадающие части: `{prefix}` и `{suffix}`.")

elif page == "Расстояние Левенштейна":
    st.header("Сравнение двух последовательностей")
    c1, c2 = st.columns(2)
    with c1:
        a = st.text_input("Первая строка", "kitten")
    with c2:
        b = st.text_input("Вторая строка", "sitting")
    if st.button("Вычислить расстояние", type="primary"):
        if max(len(a), len(b)) > 200:
            st.warning("Для полной таблицы визуализатор ограничивает длину строк 200 символами.")
        t0 = time.perf_counter()
        distance, matrix, edits, ops = levenshtein_table(a, b)
        table_time = (time.perf_counter() - t0) * 1000
        rolling_distance, rolling_ops = levenshtein_rolling(a, b)
        cols = st.columns(3)
        cols[0].metric("Расстояние", distance)
        cols[1].metric("Вычислено ячеек", ops)
        cols[2].metric("Сжатое ДП совпадает", "Да" if distance == rolling_distance else "Нет")
        st.subheader("Матрица динамического программирования")
        # Добавляем индекс позиции к символу: повторяющиеся буквы не должны
        # становиться дублирующимися именами столбцов/строк в Pandas.
        row_labels = ["0: ε"] + [f"{i}: {char}" for i, char in enumerate(a, 1)]
        col_labels = ["0: ε"] + [f"{j}: {char}" for j, char in enumerate(b, 1)]
        df = pd.DataFrame(matrix, index=row_labels, columns=col_labels)
        st.dataframe(df, use_container_width=True)
        heat = go.Figure(go.Heatmap(z=matrix, x=col_labels, y=row_labels, colorscale="Blues", text=matrix, texttemplate="%{text}"))
        heat.update_layout(title="Тепловая карта таблицы", xaxis_title="Префикс второй строки", yaxis_title="Префикс первой строки")
        st.plotly_chart(heat, use_container_width=True)
        st.subheader("Восстановленный оптимальный сценарий")
        edit_df = pd.DataFrame(edits)
        st.dataframe(edit_df, use_container_width=True, hide_index=True)
        st.caption("При нескольких оптимальных путях алгоритм выбирает один из них по фиксированному приоритету: диагональ, удаление, вставка.")
        st.subheader("Три реализации")
        if len(a) <= 10 and len(b) <= 10:
            recursive_distance, calls = levenshtein_recursive(a, b)
            st.write(f"Наивная рекурсия: расстояние {recursive_distance}, рекурсивных вызовов {calls}.")
        else:
            st.write("Наивная рекурсия пропущена: она предназначена только для коротких строк (примерно до 10 символов).")
        st.write(f"Полная таблица: {distance}, вычислено ячеек {ops}, время {table_time:.3f} мс.")
        st.write(f"Две строки: {rolling_distance}, вычислено ячеек {rolling_ops}; восстановить сценарий по двум строкам нельзя.")

elif page == "Бенчмаркинг":
    st.header("Экспериментальное сравнение")
    st.write("Эксперименты выполняются локально на вашем компьютере. Большие размеры и наивная рекурсия могут занимать заметное время.")
    tab1, tab2 = st.tabs(["Поиск подстроки", "Левенштейн"])
    with tab1:
        alphabet_name = st.selectbox("Тип данных", ["Случайная латиница", "Случайная ДНК", "Вырожденный случай"])
        sizes = st.multiselect("Длины текста N", [1000, 5000, 10000, 20000, 50000, 100000], default=[1000, 5000, 10000, 20000])
        m = st.slider("Длина паттерна M", 2, 100, 20)
        repeats = st.slider("Повторов для усреднения", 1, 5, 3)
        if st.button("Запустить тест поиска"):
            alphabet = "abcdefghijklmnopqrstuvwxyz" if alphabet_name == "Случайная латиница" else "ACGT"
            rows = []
            progress = st.progress(0)
            for ix, n in enumerate(sizes):
                for rep in range(repeats):
                    rng = random.Random(1000 + n * 13 + rep)
                    if alphabet_name == "Вырожденный случай":
                        pat = "A" * (m - 1) + "B"
                        txt = "A" * max(0, n - 1) + "B"
                    else:
                        txt = "".join(rng.choice(alphabet) for _ in range(n))
                        pat = "".join(rng.choice(alphabet) for _ in range(m))
                    for name, func in [("Наивный", naive_search), ("КМП", kmp_search)]:
                        start = time.perf_counter()
                        positions, comparisons = func(txt, pat)
                        elapsed = (time.perf_counter() - start) * 1000
                        rows.append({"N": n, "Алгоритм": name, "Время, мс": elapsed, "Сравнения": comparisons})
                    start = time.perf_counter()
                    find_all(txt, pat)
                    rows.append({"N": n, "Алгоритм": "str.find()", "Время, мс": (time.perf_counter()-start)*1000, "Сравнения": None})
                progress.progress((ix + 1) / max(1, len(sizes)))
            data = pd.DataFrame(rows)
            st.dataframe(data, use_container_width=True, hide_index=True)
            agg = data.groupby(["N", "Алгоритм"], as_index=False).agg({"Время, мс": "mean", "Сравнения": "mean"})
            fig = px.line(agg, x="N", y="Время, мс", color="Алгоритм", markers=True, log_y=True, title="Время поиска (логарифмическая шкала)")
            fig.update_layout(xaxis_title="Длина текста N, символов", yaxis_title="Время, мс")
            st.plotly_chart(fig, use_container_width=True)
            cmp = agg[agg["Сравнения"].notna()]
            fig2 = px.line(cmp, x="N", y="Сравнения", color="Алгоритм", markers=True, title="Количество сравнений")
            st.plotly_chart(fig2, use_container_width=True)
    with tab2:
        lengths = st.multiselect("Длины строк L", [4, 5, 6, 7, 8, 9, 10, 50, 100, 250, 500, 1000], default=[4, 6, 8, 10, 50, 100, 250])
        if st.button("Запустить тест Левенштейна"):
            rows = []
            progress = st.progress(0)
            for ix, length in enumerate(lengths):
                a = make_text(length, "ACGT", 10 + length)
                b = make_text(length, "ACGT", 20 + length)
                if length <= 10:
                    start = time.perf_counter()
                    d, calls = levenshtein_recursive(a, b)
                    rows.append({"L": length, "Алгоритм": "Наивная рекурсия", "Время, мс": (time.perf_counter()-start)*1000, "Операции": calls, "Память, КБ": None})
                for name, func in [("Полная таблица", levenshtein_table), ("Две строки", levenshtein_rolling)]:
                    start = time.perf_counter()
                    (result, *rest), memory = measure_memory(func, a, b)
                    elapsed = (time.perf_counter()-start)*1000
                    ops = rest[-1] if name == "Полная таблица" else rest[-1]
                    rows.append({"L": length, "Алгоритм": name, "Время, мс": elapsed, "Операции": ops, "Память, КБ": memory})
                progress.progress((ix + 1) / max(1, len(lengths)))
            data = pd.DataFrame(rows)
            st.dataframe(data, use_container_width=True, hide_index=True)
            fig = px.line(data, x="L", y="Время, мс", color="Алгоритм", markers=True, log_y=True, title="Время выполнения и теоретические аппроксимации")
            # Для табличного и сжатого ДП подбираем c в модели t=c*L^2.
            # Для наивной рекурсии оцениваем основание a в модели t=c*a^L.
            for algorithm in ["Полная таблица", "Две строки"]:
                subset = data[data["Алгоритм"] == algorithm].dropna(subset=["Время, мс"])
                if len(subset) >= 2:
                    xs = subset["L"].to_numpy(dtype=float)
                    ys = subset["Время, мс"].to_numpy(dtype=float)
                    denom = (xs ** 2 @ (xs ** 2))
                    c_fit = ((xs ** 2) @ ys) / denom if denom else 0.0
                    fig.add_trace(go.Scatter(x=xs, y=c_fit * xs ** 2, mode="lines", name=f"{algorithm}: c·L²"))
            naive_subset = data[data["Алгоритм"] == "Наивная рекурсия"].dropna(subset=["Время, мс"])
            if len(naive_subset) >= 2:
                xs = naive_subset["L"].to_numpy(dtype=float)
                ys = naive_subset["Время, мс"].to_numpy(dtype=float)
                slope, intercept = __import__("numpy").polyfit(xs, __import__("numpy").log(ys), 1)
                fig.add_trace(go.Scatter(x=xs, y=__import__("numpy").exp(intercept + slope * xs), mode="lines", name=f"Рекурсия: c·{__import__('numpy').exp(slope):.2f}^L"))
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Аппроксимации строятся по реально измеренным точкам. Для ДП используется модель c·L², для наивной рекурсии — c·a^L.")
            mem = data.dropna(subset=["Память, КБ"])
            figm = px.line(mem, x="L", y="Память, КБ", color="Алгоритм", markers=True, log_x=True, log_y=True, title="Пиковая дополнительная память (tracemalloc)")
            st.plotly_chart(figm, use_container_width=True)

