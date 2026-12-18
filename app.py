from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Лондон за ночь", layout="wide")
st.title("Сколько стоит ночь в Лондоне?")
st.caption("Прогноз цены в фунтах за ночь. Для сравнения загрузи два CSV со столбцом prediction или price.")


def prochitat(fail):
    tabl = pd.read_csv(fail)
    for kolonka in ["prediction", "price"]:
        if kolonka in tabl:
            ceny = pd.to_numeric(tabl[kolonka], errors="coerce")
            ceny = ceny[np.isfinite(ceny) & (ceny >= 0)]
            if ceny.empty:
                raise ValueError("В колонке нет подходящих цен.")
            if len(ceny) < len(tabl):
                st.warning(f"Пропущено строк с некорректной ценой: {len(tabl) - len(ceny)}")
            return ceny
    raise ValueError("Нужен столбец prediction или price.")


faily = sorted(Path("models").glob("ceny_*.csv"))
vyborki = {}
for i, imya in enumerate(["Было", "Стало"]):
    with st.columns(1)[0]:
        fail = st.file_uploader(imya, type="csv")
        if fail is None and len(faily) >= 2:
            fail = faily[0 if i == 0 else -1]
            st.caption(f"Пример из ноутбука: {fail.name}")
        if fail is None:
            continue
        try:
            s = prochitat(fail)
        except (ValueError, OSError) as oshibka:
            st.error(str(oshibka))
            continue
        vyborki[imya] = s
        for mesto, podpis, chislo in zip(st.columns(4), ["Объектов", "Средняя", "Медиана", "90-й процентиль"],
                                         [len(s), s.mean(), s.median(), s.quantile(0.9)]):
            mesto.metric(podpis, int(chislo) if podpis == "Объектов" else f"£{chislo:.2f}")

if not vyborki:
    st.info("Загрузи CSV или запусти 03_mlflow.ipynb для примеров.")
    st.stop()

granicy = np.histogram_bin_edges(pd.concat(vyborki.values()), bins=20)
doli = {}
kvantili = {}
for imya, s in vyborki.items():
    doli[imya] = np.histogram(s, bins=granicy)[0] * 100 / len(s)
    kvantili[imya] = s.quantile(np.arange(1, 100) / 100).to_numpy()

st.subheader("Где больше квартир подешевле?")
st.bar_chart(pd.DataFrame(doli, index=granicy[:-1].round(2)), stack=False,
             x_label="Начало ценового интервала, £", y_label="Доля объектов, %")
st.subheader("Цены от самых дешёвых до самых дорогих")
st.line_chart(pd.DataFrame(kvantili, index=range(1, 100)), x_label="Процентиль", y_label="Цена, £")
if len(vyborki) == 2:
    raznica = vyborki["Стало"].median() - vyborki["Было"].median()
    st.write(f"Изменение медианы: {raznica:+.2f} £ за ночь.")
