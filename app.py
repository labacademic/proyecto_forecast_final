import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from statsmodels.tsa.holtwinters import ExponentialSmoothing

st.set_page_config(page_title="Holt-Winters (Taller)", layout="wide")

# ---------- HEADER SIMPLE ----------
st.title("📈 Taller: Pronóstico con Holt-Winters en Streamlit")

st.markdown("""
Esta app es una demo simple para taller: subes un archivo (CSV/Excel), eliges una columna numérica y generas un pronóstico con Holt-Winters.
- No usamos fechas.
- Trabajamos con el índice original (0, 1, 2, ...).
""")

st.markdown("""
### Instituto de Analítica y Negocios

🌐 [Programa Forecasting con Python](https://www.analiticaynegocios.com/programas/forecasting-con-python)  
📘 [Facebook – Instituto de Analítica y Negocios](https://www.facebook.com/profile.php?id=61582610236088)  
💼 [LinkedIn – Instituto de Analítica y Negocios](https://www.linkedin.com/company/instituto-de-anal%C3%ADtica-y-negocios/)
""")

st.divider()

# ---------- INPUT FILE ----------
file = st.file_uploader("📤 Sube un CSV o Excel", type=["csv", "xlsx", "xls"])
if file is None:
    st.stop()

# ---------- READ FILE ----------
name = file.name.lower()
if name.endswith(".csv"):
    df = pd.read_csv(file)
else:
    xls = pd.ExcelFile(file)
    sheet = st.selectbox("📄 Hoja (Excel)", xls.sheet_names)
    df = pd.read_excel(xls, sheet_name=sheet)

st.subheader("👀 Vista previa")
st.dataframe(df.head(5), use_container_width=True)

# ---------- SELECT COLUMN ----------
cols = df.columns.tolist()
y_col = st.selectbox("🎯 Columna objetivo (y)", cols)

# ---------- SERIES ----------
y = pd.to_numeric(df[y_col], errors="coerce").dropna()
y.index = np.arange(len(y))  # forzar índice simple 0..n-1

st.write("✅ Observaciones usadas:", len(y))

# ---------- PARAMS ----------
st.sidebar.header("⚙️ Parámetros")
h = st.sidebar.number_input("Horizonte (h)", min_value=1, value=12, step=1)
m = st.sidebar.number_input("Período estacional (m)", min_value=1, value=12, step=1)
trend = st.sidebar.selectbox("Trend", ["add", "mul", "none"])
seasonal = st.sidebar.selectbox("Seasonal", ["add", "mul", "none"])

run = st.sidebar.button("🚀 Ejecutar Holt-Winters", type="primary")
if not run:
    st.stop()

# ---------- FIT + FORECAST ----------
try:
    model = ExponentialSmoothing(
        y,
        trend=None if trend == "none" else trend,
        seasonal=None if seasonal == "none" else seasonal,
        seasonal_periods=int(m) if seasonal != "none" else None
    ).fit()

    fc_raw = model.forecast(int(h))
    future_index = np.arange(len(y), len(y) + int(h))
    fc = pd.Series(fc_raw.values, index=future_index, name="holt_winters")

except Exception as e:
    st.error(f"❌ Falló Holt-Winters: {e}")
    st.stop()

# ---------- PLOT ----------
st.subheader("📊 Serie real vs pronóstico")

fig = go.Figure()
fig.add_trace(go.Scatter(x=y.index, y=y.values, mode="lines", name="Real"))
fig.add_trace(go.Scatter(x=fc.index, y=fc.values, mode="lines", name="Holt-Winters"))
fig.update_layout(hovermode="x unified")

st.plotly_chart(fig, use_container_width=True)

# ---------- OUTPUT TABLE (FIX KeyError) ----------
# Clave: crear 'out' con índice extendido para incluir futuro
full_index = np.arange(0, len(y) + int(h))
out = pd.DataFrame(index=full_index)

out.loc[y.index, "real"] = y.values
out.loc[fc.index, "holt_winters"] = fc.values  # ya existe el índice => NO KeyError

st.subheader("📄 Resultados")
st.dataframe(out.tail(30), use_container_width=True)

# descarga rápida
csv_bytes = out.reset_index().rename(columns={"index": "t"}).to_csv(index=False).encode("utf-8")
st.download_button("⬇️ Descargar resultados (CSV)", data=csv_bytes, file_name="resultado_holt_winters.csv")
