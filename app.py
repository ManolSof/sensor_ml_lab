from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.ml_engine import compare_knn_rf
from src.sensor_sim import apply_imperfections, compute_channel_bounds

st.set_page_config(page_title="Sensor ML Lab (v1)", layout="wide")
st.title("Sensor ML Lab — Πρώτη Εφαρμογή (Θόρυβος & ADC)")

# --- 1. Φόρτωση CSV (από upload ή από τον φάκελο data/) ---
st.sidebar.header("1. Επιλογή CSV")
uploaded_file = st.sidebar.file_uploader("Ανέβασε αρχείο CSV", type=["csv"])

local_csvs = sorted(Path("data").glob("*.csv")) if Path("data").exists() else []
selected_local = None
if uploaded_file is None and local_csvs:
    selected_local = st.sidebar.selectbox(
        "Ή επίλεξε dataset από τον φάκελο data/",
        options=local_csvs,
        format_func=lambda p: p.name,
    )

df = None
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
elif selected_local is not None:
    df = pd.read_csv(selected_local)

if df is None:
    st.info(
        "Ανέβασε ένα CSV από την πλαϊνή μπάρα ή βάλε τα 3 CSV datasets μέσα στον φάκελο `data/`."
    )
    st.stop()

# Επιλογή στήλης-στόχου (Target) και αριθμητικών στηλών αισθητήρων (Features)
all_cols = df.columns.tolist()
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

target_col = st.sidebar.selectbox(
    "Στήλη κατηγορίας (Target)", options=all_cols, index=len(all_cols) - 1
)
default_sensors = [c for c in numeric_cols if c != target_col]
sensor_cols = st.sidebar.multiselect(
    "Στήλες αισθητήρων (Features)", options=numeric_cols, default=default_sensors
)

if not sensor_cols:
    st.warning("Επίλεξε τουλάχιστον μία στήλη αισθητήρα.")
    st.stop()

# --- 2. Ρυθμίσεις Θορύβου, ADC και Πειραματικού Σεναρίου ---
st.sidebar.header("2. Τροποποίηση Δεδομένων")
use_noise = st.sidebar.checkbox("Προσθήκη Θορύβου (AWGN)", value=True)
snr_db = st.sidebar.slider(
    "SNR (dB) — μικρότερο = πιο πολύς θόρυβος",
    min_value=-5.0,
    max_value=40.0,
    value=10.0,
    step=1.0,
    disabled=not use_noise,
)

use_adc = st.sidebar.checkbox("Προσομοίωση Ανάλυσης ADC", value=True)
adc_bits = st.sidebar.slider(
    "Ανάλυση ADC (bits)",
    min_value=2,
    max_value=16,
    value=4,
    step=1,
    disabled=not use_adc,
)

mode = st.sidebar.radio(
    "Πού εφαρμόζονται οι ατέλειες;",
    options=[
        "Μόνο στο Test set (Train Clean → Test Degraded)",
        "Και σε Train & Test (Train Degraded → Test Degraded)",
    ],
)
degrade_train = mode.startswith("Και σε Train")

# --- 3. Προεπισκόπηση πίνακα και γραφήματος σήματος (Πριν vs Μετά) ---
st.subheader("Προεπισκόπηση Δεδομένων")
st.write(
    f"**Δείγματα:** {len(df):,} | **Αισθητήρες:** {len(sensor_cols)} | **Κλάσεις:** {df[target_col].nunique()}"
)
st.dataframe(df.head(10))

st.subheader("Επίδραση Θορύβου & ADC στο Σήμα")
preview_col = st.selectbox("Επίλεξε αισθητήρα για προβολή", sensor_cols)
n_points = min(200, len(df))

# Εφαρμογή ατελειών στα πρώτα 200 δείγματα του επιλεγμένου αισθητήρα για οπτικό έλεγχο
bounds_preview = compute_channel_bounds(df, [preview_col])
df_mod_preview = apply_imperfections(
    df[[preview_col]].iloc[:n_points],
    sensor_cols=[preview_col],
    use_noise=use_noise,
    snr_db=snr_db,
    use_adc=use_adc,
    adc_bits=adc_bits,
    bounds=bounds_preview,
    random_state=42,
)

fig_sig = go.Figure()
fig_sig.add_trace(
    go.Scatter(y=df[preview_col].iloc[:n_points], mode="lines", name="Πριν (Αρχικό)")
)
fig_sig.add_trace(
    go.Scatter(
        y=df_mod_preview[preview_col],
        mode="lines",
        name="Μετά (Τροποποιημένο)",
        line=dict(dash="dot"),
    )
)
fig_sig.update_layout(xaxis_title="Δείγμα", yaxis_title=preview_col, height=350)
st.plotly_chart(fig_sig)

# --- 4. Εκτέλεση πειράματος ML και εμφάνιση αποτελεσμάτων ---
st.subheader("Σύγκριση Απόδοσης: KNN vs Random Forest")
if st.button("Εκτέλεση Πειράματος", type="primary"):
    with st.spinner("Εκπαίδευση και αξιολόγηση μοντέλων..."):
        results_df = compare_knn_rf(
            df=df,
            sensor_cols=sensor_cols,
            target_col=target_col,
            use_noise=use_noise,
            snr_db=snr_db,
            use_adc=use_adc,
            adc_bits=adc_bits,
            degrade_train=degrade_train,
        )

    st.dataframe(
        results_df.style.format({"Accuracy": "{:.2%}", "F1-score": "{:.2%}"})
    )

    fig_bar = px.bar(
        results_df,
        x="Αλγόριθμος",
        y="Accuracy",
        color="Δεδομένα",
        barmode="group",
        range_y=[0, 1.05],
        text_auto=".2%",
        title="Accuracy Πριν vs Μετά την Τροποποίηση",
    )
    st.plotly_chart(fig_bar)