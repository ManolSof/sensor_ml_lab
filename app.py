from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.ml_engine import compare_knn_rf
from src.sensor_sim import apply_imperfections, compute_channel_bounds

st.set_page_config(page_title="Sensor ML Lab", layout="wide")
st.title("Sensor ML Lab")

st.sidebar.header("Δεδομένα")
uploaded_file = st.sidebar.file_uploader("Ανέβασμα CSV", type=["csv"])

local_csvs = sorted(Path("data").glob("*.csv")) if Path("data").exists() else []
selected_local = None
if uploaded_file is None and local_csvs:
    selected_local = st.sidebar.selectbox(
        "Αρχείο από φάκελο data/",
        local_csvs,
        format_func=lambda p: p.name,
    )

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
elif selected_local is not None:
    df = pd.read_csv(selected_local)
else:
    st.info("Ανέβασε ένα CSV ή πρόσθεσε αρχεία στον φάκελο data/.")
    st.stop()

all_cols = df.columns.tolist()
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

target_col = st.sidebar.selectbox("Target (κλάση)", all_cols, index=len(all_cols) - 1)
default_sensors = [c for c in numeric_cols if c != target_col]
sensor_cols = st.sidebar.multiselect(
    "Αισθητήρες (features)", numeric_cols, default=default_sensors
)

if not sensor_cols:
    st.warning("Επίλεξε τουλάχιστον έναν αισθητήρα.")
    st.stop()

st.sidebar.header("Ρυθμίσεις προσομοίωσης")
use_noise = st.sidebar.checkbox("Θόρυβος AWGN", value=True)
snr_db = st.sidebar.slider("SNR (dB)", -5.0, 40.0, 10.0, 1.0, disabled=not use_noise)

use_adc = st.sidebar.checkbox("Κβάντιση ADC", value=True)
adc_bits = st.sidebar.slider("Ανάλυση ADC (bits)", 2, 16, 4, 1, disabled=not use_adc)
if use_adc:
    st.sidebar.caption(f"Επίπεδα κβάντισης: {2 ** adc_bits:,}")

mode = st.sidebar.radio(
    "Εφαρμογή ατελειών",
    ["Μόνο στο Test set", "Και σε Train & Test"],
)
degrade_train = mode == "Και σε Train & Test"

st.subheader("Προεπισκόπηση δεδομένων")
st.write(
    f"Δείγματα: {len(df):,} | Αισθητήρες: {len(sensor_cols)} | Κλάσεις: {df[target_col].nunique()}"
)
st.dataframe(df.head(10))

st.subheader("Σύγκριση σήματος")
preview_col = st.selectbox("Αισθητήρας για προβολή", sensor_cols)
col_clean = df[[preview_col]].dropna()
n_points = min(200, len(col_clean))
preview_df = col_clean.iloc[:n_points]

bounds_preview = compute_channel_bounds(col_clean, [preview_col])
modified_df = apply_imperfections(
    preview_df,
    [preview_col],
    use_noise=use_noise,
    snr_db=snr_db,
    use_adc=use_adc,
    adc_bits=adc_bits,
    bounds=bounds_preview,
)

fig_sig = go.Figure()
fig_sig.add_trace(
    go.Scatter(y=preview_df[preview_col], mode="lines", name="Αρχικό")
)
fig_sig.add_trace(
    go.Scatter(
        y=modified_df[preview_col],
        mode="lines",
        name="Τροποποιημένο",
        line=dict(dash="dot"),
    )
)
fig_sig.update_layout(xaxis_title="Δείγμα", yaxis_title=preview_col, height=350)
st.plotly_chart(fig_sig)

st.subheader("Σύγκριση KNN και Random Forest")
if st.button("Εκτέλεση πειράματος", type="primary"):
    with st.spinner("Τρέχουν τα μοντέλα..."):
        results_df = compare_knn_rf(
            df,
            sensor_cols,
            target_col,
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
        title="Accuracy πριν και μετά",
    )
    st.plotly_chart(fig_bar)