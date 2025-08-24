# Streamlit entrypoint for crypto-risk-ml
import streamlit as st
import pandas as pd
import plotly.express as px
from src.config import SYMBOLS
from src.data import load_many
from src.features import build_symbol_dataset
from src.models import train_direction_model, train_vol_model, save_predictions
from src.risk import historical_var, historical_cvar, detect_anomalies
from src.backtest import backtest

st.set_page_config(page_title="Crypto Risk ML", layout="wide")
st.title("📈 Crypto Risk ML — End-to-End Project")

symbol = st.sidebar.selectbox("Symbol", SYMBOLS, index=0)

raw = load_many([symbol])[symbol]
feats = build_symbol_dataset(symbol, raw)

st.subheader(f"Data Preview — {symbol}")
st.dataframe(feats.tail())

with st.spinner("Training direction model..."):
    dir_model, auc, report, test_idx = train_direction_model(feats)
with st.spinner("Training volatility model..."):
    vol_model, mae, vol_pred, idx2 = train_vol_model(feats)

dir_proba_series = pd.Series(
    dir_model.predict_proba(feats.iloc[-len(test_idx):][dir_model.feature_names_in_])[:,1],
    index=feats.index[-len(test_idx):]
)
vol_pred_series = pd.Series(vol_pred, index=idx2)
common = dir_proba_series.index.intersection(vol_pred_series.index)

preds = save_predictions(symbol, common, dir_proba_series.loc[common], vol_pred_series.loc[common])

st.metric("Direction AUC", f"{auc:.3f}")
st.metric("Volatility MAE", f"{mae:.5f}")

rets = feats['Return']
st.write({"VaR@95%": historical_var(rets, 0.95), "CVaR@95%": historical_cvar(rets, 0.95)})

anom = detect_anomalies(feats.join(raw[['Volume']]))
fig = px.scatter(x=feats.index, y=feats['Return'], title="Daily Returns with Anomalies")
fig.add_scatter(x=feats.index[anom==1], y=feats['Return'][anom==1], mode='markers', name='Anomaly')
st.plotly_chart(fig, use_container_width=True)

results, stats = backtest(feats, preds)
fig2 = px.line(x=results.index, y=results['Equity'], title="Equity Curve")
st.plotly_chart(fig2, use_container_width=True)
st.write(stats)
