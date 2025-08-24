import numpy as np
import pandas as pd
from .risk import historical_var

def position_size(vol_pred, max_risk=0.01, vol_floor=1e-4):
    vol_pred = np.maximum(vol_pred, vol_floor)
    w = max_risk / vol_pred
    return np.clip(w, 0, 1)

def long_flat_strategy(dir_proba, threshold=0.55):
    return (dir_proba >= threshold).astype(int)

def backtest(df_feats: pd.DataFrame, preds: pd.DataFrame, alpha=0.95):
    common = df_feats.index.intersection(preds.index)
    rets = df_feats.loc[common, 'Return']
    dir_sig = long_flat_strategy(preds.loc[common,'Direction_Prob'])
    vol_w = position_size(preds.loc[common,'Volatility_Pred'])
    pnl = dir_sig.shift().fillna(0) * vol_w.shift().fillna(0) * rets
    cum_pnl = (1 + pnl).cumprod()
    stats = {
        'Total Return': cum_pnl.iloc[-1] - 1,
        'CAGR (approx)': cum_pnl.iloc[-1] ** (252/len(cum_pnl)) - 1,
        'Max Drawdown': (cum_pnl / cum_pnl.cummax() - 1).min(),
        'Hit Rate': (pnl > 0).mean()
    }
    out = pd.DataFrame({
        'Return': rets,
        'Signal': dir_sig,
        'Weight': vol_w,
        'PnL': pnl,
        'Equity': cum_pnl
    })
    return out, stats
