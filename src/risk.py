import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

def historical_var(returns: pd.Series, alpha: float = 0.95):
    if returns.isna().any():
        returns = returns.dropna()
    cutoff = np.percentile(returns, (1 - alpha) * 100)
    return cutoff

def historical_cvar(returns: pd.Series, alpha: float = 0.95):
    if returns.isna().any():
        returns = returns.dropna()
    var = historical_var(returns, alpha)
    tail = returns[returns <= var]
    return tail.mean() if len(tail) else var

def detect_anomalies(df: pd.DataFrame):
    X = pd.DataFrame({
        'ret': df['Return'],
        'vol': df['Volume']
    }).replace([np.inf, -np.inf], np.nan).dropna()
    X = (X - X.mean())/X.std(ddof=0)
    iso = IsolationForest(contamination=0.02, random_state=42)
    scores = iso.fit_predict(X)
    anomalies = X.index[scores == -1]
    out = pd.Series(0, index=df.index)
    out.loc[anomalies] = 1
    return out
