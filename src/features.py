import numpy as np
import pandas as pd
from .config import PROC_DIR, PRED_HORIZON

def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    roll_up = up.ewm(alpha=1/period, adjust=False).mean()
    roll_down = down.ewm(alpha=1/period, adjust=False).mean()
    rs = roll_up / (roll_down + 1e-9)
    return 100 - (100 / (1 + rs))

def macd(series: pd.Series, fast=12, slow=26, signal=9):
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - signal_line
    return macd_line, signal_line, hist

def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high_low = df['High'] - df['Low']
    high_close = (df['High'] - df['Close'].shift()).abs()
    low_close = (df['Low'] - df['Close'].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out['Return'] = out['Close'].pct_change()
    out['LogRet'] = np.log1p(out['Return'])
    out['RealizedVol'] = out['LogRet'].rolling(21).std() * np.sqrt(252)
    out['MA_10'] = out['Close'].rolling(10).mean()
    out['MA_50'] = out['Close'].rolling(50).mean()
    out['MA_200'] = out['Close'].rolling(200).mean()
    out['RSI_14'] = rsi(out['Close'], 14)
    macd_line, signal, hist = macd(out['Close'])
    out['MACD'] = macd_line
    out['MACD_Signal'] = signal
    out['MACD_Hist'] = hist
    out['ATR_14'] = atr(out, 14)

    out['FwdRet_1d'] = out['Return'].shift(-PRED_HORIZON)
    out['Direction'] = (out['FwdRet_1d'] > 0).astype(int)
    out['FwdVol_1d'] = out['LogRet'].shift(-1).abs()

    out = out.dropna().copy()
    return out

def build_symbol_dataset(symbol: str, raw: pd.DataFrame) -> pd.DataFrame:
    feats = build_features(raw)
    path = PROC_DIR / f"{symbol.replace('-', '_')}_features.parquet"
    feats.to_parquet(path)
    return feats
