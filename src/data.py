import pandas as pd
import yfinance as yf
from .config import RAW_DIR, LOOKBACK_DAYS
from datetime import datetime, timedelta

def load_ohlcv(symbol: str) -> pd.DataFrame:
    end = datetime.utcnow()
    start = end - timedelta(days=LOOKBACK_DAYS)
    path = RAW_DIR / f"{symbol.replace('-', '_')}.csv"
    if path.exists():
        df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    else:
        df = yf.download(symbol, start=start.date(), end=end.date(), auto_adjust=False)
        df.index.name = "Date"
        df.to_csv(path)
    return df.dropna()

def load_many(symbols):
    return {s: load_ohlcv(s) for s in symbols}
