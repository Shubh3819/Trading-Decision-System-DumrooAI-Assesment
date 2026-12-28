from __future__ import annotations
import numpy as np
import pandas as pd

def synthetic_prices(years: int = 5, seed: int = 17) -> pd.DataFrame:
    """Create reproducible OHLCV observations for an offline product demonstration."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=252 * years)
    n = len(dates)
    regime = np.where((np.arange(n) // 90) % 3 == 0, 0.00045,
             np.where((np.arange(n) // 90) % 3 == 1, -0.00015, 0.00012))
    shocks = rng.normal(regime, 0.012, n)
    close = 1800 * np.exp(np.cumsum(shocks))
    open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, 0.003, n))
    spread = np.abs(rng.normal(0.009, 0.004, n))
    high = np.maximum(open_, close) * (1 + spread)
    low = np.minimum(open_, close) * (1 - spread)
    volume = rng.lognormal(mean=15.2, sigma=0.28, size=n).astype(int)
    return pd.DataFrame({"Date": dates, "Open": open_, "High": high, "Low": low,
                         "Close": close, "Volume": volume})

def load_market_data(ticker: str, years: int, source: str) -> pd.DataFrame:
    if source == "Synthetic demo data":
        df = synthetic_prices(years)
    else:
        try:
            import yfinance as yf
        except ImportError as exc:
            raise RuntimeError("Install yfinance to use Yahoo Finance data.") from exc
        df = yf.download(ticker, period=f"{years}y", interval="1d", auto_adjust=True, progress=False)
        if df.empty:
            raise ValueError(f"No daily observations returned for {ticker}. Check the symbol or try again.")
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.reset_index()
        df.columns = [str(c).title() for c in df.columns]
        if "Datetime" in df.columns and "Date" not in df.columns:
            df = df.rename(columns={"Datetime": "Date"})
        df = df[["Date", "Open", "High", "Low", "Close", "Volume"]]
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
    df = df.dropna(subset=["Date", "Open", "High", "Low", "Close"]).sort_values("Date")
    df = df.drop_duplicates("Date").reset_index(drop=True)
    if len(df) < 300:
        raise ValueError("At least 300 daily rows are required for indicator warm-up and evaluation.")
    if source == "Yahoo Finance" and (df["Date"].max() - df["Date"].min()).days < 700:
        raise ValueError("The assessment requires at least two years of daily history; choose a longer period.")
    return df
