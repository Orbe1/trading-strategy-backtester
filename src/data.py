import pandas as pd
import yfinance as yf

def load_prices(tickers, start="2015-01-01", end=None) -> pd.DataFrame:
    """
    Returns a DataFrame of adjusted close prices with DatetimeIndex.
    Columns = tickers.
    """
    if isinstance(tickers, str):
        tickers_list = [tickers]
    else:
        tickers_list = list(tickers)

    raw = yf.download(
        tickers_list,
        start=start,
        end=end,
        auto_adjust=True,   # adjusted for splits/dividends
        progress=False,
        group_by="column",
    )

    # yfinance returns MultiIndex columns when multiple tickers
    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"].copy()
    else:
        # single ticker: columns like ['Open','High','Low','Close',...]
        close = raw[["Close"]].copy()
        close.columns = tickers_list

    close = close.sort_index()
    close = close.dropna(how="all")
    close = close.ffill().dropna()  # forward fill small gaps, then drop leading NaNs
    return close