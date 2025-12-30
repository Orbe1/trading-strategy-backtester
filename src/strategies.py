import pandas as pd

def time_series_momentum(prices: pd.DataFrame, lookback: int, rebalance: str = "D") -> pd.DataFrame:
    """
    Long/cash momentum:
      - compute N-day return
      - long (1) if > 0 else cash (0)

    rebalance:
      "D" = can change daily
      "M" = only update monthly (often more stable + lower turnover)
    """
    mom = prices.pct_change(lookback)
    sig = (mom > 0).astype(int).fillna(0)

    if rebalance != "D":
        # only allow signal changes at rebalance dates
        sig = sig.resample(rebalance).last()
        sig = sig.reindex(prices.index).ffill().fillna(0)

    return sig
