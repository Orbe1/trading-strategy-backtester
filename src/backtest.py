import pandas as pd

def backtest(
    prices: pd.DataFrame,
    signal: pd.DataFrame,
    fee_bps: float = 1.0,
    slippage_bps: float = 2.0,
) -> pd.DataFrame:
    """
    prices: DataFrame of prices
    signal: DataFrame of desired positions (0/1), same shape

    Uses next-day execution to avoid look-ahead:
      weights = signal.shift(1)

    Costs applied on traded fraction of portfolio:
      traded = sum(abs(delta weights))  (simple + transparent)
      cost = traded * (fee+slip)
    """
    prices = prices.copy()
    signal = signal.reindex(prices.index).fillna(0)

    rets = prices.pct_change().fillna(0)

    # Avoid cheating: today’s signal becomes tomorrow’s position
    weights = signal.shift(1).fillna(0)

    # "How much we traded" (fraction of portfolio moved)
    delta = weights.diff().abs().fillna(0)
    traded = delta.sum(axis=1)

    cost_rate = (fee_bps + slippage_bps) / 10000.0
    costs = traded * cost_rate

    gross = (weights * rets).sum(axis=1)
    net = gross - costs
    equity = (1 + net).cumprod()

    out = pd.DataFrame(
        {
            "gross_return": gross,
            "cost": costs,
            "net_return": net,
            "equity": equity,
            "traded": traded,
        },
        index=prices.index,
    )
    return out