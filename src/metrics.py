import numpy as np
import pandas as pd

def sharpe(daily_returns: pd.Series) -> float:
    mu = float(daily_returns.mean())
    sd = float(daily_returns.std(ddof=0))
    if sd == 0:
        return 0.0
    return float(np.sqrt(252) * mu / sd)

def max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    dd = equity / peak - 1.0
    return float(dd.min())

def cagr(equity: pd.Series) -> float:
    if len(equity) < 2:
        return 0.0
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    if years <= 0:
        return 0.0
    return float(equity.iloc[-1] ** (1 / years) - 1)

def summary(bt: pd.DataFrame) -> dict:
    r = bt["net_return"]
    eq = bt["equity"]
    return {
        "cagr": cagr(eq),
        "sharpe": sharpe(r),
        "max_drawdown": max_drawdown(eq),
        "total_return": float(eq.iloc[-1] - 1.0),
        "avg_daily_turnover": float(bt["traded"].mean()),
    }
