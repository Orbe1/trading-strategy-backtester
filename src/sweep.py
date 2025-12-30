import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .data import load_prices
from .strategies import time_series_momentum
from .backtest import backtest
from .metrics import summary

MIN_TRAIN_TRADES = 20
MIN_TEST_TRADES = 20
MIN_TEST_YEARS = 2.0
NEIGHBOR_RADIUS = 2  # lookback steps on each side
WF_TRAIN_YEARS = 3
WF_TEST_MONTHS = 6
WF_STEP_MONTHS = 6

def _max_consecutive_losses(values: list[float]) -> int:
    streak = 0
    max_streak = 0
    for v in values:
        if v < 0:
            streak += 1
            if streak > max_streak:
                max_streak = streak
        else:
            streak = 0
    return max_streak

def trade_metrics(returns: pd.Series, weights: pd.Series) -> dict:
    returns = returns.fillna(0)
    weights = weights.reindex(returns.index).fillna(0)
    if returns.empty:
        return {
            "avg_daily_turnover": 0.0,
            "num_trades": 0,
            "avg_holding_days": 0.0,
            "exposure": 0.0,
            "cash": 1.0,
            "volatility": 0.0,
            "trade_win_rate": 0.0,
            "max_consecutive_losing_trades": 0,
        }

    turnover = float(weights.diff().abs().fillna(0).mean())
    exposure = float(weights.mean())
    cash = float(1.0 - exposure)
    volatility = float(returns.std(ddof=0) * np.sqrt(252))

    in_pos = weights > 0
    if in_pos.any():
        arr = in_pos.values
        starts = np.where(arr & ~np.r_[False, arr[:-1]])[0]
        ends = np.where(~arr & np.r_[False, arr[:-1]])[0]

        trade_returns = []
        hold_lengths = []
        end_ptr = 0
        for s in starts:
            if end_ptr < len(ends):
                e = ends[end_ptr] - 1
                end_ptr += 1
            else:
                e = len(arr) - 1
            if e < s:
                e = s
            seg = returns.iloc[s : e + 1]
            trade_returns.append(float((1 + seg).prod() - 1))
            hold_lengths.append(int(e - s + 1))

        num_trades = len(trade_returns)
        avg_holding_days = float(np.mean(hold_lengths)) if hold_lengths else 0.0
        trade_win_rate = float(np.mean([r > 0 for r in trade_returns])) if trade_returns else 0.0
        max_consecutive_losing_trades = _max_consecutive_losses(trade_returns)
    else:
        num_trades = 0
        avg_holding_days = 0.0
        trade_win_rate = 0.0
        max_consecutive_losing_trades = 0

    return {
        "avg_daily_turnover": turnover,
        "num_trades": num_trades,
        "avg_holding_days": avg_holding_days,
        "exposure": exposure,
        "cash": cash,
        "volatility": volatility,
        "trade_win_rate": trade_win_rate,
        "max_consecutive_losing_trades": max_consecutive_losing_trades,
    }

def run():
    os.makedirs("results", exist_ok=True)
    plots_dir = os.path.join("results", "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # Use multiple tickers so your resume claim “500+ variations” is real.
    tickers = ["SPY", "QQQ", "IWM", "EFA", "TLT"]  # mix of equity + bonds
    start = "2015-01-01"

    # 120+ lookbacks * 5 tickers = 600+ runs
    lookbacks = list(range(20, 261, 2))  # 20..260 step 2
    lookback_step = lookbacks[1] - lookbacks[0] if len(lookbacks) > 1 else 1
    rebalance = "M"  # "D" or "M" (monthly often looks cleaner + less churn)

    fee_bps = 1.0
    slippage_bps = 2.0

    prices = load_prices(tickers, start=start)

    # Train/test split to avoid fooling yourself
    split_date = "2022-12-31"

    rows = []
    baseline_rows = []
    bt_cache = {}
    weights_cache = {}
    for t in tickers:
        p = prices[[t]].dropna()
        train_mask = p.index <= split_date
        test_mask = p.index > split_date
        train_years = (
            (p.index[train_mask][-1] - p.index[train_mask][0]).days / 365.25
            if train_mask.any()
            else 0.0
        )
        test_years = (
            (p.index[test_mask][-1] - p.index[test_mask][0]).days / 365.25
            if test_mask.any()
            else 0.0
        )

        bt_cache[t] = {}
        weights_cache[t] = {}

        bh_rets = p.pct_change().fillna(0).iloc[:, 0]
        bh_equity = (1 + bh_rets).cumprod()
        bh = pd.DataFrame(
            {
                "net_return": bh_rets,
                "equity": bh_equity,
                "traded": 0.0,
            },
            index=p.index,
        )
        bh_train = summary(bh.loc[train_mask])
        bh_test = summary(bh.loc[test_mask])
        baseline_rows.append(
            {
                "ticker": t,
                "train_bh_sharpe": bh_train["sharpe"],
                "train_bh_cagr": bh_train["cagr"],
                "train_bh_mdd": bh_train["max_drawdown"],
                "test_bh_sharpe": bh_test["sharpe"],
                "test_bh_cagr": bh_test["cagr"],
                "test_bh_mdd": bh_test["max_drawdown"],
            }
        )

        for lb in lookbacks:
            sig = time_series_momentum(p, lookback=lb, rebalance=rebalance)
            bt = backtest(p, sig, fee_bps=fee_bps, slippage_bps=slippage_bps)
            weights = sig.shift(1).fillna(0).iloc[:, 0]
            bt_cache[t][lb] = bt
            weights_cache[t][lb] = weights

            train_stats = summary(bt.loc[train_mask])
            test_stats = summary(bt.loc[test_mask])
            train_trade = trade_metrics(bt.loc[train_mask, "net_return"], weights.loc[train_mask])
            test_trade = trade_metrics(bt.loc[test_mask, "net_return"], weights.loc[test_mask])

            rows.append({
                "ticker": t,
                "lookback": lb,
                "rebalance": rebalance,
                "train_sharpe": train_stats["sharpe"],
                "train_cagr": train_stats["cagr"],
                "train_mdd": train_stats["max_drawdown"],
                "test_sharpe": test_stats["sharpe"],
                "test_cagr": test_stats["cagr"],
                "test_mdd": test_stats["max_drawdown"],
                "train_years": train_years,
                "test_years": test_years,
                "train_avg_daily_turnover": train_trade["avg_daily_turnover"],
                "train_num_trades": train_trade["num_trades"],
                "train_avg_holding_days": train_trade["avg_holding_days"],
                "train_exposure": train_trade["exposure"],
                "train_cash": train_trade["cash"],
                "train_volatility": train_trade["volatility"],
                "train_trade_win_rate": train_trade["trade_win_rate"],
                "train_max_consecutive_losing_trades": train_trade["max_consecutive_losing_trades"],
                "test_avg_daily_turnover": test_trade["avg_daily_turnover"],
                "test_num_trades": test_trade["num_trades"],
                "test_avg_holding_days": test_trade["avg_holding_days"],
                "test_exposure": test_trade["exposure"],
                "test_cash": test_trade["cash"],
                "test_volatility": test_trade["volatility"],
                "test_trade_win_rate": test_trade["trade_win_rate"],
                "test_max_consecutive_losing_trades": test_trade["max_consecutive_losing_trades"],
            })

    df = pd.DataFrame(rows)
    baseline = pd.DataFrame(baseline_rows)

    # Pick best per ticker by TRAIN sharpe with a minimum-trades filter.
    def select_best(group: pd.DataFrame) -> pd.DataFrame:
        eligible = group[group["train_num_trades"] >= MIN_TRAIN_TRADES]
        used_min_trades = True
        if eligible.empty:
            eligible = group
            used_min_trades = False
        best_row = (
            eligible.sort_values(
                ["train_sharpe", "train_mdd", "train_avg_daily_turnover", "train_num_trades"],
                ascending=[False, False, True, False],
            )
            .head(1)
            .copy()
        )
        best_row["used_min_train_trades"] = used_min_trades
        return best_row

    best = df.groupby("ticker", group_keys=False).apply(select_best)
    best = best.merge(baseline, on="ticker", how="left")

    rename_cols = {
        "train_sharpe": "train_risk_adjusted_return",
        "test_sharpe": "test_risk_adjusted_return",
        "train_cagr": "train_avg_yearly_return",
        "test_cagr": "test_avg_yearly_return",
        "train_mdd": "train_worst_drawdown",
        "test_mdd": "test_worst_drawdown",
        "train_bh_sharpe": "train_bh_risk_adjusted_return",
        "test_bh_sharpe": "test_bh_risk_adjusted_return",
        "train_bh_cagr": "train_bh_avg_yearly_return",
        "test_bh_cagr": "test_bh_avg_yearly_return",
        "train_bh_mdd": "train_bh_worst_drawdown",
        "test_bh_mdd": "test_bh_worst_drawdown",
    }
    df = df.rename(columns=rename_cols)
    best = best.rename(columns=rename_cols)

    neighbor_span = NEIGHBOR_RADIUS * lookback_step
    df["train_neighbor_avg_risk_adjusted_return"] = np.nan
    df["test_neighbor_avg_risk_adjusted_return"] = np.nan
    for t, group in df.groupby("ticker"):
        for idx, row in group.iterrows():
            lb = row["lookback"]
            neighbors = group[
                (group["lookback"] >= lb - neighbor_span)
                & (group["lookback"] <= lb + neighbor_span)
            ]
            df.at[idx, "train_neighbor_avg_risk_adjusted_return"] = neighbors[
                "train_risk_adjusted_return"
            ].mean()
            df.at[idx, "test_neighbor_avg_risk_adjusted_return"] = neighbors[
                "test_risk_adjusted_return"
            ].mean()

    best = best.merge(
        df[
            [
                "ticker",
                "lookback",
                "train_neighbor_avg_risk_adjusted_return",
                "test_neighbor_avg_risk_adjusted_return",
            ]
        ],
        on=["ticker", "lookback"],
        how="left",
    )
    best = best.set_index("ticker")
    tickers_used = [t for t in tickers if t in best.index]
    best = best.loc[tickers_used].reset_index()

    best_params = best[
        [
            "ticker",
            "lookback",
            "rebalance",
            "train_risk_adjusted_return",
            "train_avg_yearly_return",
            "train_worst_drawdown",
            "train_years",
            "train_avg_daily_turnover",
            "train_num_trades",
            "train_avg_holding_days",
            "train_exposure",
            "train_cash",
            "train_volatility",
            "train_trade_win_rate",
            "train_max_consecutive_losing_trades",
            "used_min_train_trades",
        ]
    ]

    report = best.copy()
    report["test_delta_risk_adjusted_return_vs_bh"] = (
        report["test_risk_adjusted_return"] - report["test_bh_risk_adjusted_return"]
    )
    report["test_delta_avg_yearly_return_vs_bh"] = (
        report["test_avg_yearly_return"] - report["test_bh_avg_yearly_return"]
    )
    report["test_delta_worst_drawdown_vs_bh"] = (
        report["test_worst_drawdown"] - report["test_bh_worst_drawdown"]
    )
    report["train_trades_ok"] = report["train_num_trades"] >= MIN_TRAIN_TRADES
    report["test_trades_ok"] = report["test_num_trades"] >= MIN_TEST_TRADES
    report["test_years_ok"] = report["test_years"] >= MIN_TEST_YEARS
    report["test_quality_ok"] = report["test_trades_ok"] | report["test_years_ok"]

    walk_rows = []
    for t in tickers_used:
        p = prices[[t]].dropna()
        idx = p.index
        if idx.empty:
            continue

        train_start = idx.min()
        last_date = idx.max()
        fold = 0

        while True:
            train_end = train_start + pd.DateOffset(years=WF_TRAIN_YEARS)
            test_end = train_end + pd.DateOffset(months=WF_TEST_MONTHS)
            if test_end > last_date:
                break

            train_idx = idx[(idx >= train_start) & (idx < train_end)]
            test_idx = idx[(idx >= train_end) & (idx < test_end)]
            if train_idx.empty or test_idx.empty:
                break

            train_mask = idx.isin(train_idx)
            test_mask = idx.isin(test_idx)

            candidates = []
            for lb in lookbacks:
                bt = bt_cache[t].get(lb)
                weights = weights_cache[t].get(lb)
                if bt is None or weights is None:
                    continue
                train_stats = summary(bt.loc[train_mask])
                train_trade = trade_metrics(bt.loc[train_mask, "net_return"], weights.loc[train_mask])
                candidates.append(
                    {
                        "lookback": lb,
                        "train_sharpe": train_stats["sharpe"],
                        "train_cagr": train_stats["cagr"],
                        "train_mdd": train_stats["max_drawdown"],
                        "train_avg_daily_turnover": train_trade["avg_daily_turnover"],
                        "train_num_trades": train_trade["num_trades"],
                    }
                )

            if not candidates:
                break

            cand_df = pd.DataFrame(candidates)
            eligible = cand_df[cand_df["train_num_trades"] >= MIN_TRAIN_TRADES]
            used_min_trades = True
            if eligible.empty:
                eligible = cand_df
                used_min_trades = False

            chosen = eligible.sort_values(
                ["train_sharpe", "train_mdd", "train_avg_daily_turnover", "train_num_trades"],
                ascending=[False, False, True, False],
            ).iloc[0]

            lb = int(chosen["lookback"])
            bt = bt_cache[t][lb]
            weights = weights_cache[t][lb]

            train_trade_full = trade_metrics(bt.loc[train_mask, "net_return"], weights.loc[train_mask])
            test_stats = summary(bt.loc[test_mask])
            test_trade_full = trade_metrics(bt.loc[test_mask, "net_return"], weights.loc[test_mask])

            train_years = (
                (train_idx[-1] - train_idx[0]).days / 365.25 if len(train_idx) > 1 else 0.0
            )
            test_years = (
                (test_idx[-1] - test_idx[0]).days / 365.25 if len(test_idx) > 1 else 0.0
            )

            fold += 1
            walk_rows.append(
                {
                    "ticker": t,
                    "fold": fold,
                    "train_start": train_idx[0].date().isoformat(),
                    "train_end": train_idx[-1].date().isoformat(),
                    "test_start": test_idx[0].date().isoformat(),
                    "test_end": test_idx[-1].date().isoformat(),
                    "lookback": lb,
                    "train_risk_adjusted_return": float(chosen["train_sharpe"]),
                    "train_avg_yearly_return": float(chosen["train_cagr"]),
                    "train_worst_drawdown": float(chosen["train_mdd"]),
                    "train_years": train_years,
                    "train_avg_daily_turnover": train_trade_full["avg_daily_turnover"],
                    "train_num_trades": train_trade_full["num_trades"],
                    "train_avg_holding_days": train_trade_full["avg_holding_days"],
                    "train_exposure": train_trade_full["exposure"],
                    "train_cash": train_trade_full["cash"],
                    "train_volatility": train_trade_full["volatility"],
                    "train_trade_win_rate": train_trade_full["trade_win_rate"],
                    "train_max_consecutive_losing_trades": train_trade_full[
                        "max_consecutive_losing_trades"
                    ],
                    "test_risk_adjusted_return": test_stats["sharpe"],
                    "test_avg_yearly_return": test_stats["cagr"],
                    "test_worst_drawdown": test_stats["max_drawdown"],
                    "test_years": test_years,
                    "test_avg_daily_turnover": test_trade_full["avg_daily_turnover"],
                    "test_num_trades": test_trade_full["num_trades"],
                    "test_avg_holding_days": test_trade_full["avg_holding_days"],
                    "test_exposure": test_trade_full["exposure"],
                    "test_cash": test_trade_full["cash"],
                    "test_volatility": test_trade_full["volatility"],
                    "test_trade_win_rate": test_trade_full["trade_win_rate"],
                    "test_max_consecutive_losing_trades": test_trade_full[
                        "max_consecutive_losing_trades"
                    ],
                    "used_min_train_trades": used_min_trades,
                }
            )

            train_start = train_start + pd.DateOffset(months=WF_STEP_MONTHS)

    walk_df = pd.DataFrame(walk_rows)
    if not walk_df.empty:
        summary_rows = []
        for t, group in walk_df.groupby("ticker"):
            summary_rows.append(
                {
                    "ticker": t,
                    "folds": len(group),
                    "mean_test_risk_adjusted_return": float(
                        group["test_risk_adjusted_return"].mean()
                    ),
                    "median_test_risk_adjusted_return": float(
                        group["test_risk_adjusted_return"].median()
                    ),
                    "min_test_risk_adjusted_return": float(
                        group["test_risk_adjusted_return"].min()
                    ),
                    "pct_positive_test_risk_adjusted_return": float(
                        (group["test_risk_adjusted_return"] > 0).mean()
                    ),
                    "mean_test_avg_yearly_return": float(group["test_avg_yearly_return"].mean()),
                    "median_test_avg_yearly_return": float(
                        group["test_avg_yearly_return"].median()
                    ),
                    "min_test_avg_yearly_return": float(group["test_avg_yearly_return"].min()),
                    "pct_positive_test_avg_yearly_return": float(
                        (group["test_avg_yearly_return"] > 0).mean()
                    ),
                    "mean_test_worst_drawdown": float(group["test_worst_drawdown"].mean()),
                    "mean_test_num_trades": float(group["test_num_trades"].mean()),
                }
            )
        walk_summary = pd.DataFrame(summary_rows)
    else:
        walk_summary = pd.DataFrame()

    df.to_csv("results/momentum_sweep_all.csv", index=False)
    best.to_csv("results/momentum_best_per_ticker.csv", index=False)
    best_params.to_csv("results/momentum_best_params.csv", index=False)
    report.to_csv("results/momentum_report.csv", index=False)
    walk_df.to_csv("results/momentum_walk_forward_folds.csv", index=False)
    walk_summary.to_csv("results/momentum_walk_forward_summary.csv", index=False)

    print("Saved:")
    print(" - results/momentum_sweep_all.csv")
    print(" - results/momentum_best_per_ticker.csv")
    print(" - results/momentum_best_params.csv")
    print(" - results/momentum_report.csv")
    print(" - results/momentum_walk_forward_folds.csv")
    print(" - results/momentum_walk_forward_summary.csv")
    print(f" - {plots_dir}")
    print("\nBest per ticker (picked on train Sharpe):")
    print(best[[
        "ticker",
        "lookback",
        "train_risk_adjusted_return",
        "test_risk_adjusted_return",
        "train_avg_yearly_return",
        "test_avg_yearly_return",
        "train_worst_drawdown",
        "test_worst_drawdown",
        "test_years",
        "test_num_trades",
        "test_bh_risk_adjusted_return",
        "test_bh_avg_yearly_return",
        "test_bh_worst_drawdown",
    ]].to_string(index=False))

    def drawdown_curve(equity: pd.Series) -> pd.Series:
        peak = equity.cummax()
        return equity / peak - 1.0

    for t in tickers_used:
        p = prices[[t]].dropna()
        test_mask = p.index > split_date
        if not test_mask.any():
            continue

        lookback = int(best.loc[best["ticker"] == t, "lookback"].iloc[0])
        sig = time_series_momentum(p, lookback=lookback, rebalance=rebalance)
        bt = backtest(p, sig, fee_bps=fee_bps, slippage_bps=slippage_bps)

        strategy_eq = bt.loc[test_mask, "equity"]
        bh_rets = p.pct_change().fillna(0).iloc[:, 0]
        bh_eq = (1 + bh_rets).cumprod().loc[test_mask]

        if strategy_eq.empty or bh_eq.empty:
            continue

        strategy_eq = strategy_eq / strategy_eq.iloc[0]
        bh_eq = bh_eq / bh_eq.iloc[0]

        plt.figure(figsize=(8, 4))
        plt.plot(strategy_eq.index, strategy_eq.values, label="strategy")
        plt.plot(bh_eq.index, bh_eq.values, label="buy_hold")
        plt.title(f"{t} Test Equity")
        plt.xlabel("Date")
        plt.ylabel("Equity (normalized)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, f"{t}_equity_test.png"), dpi=150)
        plt.close()

        strat_dd = drawdown_curve(strategy_eq)
        bh_dd = drawdown_curve(bh_eq)

        plt.figure(figsize=(8, 4))
        plt.plot(strat_dd.index, strat_dd.values, label="strategy")
        plt.plot(bh_dd.index, bh_dd.values, label="buy_hold")
        plt.title(f"{t} Test Drawdown")
        plt.xlabel("Date")
        plt.ylabel("Drawdown")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, f"{t}_drawdown_test.png"), dpi=150)
        plt.close()

    x = np.arange(len(tickers_used))
    width = 0.35
    metrics = [
        ("risk_adjusted_return", "Risk Adjusted Return (Sharpe)"),
        ("avg_yearly_return", "Avg Yearly Return (CAGR)"),
        ("worst_drawdown", "Worst Drawdown"),
    ]

    fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(9, 10))
    for ax, (metric, title) in zip(axes, metrics):
        strat_vals = best[f"test_{metric}"].values
        bh_vals = best[f"test_bh_{metric}"].values
        ax.bar(x - width / 2, strat_vals, width, label="strategy")
        ax.bar(x + width / 2, bh_vals, width, label="buy_hold")
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(tickers_used)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "test_metrics_vs_bh.png"), dpi=150)
    plt.close()

if __name__ == "__main__":
    run()
