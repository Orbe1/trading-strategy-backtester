Backtester Sweep
================

What it does
------------
This project runs a momentum sweep over multiple tickers and lookback windows,
then reports the best parameters picked on the training window and evaluates
them on the test window.

How to run
----------
From the project root:

```
py -m src.sweep
```

Outputs
-------
CSV files (in `results/`):
- `momentum_sweep_all.csv`: all runs (every ticker + lookback).
- `momentum_best_per_ticker.csv`: best per ticker, chosen by train metrics.
- `momentum_best_params.csv`: just the winning params + train metrics.
- `momentum_report.csv`: best per ticker plus deltas vs buy-and-hold.
- `momentum_walk_forward_folds.csv`: rolling train/test picks and results per fold.
- `momentum_walk_forward_summary.csv`: aggregate walk-forward stats per ticker.

Plots (in `results/plots/`):
- `{TICKER}_equity_test.png`: test equity curve, strategy vs buy-and-hold.
- `{TICKER}_drawdown_test.png`: test drawdown curve, strategy vs buy-and-hold.
- `test_metrics_vs_bh.png`: bar chart of test metrics across tickers.

Metric names (plain English)
----------------------------
Columns are renamed for readability:
- `risk_adjusted_return`: the Sharpe ratio (higher is better).
- `avg_yearly_return`: the CAGR, average compounded yearly return.
- `worst_drawdown`: the max drawdown, worst peak-to-trough drop (negative).

Trading metrics
---------------
These show how tradable a config is. Values are per train/test window:
- `avg_daily_turnover`: average daily |delta position| (0 to 1).
- `num_trades`: number of entries.
- `avg_holding_days`: average holding length (trading days).
- `exposure`: fraction of days in the market (0 to 1).
- `cash`: fraction of days in cash (0 to 1).
- `volatility`: annualized volatility of daily returns.
- `trade_win_rate`: fraction of trades with positive return.
- `max_consecutive_losing_trades`: longest losing streak (trades).
- `train_years` / `test_years`: years of data used in each window.

Stability check
---------------
Neighbor averages help see if a "best" result is a spike or stable:
- `train_neighbor_avg_risk_adjusted_return`
- `test_neighbor_avg_risk_adjusted_return`

Train/test and benchmarks
-------------------------
- `train_*`: results on the training period (used to pick parameters).
- `test_*`: results on the test period (out-of-sample).
- `bh_*`: buy-and-hold benchmark on the same period.
- `test_delta_*_vs_bh`: strategy minus buy-and-hold on the test period.
- `train_trades_ok` / `test_trades_ok`: minimum-trades checks.
- `test_years_ok`: test window length check.
- `test_quality_ok`: trades or years threshold met.

Selection logic
---------------
Best per ticker is picked using training data only:
1) highest `train_risk_adjusted_return`
2) tie-breaker: higher `train_worst_drawdown` (less negative)
3) tie-breaker: lower `train_avg_daily_turnover`
4) tie-breaker: higher `train_num_trades`

Minimum-trades check
--------------------
Selection prefers configs with at least 20 training trades when available.
In reports, `test_trades_ok` is true if test trades >= 20 or test years >= 2.

Assumptions
-----------
- Prices are adjusted for splits/dividends (`yfinance` auto_adjust).
- Signals execute next day (no same-bar lookahead).
- Transaction costs are applied via `fee_bps` and `slippage_bps`.
