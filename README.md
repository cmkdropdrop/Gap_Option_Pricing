# Gap Option Pricing

This repository compares valuation approaches for gap options. The domain
scope is defined in [PROJECT_GOAL.md](PROJECT_GOAL.md); the implementation in
[`gap_option_pricer.py`](gap_option_pricer.py) contains:

1. an analytical Reiner-Rubinstein / Black-Scholes-Merton gap formula using
   historically estimated volatility,
2. a Cox-Ross-Rubinstein binomial tree using the same historically estimated
   volatility,
3. an empirical historical gap payoff estimator as the third pricing method.

The practical goal of the repository is to show how an LSTM can be used to
hedge gap-option exposure. The LSTM is not meant to be just another standalone
pricing formula; it is a short-horizon event-risk model that estimates whether a
gap is likely enough to justify hedging or repricing the position. The premium a
trader should require should therefore reflect model uncertainty, not only the
expected payoff. In that sense, the LSTM-based approach is intended as a
practical compromise between the more parametric analytical / CRR prices and
the more history-driven empirical method shown here.

## LSTM Event Model

The LSTM component is intentionally kept lightweight at this stage. It is meant
to establish a transparent and reproducible event-risk baseline before adding
more complex architectures, richer market data, or highly specialized feature
engineering.

The feature set is deliberately relatively neutral. It is derived from local
OHLCV history, return dynamics, rolling volatility, ranges, drawdowns, volume,
and simple calendar structure rather than from option-market inputs or
handcrafted signals tailored to a specific backtest period. This keeps the model
focused on the core question: whether the next short horizon is likely to
contain a gap event that should affect hedging and required premium.

## Data Basis

The primary local database is `BTCUSDT_4h_ohlcv.sqlite`. It contains
Binance spot 4h OHLCV candles for BTCUSDT. The pricer aggregates these 4h
candles into UTC daily closing prices and uses days with at least six 4h
candles.

In the current local state, the database contains 19,174 BTCUSDT 4h candles
from 2017-08-17 04:00 UTC to 2026-05-20 08:00 UTC. With
`--min-hours-per-day 6`, this results in exactly 3,188 valid daily closing
prices from 2017-08-18 to 2026-05-19. The history is therefore substantially
longer than the earlier one-year example. The 50/50 backtest split means
several years of training and several years of out-of-sample backtesting.

Eleven calendar days have fewer than six 4h candles and are therefore not used
as daily closes; nine of them lie between the first and last valid daily close.
The last raw-data timestamp is in 2026, so the analysis does not use the old or
incomplete 2019 data basis.

## Mathematical Approach

In the base setup, the gap option refers to individual close-to-close 2-day
returns. Let \(S_t\) be the daily closing price aggregated from the 4h candles.
For the gap window \(G=2\), the observed arithmetic return is

```math
R_t^{(G)} = \frac{S_t}{S_{t-G}} - 1.
```

The base scenario uses a fixed threshold

```math
\theta = -10\%.
```

The following chart shows the BTCUSDT 1-day returns from the local 4h SQLite
database as context for the market moves.

![BTCUSDT 1-day returns](docs/daily_returns.png)

In the base setup, the gap-window returns correspond to 2-day returns. Windows
that fall below or equal the fixed threshold are marked in red.

![BTCUSDT 2-day gap-window returns](docs/gap_window_returns.png)

At sale time \(i\), only the history up to and including \(S_i\) is known. The
threshold is fixed in the base scenario; optionally, a historical loss quantile
over known \(G\)-day returns can still be used:

```math
\mathcal{C}_i^{(G)} = \{R_t^{(G)}: G \le t \le i\}.
```

No future returns are used for the threshold, volatility estimate, or empirical
calibration.

A sold option has a maturity of \(M\) days, with \(M=7\) in the base setup.
Within this week, the code evaluates the future 2-day windows

```math
R_{i,j}^{(G)} = \frac{S_{i+j}}{S_{i+j-G}} - 1,
\qquad j=G,\ldots,M.
```

The first gap event after the sale is

```math
\tau_i = \min\{j \in \{G,\ldots,M\}: R_{i,j}^{(G)} \le \theta\}.
```

If no such \(j\) exists, no gap event occurs. The realized payoff of the sold
weekly option is

```math
H_i =
\begin{cases}
S_{i+\tau_i-G} - S_{i+\tau_i}, & \text{if a } \tau_i \text{ exists},\\
0, & \text{otherwise}.
\end{cases}
```

The payoff therefore does not depend on the end-of-week return
\(S_{i+M}/S_i-1\). What matters is whether a single 2-day window return within
the active week falls below or equals `-10%`. With `M=7` and `G=2`, there are
six possible trigger windows.

## Pricing Methods

All three methods use the same event and payoff definition.

1. The analytical method first prices a 2-day gap put with
   \(K_{\text{payoff}}=S_i\), \(K_{\text{trigger}}=S_i(1+\theta)\), and
   \(\Delta t=G/365\). The weekly premium is aggregated over the possible first
   window triggers:

```math
C_i^{\text{ana}}
= C_{G}^{\text{ana}}(S_i,\theta)
\sum_{m=0}^{M-G} b_i^m.
```

where

```math
b_i
= e^{-r\Delta t}
\mathbb{E}^{\mathbb{Q}}\left[
\frac{S_{t+\Delta t}}{S_t}
\mathbf{1}_{\{S_{t+\Delta t}/S_t-1>\theta\}}
\right].
```

2. The CRR binomial tree uses the same 2-day payoff structure and the same
   first-trigger aggregation. The 2-day price and the factor \(b_i\) are
   approximated on the recombining CRR tree.

3. The empirical approach estimates the expected payoff directly from
   historical windows known at time \(i\). For historical start points \(h\)
   with \(h+M \le i\), the same first-trigger payoff \(H_h(\theta,G)\) is
   calculated and scaled by the historical start price:

```math
\widehat{C}_{i}^{\text{emp}}
= e^{-rT}S_i
\frac{1}{n_i}
\sum_h
\frac{H_h(\theta,G)}{S_h},
\qquad T=\frac{M}{365}.
```

This makes the empirical price scale-neutral and avoids distributional
assumptions.

## Historical Volatility

The model-based prices use no options market data and no implied volatility.
Instead, \(\sigma\) is estimated from historical daily closing prices:

```math
r_t = \ln\left(\frac{S_t}{S_{t-1}}\right),
\qquad
\hat{\sigma}
= \operatorname{sd}(r_t)\sqrt{A},
```

where \(A\) is the annualization factor, `365` by default. In a rolling
backtest, this window may contain only data that would already have been
available at the respective valuation time.

## Usage

Without `--prices`, the script uses the local SQLite database
`BTCUSDT_4h_ohlcv.sqlite`, aggregates the 4h candles into daily closing prices,
and calculates all three pricing methods. The project defaults are:

- `--db BTCUSDT_4h_ohlcv.sqlite`
- `--interval 4h`
- `--min-hours-per-day 6`
- `--gap-threshold-mode fixed`
- `--gap-threshold -0.10`
- `--gap-window-days 2`
- `--maturity-days 7`
- `--backtest-payoff-mode window-event`

Pricing with defaults:

```bash
python gap_option_pricer.py --r 0 --q 0
```

Rolling weekly backtest:

```bash
python gap_option_pricer.py --backtest --r 0 --q 0 --out outputs/backtest_trades.csv
```

The default notional per sold weekly option is `1,000,000 USDT`. Internally, the
code uses the BTC quantity `1,000,000 / S0` for each trade.

## Loading Binance Data

The script [`download_binance_ohlcv.py`](download_binance_ohlcv.py) loads
BTCUSDT 4h spot candles for the last 10 years from Binance by default and
stores them locally in `BTCUSDT_4h_ohlcv.sqlite`:

```bash
python download_binance_ohlcv.py
```

The generated SQLite file uses the `ohlcv` table with the columns expected by
the pricer. Local SQLite databases are excluded in `.gitignore`.

## Backtest Results

The current backtest was run with the local database
`BTCUSDT_4h_ohlcv.sqlite`. The 4h candles were aggregated into daily closing
prices.

Parameters:

- Data period: 2017-08-18 to 2026-05-19
- Daily closing prices: 3,188 valid UTC daily closes
- Initial calibration: 50% of the daily history; first sale at the split date
  2022-01-07
- Backtest period: sales from 2022-01-07 to 2026-05-08, last option maturity on
  2026-05-15
- Number of sold weekly options: 227
- Maturity per option: 7 days
- Gap observation window: 2 days
- Trigger: a single close-to-close 2-day return less than or equal to `-10%`
- Interest rate and dividend yield: `r = 0`, `q = 0`
- Notional: `1,000,000 USDT` per sold weekly option

Result:

| Method | Collected Premium | Realized Gap Payment | Seller P&L | Average Premium | Average Modeled Event Probability |
|---|---:|---:|---:|---:|---:|
| analytical | 944,321.03 USDT | 1,071,523.74 USDT | -127,202.70 USDT | 4,160.00 USDT | 0.6250% |
| CRR | 942,840.36 USDT | 1,071,523.74 USDT | -128,683.38 USDT | 4,153.48 USDT | 0.6241% |
| empirical | 4,077,279.33 USDT | 1,071,523.74 USDT | 3,005,755.59 USDT | 17,961.58 USDT | 13.3810% |

With the fixed 2d / -10% threshold, 8 of the 227 sold weekly options were
triggered in the backtest period. The realized weekly event frequency was
therefore 3.52%. The realized 2-day losses in event weeks ranged from -20.89%
to -10.75%; the median was -11.90%, and the mean was -13.68%.

Stress weeks with realized gap payoff:

| Sale | Window Start | Event | 2d Loss | Gap Payment | Analytical P&L | CRR P&L | Empirical P&L |
|---|---|---|---:|---:|---:|---:|---:|
| 2022-01-14 | 2022-01-19 | 2022-01-21 | -12.52% | 121,103.22 | -98,842.68 | -99,010.10 | -98,394.18 |
| 2022-02-25 | 2022-03-02 | 2022-03-04 | -10.81% | 120,969.41 | -109,141.22 | -108,918.07 | -98,309.73 |
| 2022-05-06 | 2022-05-07 | 2022-05-09 | -15.21% | 149,833.80 | -139,308.83 | -139,480.06 | -127,697.41 |
| 2022-06-10 | 2022-06-11 | 2022-06-13 | -20.89% | 204,087.53 | -193,915.53 | -193,797.18 | -181,897.27 |
| 2022-08-12 | 2022-08-17 | 2022-08-19 | -10.75% | 102,782.45 | -89,418.42 | -88,796.09 | -80,616.71 |
| 2022-11-04 | 2022-11-06 | 2022-11-08 | -11.28% | 111,513.71 | -100,601.44 | -101,091.60 | -90,002.61 |
| 2024-08-02 | 2024-08-03 | 2024-08-05 | -11.00% | 108,607.50 | -106,461.01 | -106,538.81 | -92,160.51 |
| 2026-01-30 | 2026-02-03 | 2026-02-05 | -16.97% | 152,626.10 | -152,607.32 | -152,606.82 | -138,898.82 |

The analytical and CRR methods are very close to each other. In the current
2d / -10% setup, both remain slightly negative despite the higher premiums. The
average modeled event probability of roughly 0.62% remains below the realized
weekly event frequency of 3.52%. The empirical approach collects much more
premium and remains clearly positive in the backtest, but it is strongly
influenced by older BTC market regimes in the training history: in the first
half of the history, 63 individual 2-day returns are at or below -10%.

The 50/50 split is usefully documented for the reproducible method comparison,
but it is not a statement about an optimal production fit. Especially because
of the long BTC history, sensitivities for other fixed thresholds, shorter
rolling training windows, and alternative calibration windows should be added.

![Backtest results](docs/backtest_results.png)

The exported detail data is stored locally under:

- `outputs/backtest_trades.csv`
- `outputs/backtest_trades_summary.csv`

## Analysis Prompt

A prompt for a downstream AI agent that should rerun and deepen all analyses
with the new data basis is available in
[`ANALYSIS_PROMPT.md`](ANALYSIS_PROMPT.md).

## Literature

- Black, F. and Scholes, M. (1973): "The Pricing of Options and Corporate
  Liabilities", *Journal of Political Economy*, 81(3), 637-654.
  https://doi.org/10.1086/260062
- Merton, R. C. (1973): "Theory of Rational Option Pricing", *The Bell Journal
  of Economics and Management Science*, 4(1), 141-183.
  https://doi.org/10.2307/3003143
- Reiner, E. and Rubinstein, M. (1991): "Unscrambling the Binary Code", *Risk*,
  4(9), 75-83.
- Cox, J. C., Ross, S. A. and Rubinstein, M. (1979): "Option Pricing: A
  Simplified Approach", *Journal of Financial Economics*, 7(3), 229-263.
  https://doi.org/10.1016/0304-405X(79)90015-1
- Haug, E. G. (1997/2007): *The Complete Guide to Option Pricing Formulas*,
  McGraw-Hill.
