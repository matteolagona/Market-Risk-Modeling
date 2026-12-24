# Volatility Modeling and Forecasting with EWMA, GARCH, and GJR-GARCH

Author: Matteo Lagona

This project models the volatility of the S&P 500 with three families of models, the exponentially weighted moving average (EWMA), the GARCH and the GJR-GARCH. The models are compared on the accuracy of their forecasts from 2005 to 2026 and on how they behave when the market is under stress. Everything is implemented from first principles in the `vol_models` package, the `arch` library is only used in the tests as a check.

## 1 Introduction

When considering financial returns, the direction of the market is hardly predictable, rather it is the size of its movements which can be modeled. Volatility is not constant, it comes in clusters and rises more after a loss than after a gain of the same size. A forecast which ignores this can lead to serious mistakes in fields such as risk management, option pricing and portfolio construction.

Given the need to understand how much complexity is really necessary we focus on three models which add one element at a time. The EWMA only has a decay factor, the GARCH adds a long-run level to which the variance returns and the GJR-GARCH allows losses and gains to have a different effect. Firstly, we estimate the models by maximum likelihood on the whole sample. We then proceed to forecast the variance over the next 1, 5 and 22 days using only the past, and we test if the differences between the models are significant. Later, we analyse six periods of stress, from the financial crisis to the tariffs of Apr. 2025. The formulas are in [METHODOLOGY.md](METHODOLOGY.md).

## 2 Data

We collected the daily prices from Yahoo Finance via `yfinance`, from Jan. 2000 to 21 December 2026. The main series is the S&P 500, while the DAX, gold (GLD), the long Treasuries (TLT) and the euro (FXE) are used to check if the results hold outside of the American stock market. A snapshot is stored in `data/raw/prices.csv.gz`, which allows the analysis to be reproduced offline.

The true variance is never observed, hence the forecasts are compared with two proxies: the squared return, which is unbiased but very noisy, and the range between the high and the low of the day (Parkinson, M. 1980), rescaled to the level of the squared returns. The open prices are not used, given that until 2005 almost all the ones of the S&P 500 are a copy of the previous close.

## 3 Results

The forecasts are 5282 for each model at the horizon of one day. The parameters are estimated again every 21 days on the last 1500 returns. Following is a summary table of the QLIKE loss, where a lower value is better.

| Model | 1 day | 5 days | 22 days |
|---|---|---|---|
| EWMA, $\lambda$ = 0.94 | 0.823 | 2.497 | 4.154 |
| EWMA, estimated $\lambda$ | 0.827 | 2.510 | 4.173 |
| GARCH, normal | 0.777 | 2.453 | 4.085 |
| GARCH, Student-t | 0.778 | 2.454 | 4.084 |
| GJR-GARCH, normal | 0.748 | 2.432 | 4.076 |
| GJR-GARCH, Student-t | 0.753 | 2.438 | 4.080 |

Table 1: QLIKE of the forecasts for the S&P 500, Parkinson proxy.

![Figure 1](results/figures/qlike_differences.png)

Figure 1: Difference in QLIKE with respect to the EWMA with $\lambda$ = 0.94.

To determine if these differences are significant we perform the Diebold-Mariano test.

| Comparison | Proxy | 1 day | 5 days | 22 days |
|---|---|---|---|---|
| GARCH against EWMA | Parkinson | 0.000 | 0.001 | 0.027 |
| GARCH against EWMA | Squared return | 0.000 | 0.000 | 0.012 |
| GJR-GARCH against GARCH | Parkinson | 0.002 | 0.134 | 0.715 |
| GJR-GARCH against GARCH | Squared return | 0.046 | 0.376 | 0.639 |

Table 2: p-values of the Diebold-Mariano test on the QLIKE, Student-t versions and $\lambda$ = 0.94.

From the results in Table 2 we can see that the GARCH is better than the EWMA at every horizon, while the advantage of the GJR-GARCH over the GARCH is significant only for the next day. This happens because the asymmetry tells us how the variance reacts to the last return, and this information is lost as the horizon becomes longer. The Student-t describes the returns much better than the normal, however it does not improve the forecasts of the variance. With the mean squared error none of the differences is significant at the 5% level, since around three quarters of the loss at one day comes from the largest 1% of the days.

The result is also not universal. The asymmetry helps for the DAX as well, but for gold, the Treasuries and the euro there is no significant gain, and for the first two the EWMA has a lower one-day loss than the GARCH when the proxy is the range.

During the periods of stress all the models are less accurate. The GJR-GARCH reacts the most to a crash and was significantly better than the GARCH in the financial crisis and in Apr. 2025, while during the COVID-19 it was not. On 11 June 2020 it was forecasting a volatility of 11.9% after a series of gains, and the index lost 6.1%. The EWMA has the opposite issue, it is slow to forget: after Volmageddon it took 58 days to lose half of the increase, against 6 of the GARCH and 5 of the GJR-GARCH.

![Figure 2](results/figures/stress_periods.png)

Figure 2: One-day forecasts and realised volatility during the six periods of stress.

These results indicate there is no "best" model for all cases, but rather the choice may depend on the asset and on the horizon. For equities at one day the GJR-GARCH might be preferred, while for longer horizons a simple GARCH is enough.

## 4 Limitations

The proxies are not the true variance. The range does not include what happens during the night, which was particularly relevant in Mar. 2020, and its rescaling is based on an average ratio which might not hold every day. Intraday data would be more accurate but is not available for free. Each period of stress is short and is a single historical realisation, so the tests inside of them have low power. They were also selected by us knowing that something had happened. Additionally, many comparisons are made without correcting the p-values, hence the ones close to 5% should not be taken as strong evidence. Further studies might find useful to include the realised variance as in the HAR model or the implied volatility.

## 5 Repository Structure

```
├── configs/config.yaml
├── data/raw/prices.csv.gz
├── notebooks/
├── results/
├── src/vol_models/
│   ├── data/
│   ├── models/
│   ├── forecasting/
│   ├── evaluation/
│   ├── visualization/
│   └── pipeline.py
├── tests/
└── METHODOLOGY.md
```

| Notebook | Content |
|---|---|
| `01_data_and_stylised_facts.ipynb` | Quality of the data, properties of the returns and proxies |
| `02_model_estimation.ipynb` | Estimation on the whole sample, news impact and diagnostics |
| `03_forecast_evaluation.ipynb` | Forecasts, losses, tests and robustness |
| `04_stress_periods.ipynb` | Behaviour of the models during the periods of stress |

Table 3: Notebooks, to be read in order.

The tests compare the code with independent values: the variance with an explicit loop, the estimates with the parameters used to simulate the data and with the `arch` library, the forecasts over several days with a simulation. They also check that no forecast changes when the future returns are changed.

## 6 How to Run

The project requires Python 3.10 or later. The folder should be opened on its own and not from a parent folder which contains other projects, as otherwise the editor might not find the virtual environment.

The simplest way is VS Code, which also works when `python` is not available in the terminal. After opening the folder, run "Python: Create Environment" from the command palette (`Ctrl+Shift+P`), choose Venv and then `requirements-dev.txt` as the dependency file. The environment `.venv` has to be selected as the kernel of the notebooks.

Alternatively from the terminal:

```bash
python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pytest tests/ -v
jupyter notebook notebooks
```

The notebooks read the stored snapshot. The forecasts take a few minutes the first time and are then saved in `data/processed/`. Running `python -m vol_models.data.loader` downloads the prices again and overwrites the snapshot, hence the results could be slightly different from the ones shown. All the parameters are in `configs/config.yaml`.

## References

[1] Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. Journal of Econometrics.

[2] Bollerslev, T., & Wooldridge, J. M. (1992). Quasi-maximum likelihood estimation and inference in dynamic models with time-varying covariances. Econometric Reviews.

[3] Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. Journal of Business & Economic Statistics.

[4] Engle, R. F. (1982). Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation. Econometrica.

[5] Engle, R. F., & Ng, V. K. (1993). Measuring and testing the impact of news on volatility. Journal of Finance.

[6] Glosten, L. R., Jagannathan, R., & Runkle, D. E. (1993). On the relation between the expected value and the volatility of the nominal excess return on stocks. Journal of Finance.

[7] J.P. Morgan (1996). RiskMetrics Technical Document. J.P. Morgan/Reuters.

[8] Mincer, J., & Zarnowitz, V. (1969). The evaluation of economic forecasts. NBER.

[9] Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. Econometrica.

[10] Parkinson, M. (1980). The extreme value method for estimating the variance of the rate of return. Journal of Business.

[11] Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. Journal of Econometrics.
