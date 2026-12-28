# Market Risk: Volatility, Tail Losses, and Regulatory Capital

Author: Matteo Lagona

This project follows the chain of market risk in three steps: the forecast of the volatility, the tail risk of a portfolio and the capital which the regulation asks for a trading book. The core is a paper written for the course ME317 at LSE, [Risk and Dependence in a COVID-Era Equity Portfolio](paper/Lagona_Project.pdf), which is left as it was submitted.

| Part | Question | Main result |
|---|---|---|
| 1. Volatility | How well can the variance of the S&P 500 be forecast? | The GARCH beats the EWMA at every horizon, the advantage of the GJR-GARCH over it is significant only for the next day |
| 2. Tail risk | How much can a portfolio of ten stocks lose on its worst days? | No model of VaR and ES is reliable at every level, and the violations cluster in the crises |
| 3. Capital | How much capital do the Basel rules ask for a trading book? | 9.30 million euro for a book of 30 positions, against 14.64 for its five desks alone |

## 1 Introduction

When considering market risk, a single number does not represent the scope of interest, rather it is imperative to know how it was obtained and what it ignores. The variance changes from one day to the next, the losses have heavier tails than a normal and the assets tend to fall together. A bank then has to translate all of this into capital, with prescribed weights and correlations. A mistake in one of these steps can have serious consequences in fields such as banking, trading and asset management.

Given the need to understand where each model fails we test all of them on data they have not seen. Firstly, we compare the forecasts of the EWMA, the GARCH and the GJR-GARCH from 2005 to 2026. We then proceed to the paper, which calculates the Value at Risk (VaR) and the Expected Shortfall (ES) of ten stocks and studies their dependence with copulas, and we extend it with estimates updated every day. Later, we compute the capital of a trading book with the sensitivities-based method of the Fundamental Review of the Trading Book (FRTB).

It is important to note that the three parts share the questions and not the positions. Part 1 is on indices and funds, part 2 on ten stocks and part 3 on an illustrative book with rates, credit, equities, commodities and currencies. The output of one is therefore not the input of the next. The formulas are in [METHODOLOGY.md](METHODOLOGY.md).

## 2 Data

All the data are stored in `data/`, so the analysis can be reproduced offline.

| Part | Content | Source |
|---|---|---|
| Volatility | Daily prices of the S&P 500, the DAX, gold (GLD), long Treasuries (TLT) and the euro (FXE), 01/2000 – 12/2026 | Yahoo Finance |
| Tail risk | Adjusted prices of ten stocks in six sectors, S&P 500 total return and 13-week Treasury bill, 01/2016 – 12/2026 | Yahoo Finance |
| Capital | Zero curves of the euro, the dollar and sterling, exchange rates, credit spreads, prices on 17 December 2026 and their history from Apr. 2007 | European Central Bank, FRED, Yahoo Finance |

Table 1: Data used in our analysis.

The true variance is never observed, hence the forecasts of part 1 are compared with the squared return and with the range between the high and the low of the day (Parkinson, M. 1980). In part 3 the quantities, the strikes, the implied volatilities and the dividend yield of the Euro Stoxx 50 are our assumptions and the issuers of the corporate bonds are invented. Their spreads are the ICE BofA indices by rating, while the one of Italy is the difference between its 10-year yield and the German one. The rules are the ones of chapter MAR21 of the Basel Framework, in the version published on 23 March 2026.

## 3 Volatility

The parameters are estimated again every 21 days on the last 1500 returns, which gives 5282 forecasts for each model at the horizon of one day. Following is the QLIKE loss, where a lower value is better.

| Model | 1 day | 5 days | 22 days |
|---|---|---|---|
| EWMA, $\lambda$ = 0.94 | 0.823 | 2.497 | 4.154 |
| GARCH, Student-t | 0.778 | 2.454 | 4.084 |
| GJR-GARCH, Student-t | 0.753 | 2.438 | 4.080 |
| p-value, GARCH against EWMA | 0.000 | 0.001 | 0.027 |
| p-value, GJR-GARCH against GARCH | 0.002 | 0.134 | 0.715 |

Table 2: QLIKE of the forecasts for the S&P 500 and Diebold-Mariano test, Parkinson proxy.

From the results in Table 2 we can see that the advantage of the GJR-GARCH over the GARCH is significant only for the next day. This happens because the asymmetry tells us how the variance reacts to the last return, and this information is lost as the horizon becomes longer. With the squared return as proxy the conclusions are the same, while with the mean squared error none of the differences is significant at the 5% level. The result is also not universal: the asymmetry helps for the DAX, but not for gold, the Treasuries and the euro.

![Figure 1](results/figures/volatility/stress_periods.png)

Figure 1: One-day forecasts and realised volatility during the six periods of stress.

During the periods of stress all the models are less accurate. The GJR-GARCH reacts the most to a crash, but on 11 June 2020 it was forecasting a volatility of 11.9% after a series of gains, and the index lost 6.1%. The EWMA has the opposite issue, it is slow to forget: after Volmageddon it took 58 days to lose half of the increase, against 6 of the GARCH and 5 of the GJR-GARCH.

## 4 Tail Risk of a Ten-Stock Portfolio

### 4.1 The paper

The original is in [paper/Lagona_Project.pdf](paper/Lagona_Project.pdf) and [paper/paper.md](paper/paper.md) contains the same text in Markdown. Its code is `src/analysis.R` and its results are in `output/`. Following is the abstract.

> This paper analyses daily returns for ten S&P 500 stocks across six sectors over 2016–2023 spanning the COVID-19 crash and several other calm and turbulent periods. As risk measures we use the VaR, expected shortfall, and several copula methods. Individual returns depart sharply from normality: all ten stocks show excess kurtosis and the Jarque–Bera test rejects normality at the 1% level for every stock, a result that Mardia's test confirms jointly for the full return vector. A fixed buy-and-hold portfolio's loss distribution, estimated via historical simulation, a normal and a Student-t model, then backtested over a two year out-of-sample window, shows no single model is uniformly well calibrated. Normal alone passes coverage tests at the 95% level, and all three pass at 99%, though normal alone under-covers risk (more violations than expected, unlike the other two), so model adequacy depends on the confidence level examined rather than admitting a simple ranking. A four way copula comparison identifies the Student-t copula as the clear best fit, with symmetric tail dependence the tail-independent Gauss copula cannot capture. Evidence shows the portfolio's “diversified” holdings are prone to losing value together in extreme scenarios where VaR is usually computed but highly understated.

### 4.2 Rolling backtest

The paper concludes that a longer or rolling backtest would sharpen its results. We do this on the same portfolio, estimating the risk again every day on the last 500 days.

| Model | 95%, 2022–2023 | 99%, 2022–2023 | 95%, 2017–2026 | 99%, 2017–2026 |
|---|---|---|---|---|
| Expected violations | 25.1 | 5.0 | 112.9 | 22.6 |
| Empirical (fixed, paper) | 36 (Fail) | 2 (Pass) | – | – |
| Normal (fixed, paper) | 22 (Pass) | 8 (Pass) | – | – |
| Student-t (fixed, paper) | 45 (Fail) | 3 (Pass) | – | – |
| Variance-Covariance | 23 (Pass) | 8 (Pass) | 107 (Pass) | 56 (Fail) |
| Variance-Covariance (EWMA) | 28 (Pass) | 5 (Pass) | 121 (Pass) | 54 (Fail) |
| Historical Simulation | 24 (Pass) | 5 (Pass) | 132 (Pass) | 38 (Fail) |
| Monte Carlo (normal) | 21 (Pass) | 8 (Pass) | 104 (Pass) | 57 (Fail) |
| Monte Carlo (Student-t) | 23 (Pass) | 6 (Pass) | 112 (Pass) | 49 (Fail) |

Table 3: Violations and result of the Kupiec test at the 5% level. The longer period goes from 28 Dec. 2017 to 21 Dec. 2026.

The two failures of the paper at the 95% level disappear with the rolling estimation, so they were caused more by the fixed threshold than by the distribution. On the longer period all the models fail at 99%, and the conditional coverage test rejects every model at both levels. A model which ignores the correlations between the stocks has 159 violations at 99%, which confirms that dependence matters, while the tail dependence alone increases the VaR by only 3%.

### 4.3 Expected Shortfall and fat tails

The number of violations says nothing on their size. We therefore add a parametric Student-t and two tests of the ES, the $Z_2$ of Acerbi and Szekely (2014) and the test of the residuals of McNeil and Frey (2000).

| Model | 99% VaR | 97.5% ES | Violations, 99% | Loss over ES, 99% | $Z_2$, 99% |
|---|---|---|---|---|---|
| Variance-Covariance (normal) | 2.70% | 2.71% | 56 | +39.6% (p < 0.001) | -2.46 (p < 0.001) |
| Parametric (Student-t) | 3.17% | 3.55% | 45 | +0.5% (p = 0.443) | -1.00 (p = 0.002) |
| Historical Simulation | 3.30% | 3.50% | 38 | +8.2% (p = 0.099) | -0.82 (p < 0.001) |
| Monte Carlo (Student-t) | 3.01% | 3.17% | 49 | +17.2% (p = 0.001) | -1.54 (p < 0.001) |

Table 4: Average VaR and ES, violations against 22.6 expected, average distance of the losses from the ES on the violation days and $Z_2$, which is zero for a correct model, 2017–2026.

At 99% the parametric Student-t and the Historical Simulation have violations of the size they predict, while the losses beyond the normal VaR are 39.6% above its ES. All four models are however rejected by $Z_2$ at every level, since the violations are too many. The most probable reason is the volatility clustering of part 1, which a better tail does not solve. Under a normal the 99% VaR and the 97.5% ES chosen by the Basel Committee are almost the same number (a ratio of 1.005), while on this portfolio the average ratio is 1.105 for the parametric Student-t. The VaR is also not subadditive for some pairs of stocks, on 5.4% of the pair-days at 99%, which for the ES never happens.

### 4.4 Performance and dashboard

![Figure 2](results/figures/portfolio/performance_overview.png)

Figure 2: Overview of the portfolio on the whole sample.

From Jan. 2016 the portfolio earned 16.7% per year against 14.5% of the S&P 500 with dividends, with a similar volatility (18.0% and 17.9%) and a similar maximum drawdown (-34.6% and -33.8%). The difference between the two Sharpe ratios, 0.82 and 0.71, is not significant (p-value of 0.310). The annual alpha is 2.75%, with a 95% interval from -0.75% to 6.26%, and 80% of it comes from AAPL and MSFT. This should not be taken as evidence of skill, since the stocks were chosen knowing that they were still large companies years later. Without rebalancing AAPL is now 27% of the portfolio and 38% of the 99% ES.

The interactive version is the file [results/dashboard.html](results/dashboard.html). GitHub only shows its code, so it has to be downloaded and opened in a browser, no connection is needed.

## 5 Regulatory Capital

| Risk class | Delta | Vega | Curvature | Total |
|---|---|---|---|---|
| Interest rates | 1.80 | 0.37 | 0.36 | 2.53 |
| Credit spreads | 2.35 | 0.00 | 0.00 | 2.35 |
| Equity | 0.83 | 0.20 | 0.53 | 1.55 |
| Commodity | 0.47 | 0.31 | 0.24 | 1.01 |
| Exchange rates | 1.40 | 0.21 | 0.25 | 1.86 |
| Total | 6.85 | 1.08 | 1.37 | 9.30 |

Table 5: Capital requirement in million euro with high correlations, the binding scenario.

The three correlation scenarios give 9.30, 9.26 and 9.18 million euro. This small difference is however the sum of effects with opposite signs, since higher correlations increase the charges of the directional positions and reduce the ones where the positions offset each other. Alone the five desks would need 14.64 million.

![Figure 3](results/figures/capital/hedges.png)

Figure 3: Delta charge of a position with a hedge of growing size, divided by the weighted sensitivity of the position.

From Figure 3 we can see that a hedge is recognised only for what the correlation allows. For AAPL against JPM a hedge of the same size increases the charge in all the scenarios, from 17% to 28%, since the correlation between two stocks of the same bucket is only 25%. For the options sold the delta and the curvature charges sum exactly to the loss in the regulatory shock, while for the ones bought the requirement can exceed the most they can lose.

We also compare the risk weights with the 97.5% ES of the single risk factors. Over the full sample all the eleven weights are higher. In the worst year of each series the index (26% against 15%) and Brent (66% against 35%) exceed them by a wide margin.

## 6 Discussion and Conclusion

Taken together, these results form a coherent picture of model risk: the volatility can be forecast but every model is less accurate in a crisis, the violations of the VaR are concentrated in the same moments even when the tail is fat, and the prescribed capital depends on the correlations as much as on the weights. For a risk manager, the practical takeaway is not to look for the "best" model, but rather to know the level, the horizon and the scenario in which the chosen one fails. A more defensible choice might be the GJR-GARCH for an equity index at one day, and the parametric Student-t or the Historical Simulation for the tail of the portfolio, precisely because their losses beyond the VaR are in line with the ES. Further studies might find useful to join the first two parts, with a GARCH or a filtered historical simulation on the portfolio, which would show how much of the rejection remains once the clusters are removed.

## 7 Limitations

In part 1 the proxies are not the true variance: the range does not include the night and its rescaling is based on an average ratio, while intraday data is not available for free. The periods of stress are short, single historical realisations and were selected knowing what had happened, which is also true for part 2. Many comparisons are made without correcting the p-values, hence the ones close to 5% should not be taken as strong evidence.

In part 2 there is one portfolio of companies which are still large today, which probably makes the losses smaller, and one window length. The two tests of the ES assume independent days and cannot separate a wrong tail from a volatility that moves. The alpha is measured against a single factor, and taxes and transaction costs are not included.

Part 3 is a simplified framework for study purposes and is not suitable for regulatory reporting. The default risk charge, the residual risk add-on and the securitisations are not included, hence the results are lower than the full standardised approach, and for the corporate bonds the default risk charge might be relevant. Inflation, cross-currency basis and equity repo rates are excluded and each currency has a single curve, the euro and dollar ones from government bonds instead of swaps. Vega and curvature depend on the assumed implied volatilities, all the options are valued as European and the bucket of the FX vega is our interpretation of the text. The local rules of each jurisdiction may differ from the ones of Basel.

## 8 Repository Structure

```
├── paper/                  paper for ME317, PDF and Markdown
├── output/                 figures and tables of the paper
├── src/
│   ├── analysis.R          code of the paper (Appendix A)
│   ├── vol_models/         part 1
│   ├── var_engine/         part 2, extension of the paper
│   └── frtb_sbm/           part 3
├── notebooks/
├── configs/                volatility, portfolio, capital, book, regulation
├── data/                   volatility, portfolio, capital
├── results/
│   ├── dashboard.html
│   ├── figures/
│   └── tables/
├── tests/
└── METHODOLOGY.md
```

| Notebook | Content |
|---|---|
| [01](notebooks/01_volatility_data_and_stylised_facts.ipynb), [02](notebooks/02_volatility_model_estimation.ipynb) | Properties of the returns, proxies, estimation on the whole sample |
| [03](notebooks/03_volatility_forecast_evaluation.ipynb), [04](notebooks/04_volatility_stress_periods.ipynb) | Forecasts, tests and periods of stress |
| [05](notebooks/05_rolling_var_backtest.ipynb) | Results of the paper in Python, rolling VaR and dependence |
| [06](notebooks/06_var_and_expected_shortfall.ipynb) | VaR against ES, fat tails and tests of the ES |
| [07](notebooks/07_performance_and_dashboard.ipynb) | Performance, risk contributions and dashboard |
| [08](notebooks/08_frtb_book_and_sensitivities.ipynb), [09](notebooks/09_frtb_delta_and_vega.ipynb) | Trading book, sensitivities, delta and vega by hand |
| [10](notebooks/10_frtb_curvature.ipynb), [11](notebooks/11_frtb_total_capital.ipynb) | Curvature, scenarios, contributions and hedges |

Table 6: Notebooks. Each part can be read on its own.

The 202 tests compare the code with independent values: closed forms, simulations, examples worked by hand, the results of the paper and the libraries `arch`, `statsmodels` and `QuantLib`. They also check that no volatility forecast changes when the future returns are changed.

## 9 How to Run

The project requires Python 3.10 or later. The folder should be opened on its own and not from a parent folder which contains other projects, as otherwise the editor might not find the virtual environment.

The simplest way is VS Code, which also works when `python` is not available in the terminal. After opening the folder, run "Python: Create Environment" from the command palette (`Ctrl+Shift+P`), choose Venv and then `requirements-dev.txt` as the dependency file. The environment `.venv` has to be selected as the kernel of the notebooks. Alternatively from the terminal:

```bash
python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pytest tests/ -v
jupyter notebook notebooks
```

The notebooks read the stored data. The first run of notebook 03 takes a few minutes, after which the forecasts are read from `data/processed/`. The simulation which checks the tests of the ES takes some minutes as well and is run on its own with `python -m var_engine.es_backtest`, while `python -m var_engine.dashboard` only writes the dashboard again. The commands `python -m vol_models.data.loader`, `python -m var_engine.data` and `python -m frtb_sbm.data` download the data again and overwrite the stored ones, hence the results could be slightly different from the ones shown. A different trading book only requires changing `configs/book.yaml`.

The code of the paper requires R and is run from the main folder:

```r
install.packages(c("quantmod", "xts", "zoo", "tseries", "moments", "MASS", "ggplot2", "gridExtra", "reshape2"))
```

```bash
Rscript src/analysis.R
```

It downloads the prices and writes the files of `output/`. The ones currently there come from a run in December 2026 and match the tables of the paper up to small differences in the last decimals of the test statistics and log-likelihoods, since Yahoo Finance revises its adjusted prices.

## References

[1] Acerbi, C., & Szekely, B. (2014). Backtesting Expected Shortfall. Risk.

[2] Acerbi, C., & Tasche, D. (2002). On the Coherence of Expected Shortfall. Journal of Banking & Finance.

[3] Artzner, P., Delbaen, F., Eber, J.-M., & Heath, D. (1999). Coherent measures of risk. Mathematical Finance.

[4] Basel Committee on Banking Supervision (2019). Minimum capital requirements for market risk. Bank for International Settlements.

[5] Basel Committee on Banking Supervision (2026). Basel Framework, MAR21: Standardised approach: sensitivities-based method. Bank for International Settlements.

[6] Black, F. (1976). The pricing of commodity contracts. Journal of Financial Economics.

[7] Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. Journal of Econometrics.

[8] Bollerslev, T., & Wooldridge, J. M. (1992). Quasi-maximum likelihood estimation and inference in dynamic models with time-varying covariances. Econometric Reviews.

[9] Christoffersen, P. (1998). Evaluating interval forecasts. International Economic Review.

[10] Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. Journal of Business & Economic Statistics.

[11] Engle, R. F. (1982). Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation. Econometrica.

[12] Engle, R. F., & Ng, V. K. (1993). Measuring and testing the impact of news on volatility. Journal of Finance.

[13] Garman, M. B., & Kohlhagen, S. W. (1983). Foreign currency option values. Journal of International Money and Finance.

[14] Glosten, L. R., Jagannathan, R., & Runkle, D. E. (1993). On the relation between the expected value and the volatility of the nominal excess return on stocks. Journal of Finance.

[15] J.P. Morgan (1996). RiskMetrics Technical Document. J.P. Morgan/Reuters.

[16] Kupiec, P. (1995). Techniques for verifying the accuracy of risk measurement models. Journal of Derivatives.

[17] McNeil, A. J., & Frey, R. (2000). Estimation of tail-related risk measures for heteroscedastic financial time series: an extreme value approach. Journal of Empirical Finance.

[18] McNeil, A. J., Frey, R., & Embrechts, P. (2015). Quantitative Risk Management: Concepts, Techniques and Tools. Princeton University Press.

[19] Mincer, J., & Zarnowitz, V. (1969). The evaluation of economic forecasts. NBER.

[20] Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. Econometrica.

[21] Parkinson, M. (1980). The extreme value method for estimating the variance of the rate of return. Journal of Business.

[22] Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. Journal of Econometrics.

[23] Svensson, L. E. O. (1994). Estimating and interpreting forward interest rates: Sweden 1992-1994. NBER Working Paper.

[24] Tasche, D. (1999). Risk contributions and performance measurement. Technische Universität München.

[25] Tasche, D. (2007). Capital allocation to business units and sub-portfolios: the Euler principle. arXiv.
