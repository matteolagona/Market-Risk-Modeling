# Methodology

This document contains the formulas implemented in the three packages of `src/`, one part for each. The notebooks refer to it instead of repeating the derivations. The references are at the end of the [README](README.md).

## Part 1 – Volatility

The models are implemented in `src/vol_models/`.

### 1. Returns and Notation

The log returns are computed from the adjusted close prices and expressed in percentage:

```math
r_t = 100 \cdot (\ln S_t - \ln S_{t-1}) = \mu + \varepsilon_t, \qquad \varepsilon_t = \sqrt{h_t} \, z_t
```

where $S_t$ is the price at time t, $h_t$ is the conditional variance given the information until $t-1$ and $z_t$ has zero mean and unit variance. All the variances are daily and in squared percentage points, while the volatilities in the plots are annualised as $`\sqrt{252 \, h_t}`$.

### 2. Models

#### 2.1 EWMA

The variance is an average of the past squared returns with weights which decrease exponentially:

```math
h_{t+1} = \lambda h_t + (1 - \lambda) r_t^2
```

The mean is assumed to be zero, as in RiskMetrics (J.P. Morgan 1996), which also fixes $\lambda = 0.94$ for daily data. In a second version $\lambda$ is estimated by maximising the normal likelihood. The model has no long-run level, so every shock is permanent.

#### 2.2 GARCH(1,1)

The GARCH (Bollerslev, T. 1986) adds a constant:

```math
h_{t+1} = \omega + \alpha \varepsilon_t^2 + \beta h_t
```

with $\omega > 0$, $\alpha \geq 0$, $\beta \geq 0$. When the persistence $\varphi = \alpha + \beta$ is below 1 the variance returns to the unconditional level $\bar{h} = \omega / (1 - \varphi)$, and half of a shock is absorbed in $\ln(0.5) / \ln(\varphi)$ days. The EWMA is the limit in which $\omega = 0$ and $\varphi = 1$.

#### 2.3 GJR-GARCH(1,1,1)

The GJR (Glosten, L. R. 1993) adds a term which is active only after a negative shock:

```math
h_{t+1} = \omega + (\alpha + \gamma I_t) \varepsilon_t^2 + \beta h_t, \qquad I_t = 1 \text{ if } \varepsilon_t < 0
```

where $\gamma > 0$ means that a loss raises the variance more than a gain of the same size. We impose $\alpha \geq 0$ and $\alpha + \gamma \geq 0$ so the variance is always positive. The persistence is $\varphi = \alpha + \gamma / 2 + \beta$, since for a symmetric distribution half of the shocks are negative.

#### 2.4 Computation

Given the residuals, all three recursions are linear filters of the first order in $h_t$. They are therefore computed with `scipy.signal.lfilter` instead of a loop, which makes hundreds of estimations feasible. The first value of the variance is an exponentially weighted average of the first 75 squared residuals.

### 3. Estimation

The parameters maximise the log-likelihood $\sum_t \ell_t$. For the normal and for the Student-t rescaled to unit variance we have:

```math
\ell_t = -\frac{1}{2} \left[ \ln(2\pi) + \ln h_t + \frac{\varepsilon_t^2}{h_t} \right]
```

```math
\ell_t = \ln \frac{\Gamma\left(\frac{\nu+1}{2}\right)}{\Gamma\left(\frac{\nu}{2}\right) \sqrt{\pi (\nu - 2)}} - \frac{1}{2} \ln h_t - \frac{\nu + 1}{2} \ln \left( 1 + \frac{\varepsilon_t^2}{h_t (\nu - 2)} \right)
```

where $\nu > 2$ are the degrees of freedom. The rescaling is needed as otherwise $h_t$ would not be the variance. We use the SLSQP algorithm with the persistence limited to 0.9999, and start from three different points to reduce the risk of a local maximum. In the rolling estimations the starting points are the previous estimates and the first of the three.

The standard errors are the robust ones (Bollerslev, T., & Wooldridge, J. M. 1992):

```math
\widehat{\text{Var}}(\hat\theta) = \frac{1}{n} A^{-1} B A^{-1}, \qquad A = -\frac{1}{n} \sum_t \frac{\partial^2 \ell_t}{\partial \theta \partial \theta'}, \qquad B = \frac{1}{n} \sum_t \frac{\partial \ell_t}{\partial \theta} \frac{\partial \ell_t}{\partial \theta'}
```

with the derivatives computed by finite differences. They are not reliable when a parameter is on its boundary, just like $\alpha$ in the GJR for the S&P 500.

### 4. Diagnostics

If a model is correct the standardised residuals $\hat z_t = \hat\varepsilon_t / \sqrt{\hat h_t}$ have no structure left. We test this with the Ljung-Box test on $\hat z_t$ and on $\hat z_t^2$ and with the ARCH-LM test (Engle, R. F. 1982), all with 10 lags. The sign bias test (Engle, R. F., & Ng, V. K. 1993) is a regression of $\hat z_t^2$ on a dummy which is 1 if $\hat z_{t-1} < 0$. A significant coefficient means that the model does not fully describe the difference between losses and gains.

The news impact curve is $h_{t+1}$ as a function of $\varepsilon_t$ with $h_t$ fixed at the sample variance.

### 5. Forecasts

At the end of day $t$ the variance of the next day is already known given the parameters. For the following days $E_t[h_{t+i}] = \bar h + \varphi^{i-1} (h_{t+1} - \bar h)$, so the variance over $H$ days is:

```math
\hat h_{t,H} = \sum_{i=1}^{H} E_t[h_{t+i}] = H \bar h + (h_{t+1} - \bar h) \frac{1 - \varphi^H}{1 - \varphi}
```

and for the EWMA it is simply $H h_{t+1}$. The parameters are estimated on a rolling window of 1500 days and kept fixed for 21 days, in which only $h_t$ is updated. No information after $t$ is used, and this is verified in the tests by changing the returns after a given date.

### 6. Variance Proxies

The first proxy is the squared return, which has the correct mean but a very high variance. The second is based on the range of the day (Parkinson, M. 1980):

```math
P_t = \frac{100^2 \cdot (\ln H_t - \ln L_t)^2}{4 \ln 2}
```

where $H_t$ and $L_t$ are the high and the low. It is more precise but only covers the hours in which the market is open. We therefore multiply it by the ratio of the average squared return to the average of $P$ computed on all the days before $t$, with a minimum of 250. The rescaled proxy has approximately the right level on average, but it is not exactly unbiased on each day because the ratio is not constant. The target over $H$ days is the sum of the daily proxies from $t+1$ to $t+H$.

### 7. Evaluation

#### 7.1 Loss functions

We use two losses, where $\hat\sigma^2$ is the proxy and $h$ the forecast:

```math
\text{MSE} = (\hat\sigma^2 - h)^2, \qquad \text{QLIKE} = \ln h + \frac{\hat\sigma^2}{h}
```

Both belong to the class which is robust to the noise of the proxy (Patton, A. J. 2011), meaning that with an unbiased proxy the expected ranking is the same that we would obtain with the true variance. This is not the case for other common choices, for example the absolute error or the error on the volatility. Up to a term which does not include the forecast, the QLIKE only depends on the ratio between the two, while the MSE is in squared units of variance and is dominated by a few extreme days. The QLIKE also penalises an underestimation more than an overestimation.

#### 7.2 Diebold-Mariano test

Given the difference between the losses of two models $d_t = L_{a,t} - L_{b,t}$, the null hypothesis is $E[d_t] = 0$ and the statistic is:

```math
DM = \frac{\bar d}{\sqrt{\hat V / n}}, \qquad \hat V = \hat\gamma_0 + 2 \sum_{k=1}^{K} \left( 1 - \frac{k}{K+1} \right) \hat\gamma_k
```

where $\hat\gamma_k$ are the autocovariances of $d_t$ and $\hat V$ is the estimator of Newey and West. The forecasts over $H$ days overlap, so their errors are autocorrelated by construction and we choose $K = H - 1 + \lfloor 4 (n/100)^{2/9} \rfloor$. The statistic is compared with the standard normal, and a negative value means that model $a$ is better.

#### 7.3 Mincer-Zarnowitz regression

We regress the proxy on the forecast, $`\hat\sigma^2_t = a + b \, h_t + u_t`$. A forecast without bias has $a = 0$ and $b = 1$, which are tested together with a Wald test and the same type of robust covariance. A slope below 1 means that the forecasts move too much.

### 8. Periods of Stress

The one-day losses are assigned to the day which was being forecast and averaged inside each period. The dates are in `configs/volatility.yaml` and were chosen from the known events, not from the results.

To measure the speed of the models we take the average forecast of the 22 days before the period as the starting level. We then count the days until the forecast is twice this level, and the days needed after its maximum to lose half of the increase. The maximum is searched in the 126 days after the start. This measure is not applied to 2022, in which the volatility rose slowly and there was no single shock.

The effect of one shock is also computed from the estimated parameters. A shock $\varepsilon$ adds $(\alpha + \gamma I) \varepsilon^2$ to the variance of the next day, and after $k$ more days $\varphi^k$ of it is expected to be still present.

## Part 2 – Tail Risk of the Portfolio

The formulas of the paper are in [paper/paper.md](paper/paper.md) and are not repeated here. This part contains the ones of its extension, implemented in `src/var_engine/`.

### 9. Losses and Risk Measures

With fixed share counts the weights move every day with the prices. The loss on day $t$ is $`L_t = -\mathbf{w}_{t-1}^\top \mathbf{r}_t`$, where $`\mathbf{r}_t`$ are the simple returns of the stocks and $`\mathbf{w}_{t-1}`$ the weights at the close of the day before. The $`\mathrm{VaR}_\alpha`$ is the $\alpha$ quantile of the loss and the expected shortfall is the average of the quantiles beyond it (Acerbi, C., & Tasche, D. 2002):

```math
\mathrm{ES}_\alpha = \frac{1}{1-\alpha} \int_\alpha^1 \mathrm{VaR}_u \, du
```

### 10. Models

All the models use the last 500 days. The Variance-Covariance assumes normal returns with a mean of zero, so given the covariance matrix $\Sigma$ and the positions $\mathbf{x}$:

```math
\sigma_p = \sqrt{\mathbf{x}^\top \Sigma \mathbf{x}}, \qquad \mathrm{VaR}_\alpha = z_\alpha \sigma_p, \qquad \mathrm{ES}_\alpha = \frac{\phi(z_\alpha)}{1-\alpha} \sigma_p
```

where $\Sigma$ has equal weights or the exponential ones of section 2.1 with $\lambda = 0.94$. The Historical Simulation takes the empirical quantile of the returns of the window with the current weights. The Monte Carlo draws 10,000 vectors, in the normal case $\mathbf{r} = C\mathbf{z}$ with $C$ the Cholesky factor of $\Sigma$, and for the Student-t with the normal variance mixture:

```math
\mathbf{r} = \sqrt{\frac{\nu - 2}{W}} \, C\mathbf{z}, \qquad W \sim \chi^2_\nu
```

The parametric Student-t is fitted by maximum likelihood on the losses of the window with location zero and scale $s$. With $`q = t_\nu^{-1}(\alpha)`$ and $`f_\nu`$ the density of the standard Student-t:

```math
\mathrm{VaR}_\alpha = s \, q, \qquad \mathrm{ES}_\alpha = s \, \frac{f_\nu(q)}{1-\alpha} \, \frac{\nu + q^2}{\nu - 1}
```

### 11. Backtests

The number of violations is tested with the Kupiec test and their independence with the one of Christoffersen, just like in the paper. The sum of the two statistics is the conditional coverage test. For the ES we use the second test of Acerbi and Szekely (2014) with p-values obtained by simulation, where $`I_t = 1`$ if the loss exceeds the VaR:

```math
Z_2 = 1 - \frac{1}{T(1-\alpha)} \sum_{t=1}^{T} \frac{L_t I_t}{\mathrm{ES}_{\alpha,t}}
```

It is zero on average for a correct model and negative when the risk is understated. The test of McNeil and Frey (2000) only looks at the residuals $`(L_t - \mathrm{ES}_{\alpha,t}) / \mathrm{ES}_{\alpha,t}`$ of the violation days, whose mean is tested with a bootstrap.

### 12. Contributions and Performance

Let $`c_{i,t} = -w_{i,t-1} r_{i,t}`$ be the loss caused by stock $i$. The contributions to the VaR and to the ES (Tasche, D. 1999) sum exactly to the total:

```math
\mathrm{CVaR}_i = z_\alpha \, \frac{\widehat{\mathrm{Cov}}(c_i, L)}{\sigma_L}, \qquad \mathrm{CES}_i = \frac{1}{n(1-\alpha)} \sum_{t \in \text{tail}} c_{i,t}
```

The definitions of the ratios, the alpha and the drawdowns are in [notebook 07](notebooks/07_performance_and_dashboard.ipynb).

## Part 3 – Regulatory Capital

The rules are implemented in `src/frtb_sbm/`, next to each of them is the paragraph of the Basel Framework it comes from.

### 13. Source and Scope

The rules are the ones of chapter MAR21 of the Basel Framework, in the version published on 23 March 2026 and in force since 1 January 2023. It contains the standard of the Basel Committee of January 2019 with the later answers to the questions of the banks. One difference matters here: in the 2019 document the curvature shock uses the largest delta weight of the risk class, while in the current text it is the largest one of the bucket (MAR21.99). We use the latter. All the parameters are in `configs/regulation.yaml` and each table has its paragraph next to it. The local versions of the rules, such as the European and the American ones, may differ and were not considered.

| Included | Excluded |
|---|---|
| General interest rate risk (GIRR), credit spread risk of non-securitisations (CSR), equity, commodity, and FX | Securitisations, with and without the correlation trading portfolio |
| Delta, vega, and curvature | Default risk charge and residual risk add-on |
| One risk-free curve per currency, one bond curve per issuer | Inflation, cross-currency basis, more curves in one currency, bond-CDS basis |
| Equity spot prices | Equity repo rates |
| Commodity prices by maturity | Delivery location of the commodities |

Table 1: Scope of the implementation.

The standardised approach is the sum of the sensitivities-based method, the default risk charge and the residual risk add-on (MAR20.4), so the results are only the first of the three components. For a book with corporate bonds the second would not be negligible. The repo rate has a weight equal to 1% of the one of the spot price (MAR21.77) and its sensitivity is the one of the forward multiplied by the maturity, thus for options up to one year it would add around 1% of the weighted delta.

### 14. Market and Pricing

#### 14.1 Curves

Zero rates $z(t)$ are continuously compounded, defined on the ten tenors of MAR21.8 and interpolated linearly, with constant values outside. An issuer has a spread $s(t)$ defined on the five tenors of MAR21.9:

```math
D(t) = e^{-(z(t) + s(t)) \, t}
```

The euro curve uses the Svensson parameters of the ECB (Svensson, L. E. O. 1994). For the dollar we solve for the zero rates which give back the par yields of the Treasury, with coupons every six months. The par yield at 15 years is not published and is interpolated between 10 and 20. For sterling the overnight rate is used at every tenor.

#### 14.2 Instruments

| Instrument | Value |
|---|---|
| Bond | Discounted cash flows with the curve and the spread of the issuer, coupons included |
| Swap | $`N (1 - D(T) - K \sum_i D(i))`$ for the payer of the fixed rate, with annual payments |
| Swaption | Normal model of Bachelier on the forward swap rate |
| Equity option | Black-Scholes with a continuous dividend yield |
| FX forward and option | Covered interest parity and Garman-Kohlhagen |
| Commodity future and option | Change of the futures price, model of Black |

Table 2: Pricing of the instruments.

All the options are European, also the ones which on the market are American. The normal model for swaptions is allowed by MAR21.28, which requires the lognormal one for equities, commodities and exchange rates. The value is converted to euro, therefore each instrument in a foreign currency also has an exchange rate risk.

### 15. Sensitivities

#### 15.1 Delta

| Risk class | Risk factor | Shift | Paragraph |
|---|---|---|---|
| GIRR | Zero rate at each tenor | 0.0001 | MAR21.8, MAR21.19 |
| CSR | Credit spread at each tenor | 0.0001 | MAR21.9, MAR21.20 |
| Equity | Spot price | 1% | MAR21.12, MAR21.21 |
| Commodity | Price at each tenor | 1% | MAR21.13, MAR21.23 |
| FX | Exchange rate against the euro | 1% | MAR21.14, MAR21.24 |

Table 3: Risk factors and shifts of the delta.

```math
s_k = \frac{V(x_k + \text{shift}) - V(x_k)}{\text{shift}}
```

The shift is applied in one direction only and the implied volatility does not change ("sticky strike", MAR21.27). For an option with cash gamma $`\Gamma = S^2 \, \partial^2 V / \partial S^2`$ the result is then close to $`S \, \partial V / \partial S + 0.005 \, \Gamma`$. A shift at one tenor decreases linearly to zero at the two adjacent ones, hence the sum over the tenors is the sensitivity to a parallel move.

#### 15.2 Vega

```math
s_k = \sigma \, \frac{\partial V}{\partial \sigma}
```

It is computed with a central difference and split linearly between the two closest option maturities of 0.5, 1, 3, 5 and 10 years, for swaptions also between the residual maturities of the swap (MAR21.8, MAR21.25). For exchange rates we use one bucket for each currency pair, since the risk factor is the volatility of the pair and the text does not give a more specific rule. This is our interpretation.

#### 15.3 Curvature

Only for the instruments with optionality (MAR21.2), with $`x_k^{\pm}`$ the factor after the shock (MAR21.5):

```math
CVR_k^{+} = -\sum_i \left( V_i(x_k^{+}) - V_i(x_k) - RW_k \, s_{ik} \right), \qquad CVR_k^{-} = -\sum_i \left( V_i(x_k^{-}) - V_i(x_k) + RW_k \, s_{ik} \right)
```

where $`s_{ik}`$ is the same delta of section 15.1, summed over the tenors. The shock is relative for equities, exchange rates and commodities and a parallel shift for the curves. For the options between two currencies different from the euro the FX values are divided by 1.5 (MAR21.98).

### 16. Aggregation

#### 16.1 Delta and vega

With $`WS_k = RW_k \, s_k`$ and net sensitivities (MAR21.4):

```math
K_b = \sqrt{\max\left(0, \; \sum_k WS_k^2 + \sum_k \sum_{l \neq k} \rho_{kl} \, WS_k \, WS_l \right)}, \qquad \text{Charge} = \sqrt{\sum_b K_b^2 + \sum_b \sum_{c \neq b} \gamma_{bc} \, S_b \, S_c}
```

where $`S_b = \sum_k WS_k`$. If the quantity under the second root is negative, the alternative specification is used:

```math
S_b = \max\left( \min\left( \sum_k WS_k, \; K_b \right), \; -K_b \right)
```

For the "other sector" buckets of credit and equity $`K_b = \sum_k |WS_k|`$ (MAR21.56, MAR21.79).

#### 16.2 Curvature

```math
K_b^{\pm} = \sqrt{\max\left(0, \; \sum_k \max(CVR_k^{\pm}, 0)^2 + \sum_k \sum_{l \neq k} \rho_{kl} \, CVR_k^{\pm} \, CVR_l^{\pm} \, \psi(CVR_k^{\pm}, CVR_l^{\pm}) \right)}
```

$`K_b = \max(K_b^{+}, K_b^{-})`$ and $S_b$ is the sum of the $CVR$ of the selected side. If the two are equal the side with the larger sum is selected. The function $\psi$ is 0 when both arguments are negative and 1 otherwise, and across the buckets:

```math
\text{Charge} = \sqrt{\max\left(0, \; \sum_b K_b^2 + \sum_b \sum_{c \neq b} \gamma_{bc} \, S_b \, S_c \, \psi(S_b, S_c) \right)}
```

The correlations are the squares of the delta ones, without the dimensions of tenor and basis (MAR21.100, MAR21.101).

#### 16.3 Scenarios and total

| Scenario | Correlation |
|---|---|
| Low | $`\max(2\rho - 1, \; 0.75 \rho)`$ |
| Medium | $\rho$ |
| High | $`\min(1.25 \rho, \; 1)`$ |

Table 4: Correlation scenarios (MAR21.6), the same for $\gamma$. For curvature they are applied after the square.

The charges of all risk classes and measures are summed for each scenario and the requirement is the largest of the three sums (MAR21.7).

### 17. Parameters

| Parameter | Value | Paragraph |
|---|---|---|
| GIRR delta weights | From 1.7% at 0.25 years to 1.1% from 5 years on | MAR21.42 |
| Division by $\sqrt{2}$ | EUR, USD, GBP, AUD, JPY, SEK, CAD and the reporting currency | MAR21.44 |
| GIRR correlations | Table of the text, equal to $`\max(e^{-0.03 \lvert T_k - T_l \rvert / \min(T_k, T_l)}, \; 40\%)`$ rounded; 50% across currencies | MAR21.46, MAR21.50 |
| CSR buckets and weights | 18 buckets, from 0.5% to 12% | MAR21.51, MAR21.53 |
| CSR correlations | 35% between names (80% for indices), 65% between tenors; across buckets rating and sector | MAR21.54 to MAR21.57 |
| Equity buckets and weights | 13 buckets, from 15% to 70% | MAR21.72, MAR21.77 |
| Equity correlations | From 7.5% to 25% between names (80% for indices); 15%, 45% and 75% across buckets | MAR21.78, MAR21.80 |
| Commodity weights | 11 buckets, from 20% to 80% | MAR21.82 |
| Commodity correlations | From 15% to 95% between commodities, 99% between tenors; 20% across buckets | MAR21.83, MAR21.85 |
| FX | 15%, divided by $\sqrt{2}$ for the main pairs and their crosses; 60% across currencies | MAR21.87 to MAR21.89 |
| Vega weights | $`\min(55\% \sqrt{LH / 10}, \; 100\%)`$: 77.78% for large companies and indices, 100% for the rest | MAR21.92 |
| Vega correlations | $`e^{-0.01 \lvert T_k - T_l \rvert / \min(T_k, T_l)}`$ by the delta correlation, or by the same term on the underlying maturity | MAR21.93 to MAR21.95 |
| Curvature shocks | Largest delta weight of the bucket | MAR21.98, MAR21.99 |

Table 5: Parameters and their paragraphs.

The tables were compared number by number with the text of the regulation after being written.

### 18. Analysis

#### 18.1 Contributions

The capital $C$ is homogeneous of degree one in the size of the positions, hence with the Euler principle (Tasche, D. 2007):

```math
C = \sum_i w_i \frac{\partial C}{\partial w_i}, \qquad w_i = 1
```

The derivatives are central differences with a step of 0.0001, in the binding scenario. The incremental capital is instead the capital of the book minus the one without the position, and does not sum to the total.

#### 18.2 Size of a hedge

For a position and a hedge with weighted sensitivities 1 and $-h$ and correlation $\rho$ the charge is $`\sqrt{1 + h^2 - 2\rho h}`$. It is lowest at $h = \rho$ and equal to the one without hedge at $h = 2\rho$.

#### 18.3 Historical expected shortfall

Given the returns over 10 days with overlapping observations, the expected shortfall is the average of the worst 2.5%, where the last observation enters only with the fraction needed. It is computed for a long and for a short position and we keep the larger. The scaling is $`\sqrt{LH / 10}`$ with the liquidity horizon $LH$ of MAR33.12. The value in stress is the highest of all the windows of 250 observations.
