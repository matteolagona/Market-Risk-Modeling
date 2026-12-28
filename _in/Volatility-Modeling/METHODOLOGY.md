# Methodology

This document contains the formulas implemented in `src/vol_models/`. The notebooks refer to it instead of repeating the derivations. The references are at the end of the [README](README.md).

## 1. Returns and Notation

The log returns are computed from the adjusted close prices and expressed in percentage:

```math
r_t = 100 \cdot (\ln S_t - \ln S_{t-1}) = \mu + \varepsilon_t, \qquad \varepsilon_t = \sqrt{h_t} \, z_t
```

where $S_t$ is the price at time t, $h_t$ is the conditional variance given the information until $t-1$ and $z_t$ has zero mean and unit variance. All the variances are daily and in squared percentage points, while the volatilities in the plots are annualised as $`\sqrt{252 \, h_t}`$.

## 2. Models

### 2.1 EWMA

The variance is an average of the past squared returns with weights which decrease exponentially:

```math
h_{t+1} = \lambda h_t + (1 - \lambda) r_t^2
```

The mean is assumed to be zero, as in RiskMetrics (J.P. Morgan 1996), which also fixes $\lambda = 0.94$ for daily data. In a second version $\lambda$ is estimated by maximising the normal likelihood. The model has no long-run level, so every shock is permanent.

### 2.2 GARCH(1,1)

The GARCH (Bollerslev, T. 1986) adds a constant:

```math
h_{t+1} = \omega + \alpha \varepsilon_t^2 + \beta h_t
```

with $\omega > 0$, $\alpha \geq 0$, $\beta \geq 0$. When the persistence $\varphi = \alpha + \beta$ is below 1 the variance returns to the unconditional level $\bar{h} = \omega / (1 - \varphi)$, and half of a shock is absorbed in $\ln(0.5) / \ln(\varphi)$ days. The EWMA is the limit in which $\omega = 0$ and $\varphi = 1$.

### 2.3 GJR-GARCH(1,1,1)

The GJR (Glosten, L. R. 1993) adds a term which is active only after a negative shock:

```math
h_{t+1} = \omega + (\alpha + \gamma I_t) \varepsilon_t^2 + \beta h_t, \qquad I_t = 1 \text{ if } \varepsilon_t < 0
```

where $\gamma > 0$ means that a loss raises the variance more than a gain of the same size. We impose $\alpha \geq 0$ and $\alpha + \gamma \geq 0$ so the variance is always positive. The persistence is $\varphi = \alpha + \gamma / 2 + \beta$, since for a symmetric distribution half of the shocks are negative.

### 2.4 Computation

Given the residuals, all three recursions are linear filters of the first order in $h_t$. They are therefore computed with `scipy.signal.lfilter` instead of a loop, which makes hundreds of estimations feasible. The first value of the variance is an exponentially weighted average of the first 75 squared residuals.

## 3. Estimation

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

## 4. Diagnostics

If a model is correct the standardised residuals $\hat z_t = \hat\varepsilon_t / \sqrt{\hat h_t}$ have no structure left. We test this with the Ljung-Box test on $\hat z_t$ and on $\hat z_t^2$ and with the ARCH-LM test (Engle, R. F. 1982), all with 10 lags. The sign bias test (Engle, R. F., & Ng, V. K. 1993) is a regression of $\hat z_t^2$ on a dummy which is 1 if $\hat z_{t-1} < 0$. A significant coefficient means that the model does not fully describe the difference between losses and gains.

The news impact curve is $h_{t+1}$ as a function of $\varepsilon_t$ with $h_t$ fixed at the sample variance.

## 5. Forecasts

At the end of day $t$ the variance of the next day is already known given the parameters. For the following days $E_t[h_{t+i}] = \bar h + \varphi^{i-1} (h_{t+1} - \bar h)$, so the variance over $H$ days is:

```math
\hat h_{t,H} = \sum_{i=1}^{H} E_t[h_{t+i}] = H \bar h + (h_{t+1} - \bar h) \frac{1 - \varphi^H}{1 - \varphi}
```

and for the EWMA it is simply $H h_{t+1}$. The parameters are estimated on a rolling window of 1500 days and kept fixed for 21 days, in which only $h_t$ is updated. No information after $t$ is used, and this is verified in the tests by changing the returns after a given date.

## 6. Variance Proxies

The first proxy is the squared return, which has the correct mean but a very high variance. The second is based on the range of the day (Parkinson, M. 1980):

```math
P_t = \frac{100^2 \cdot (\ln H_t - \ln L_t)^2}{4 \ln 2}
```

where $H_t$ and $L_t$ are the high and the low. It is more precise but only covers the hours in which the market is open. We therefore multiply it by the ratio of the average squared return to the average of $P$ computed on all the days before $t$, with a minimum of 250. The rescaled proxy has approximately the right level on average, but it is not exactly unbiased on each day because the ratio is not constant. The target over $H$ days is the sum of the daily proxies from $t+1$ to $t+H$.

## 7. Evaluation

### 7.1 Loss functions

We use two losses, where $\hat\sigma^2$ is the proxy and $h$ the forecast:

```math
\text{MSE} = (\hat\sigma^2 - h)^2, \qquad \text{QLIKE} = \ln h + \frac{\hat\sigma^2}{h}
```

Both belong to the class which is robust to the noise of the proxy (Patton, A. J. 2011), meaning that with an unbiased proxy the expected ranking is the same that we would obtain with the true variance. This is not the case for other common choices, for example the absolute error or the error on the volatility. Up to a term which does not include the forecast, the QLIKE only depends on the ratio between the two, while the MSE is in squared units of variance and is dominated by a few extreme days. The QLIKE also penalises an underestimation more than an overestimation.

### 7.2 Diebold-Mariano test

Given the difference between the losses of two models $d_t = L_{a,t} - L_{b,t}$, the null hypothesis is $E[d_t] = 0$ and the statistic is:

```math
DM = \frac{\bar d}{\sqrt{\hat V / n}}, \qquad \hat V = \hat\gamma_0 + 2 \sum_{k=1}^{K} \left( 1 - \frac{k}{K+1} \right) \hat\gamma_k
```

where $\hat\gamma_k$ are the autocovariances of $d_t$ and $\hat V$ is the estimator of Newey and West. The forecasts over $H$ days overlap, so their errors are autocorrelated by construction and we choose $K = H - 1 + \lfloor 4 (n/100)^{2/9} \rfloor$. The statistic is compared with the standard normal, and a negative value means that model $a$ is better.

### 7.3 Mincer-Zarnowitz regression

We regress the proxy on the forecast, $`\hat\sigma^2_t = a + b \, h_t + u_t`$. A forecast without bias has $a = 0$ and $b = 1$, which are tested together with a Wald test and the same type of robust covariance. A slope below 1 means that the forecasts move too much.

## 8. Periods of Stress

The one-day losses are assigned to the day which was being forecast and averaged inside each period. The dates are in `configs/config.yaml` and were chosen from the known events, not from the results.

To measure the speed of the models we take the average forecast of the 22 days before the period as the starting level. We then count the days until the forecast is twice this level, and the days needed after its maximum to lose half of the increase. The maximum is searched in the 126 days after the start. This measure is not applied to 2022, in which the volatility rose slowly and there was no single shock.

The effect of one shock is also computed from the estimated parameters. A shock $\varepsilon$ adds $(\alpha + \gamma I) \varepsilon^2$ to the variance of the next day, and after $k$ more days $\varphi^k$ of it is expected to be still present.
