# The energy test: theory

ndtest compares two samples of points in any number of dimensions through their energy distance. This document states the statistic, the permutation test built on it, the closed-form approximation of the null, and what is measured about each. The usage is in [energy_usage.md](energy_usage.md) and the [README](../README.md); timings and memory behaviour are in [performance.md](performance.md). The Kolmogorov–Smirnov test of the package is described in [ks_theory.md](ks_theory.md).

## 1. The energy distance

For two samples $X_1, \dots, X_M$ and $Y_1, \dots, Y_N$ in $\mathbb{R}^d$ with the Euclidean distance, the energy distance is

$$
E_{M,N} = 2 \, \overline{d}_{XY} - \overline{d}_{XX} - \overline{d}_{YY}, \qquad \overline{d}_{XY} = \frac{1}{MN} \sum_{i,j} \lVert X_i - Y_j \rVert,
$$

with $\overline{d}_{XX}$ and $\overline{d}_{YY}$ the mean distances within each sample, the pairs of a point with itself included. `energy_distance` returns it, and it is the statistic of `energynd2s`.

Its population counterpart $E(P, Q) = 2 \, \mathbb{E} \lVert X - Y \rVert - \mathbb{E} \lVert X - X' \rVert - \mathbb{E} \lVert Y - Y' \rVert$ is 0 exactly when $P = Q$, for distributions with a finite mean (Székely & Rizzo 2013, Proposition 1), and $E(P, Q)^2$ is the squared maximum mean discrepancy of the kernel $-\lVert x - y \rVert$ (Sejdinovic et al. 2013). The test is omnibus: any difference of the two distributions raises the distance, by an amount that the metric sets. The Kolmogorov–Smirnov test weighs the differences by distribution functions instead, and the two tests are compared in the [README](../README.md#kolmogorovsmirnov-test-or-energy-test).

The distance weighs every feature by its spread: a feature that spans a hundred times the range of another makes the difference of two points along it a hundred times larger. `scale` rebalances the features before the distances are taken; Section 4 states what it decides.

## 2. The permutation test

Under the null hypothesis $P = Q$ the pooled sample of $n = M + N$ points is exchangeable, which is what the two-sample energy test rests on (Baringhaus & Franz 2004; Székely & Rizzo 2013). `energynd2s` draws `permutations` random relabellings of it, each a split into samples of the sizes $M$ and $N$, and returns

$$
p = \frac{1 + \#\{\pi : E_\pi \ge E\}}{1 + P},
$$

with $P$ the number of relabellings. $\Pr(p \le \alpha)$ is at most $\alpha$ at every sample size (Phipson & Smyth 2010), so the test is exact. Over 500 pairs of samples of 1,000 points in the plane, drawn from one distribution, with 199 relabellings, the fraction with $p \le 0.05$ is 0.042 on independent standard normal coordinates and 0.052 on the ridge of the table in Section 3, at a standard error of 1 point.

A relabelling whose statistic equals the observed one in exact arithmetic is a tie and enters the count. The observed statistic and that of a relabelling are sums of the same distances in different orders, so on discrete samples, where ties are many, the two floats differ by a rounding; `energynd2s` counts a relabelling within `r_tol` times the mean of the pooled distance matrix of the observed statistic as a tie, in both tails, `energynd2s_jax` does the same at the tolerance the caller gives, 0 by default, and the chunked mode of both scales the tolerance by the mean distance of the sub-samples of the observed estimate instead ([energy_usage.md](energy_usage.md#ties-rtol)).

The exactness holds for any statistic of the pooled sample, so it survives two choices that change the statistic.

- **`scale`.** A vector of positive multipliers applied to the features of both samples, or `"unit_variance"` for the inverse standard deviation of every feature of the pooled sample. A multiplier computed from the pooled sample alone is the same for every relabelling, so the test stays exact; one computed from a single sample would not.
- **`chunk_size` with `chunk_iter` (and `chunk_unbiased`).** Every statistic, the observed one and those of the relabellings, is then a Monte Carlo estimate: the average of `chunk_iter` energy distances, each between two random sub-samples of `chunk_size` points, drawn without replacement, one from each sample. The relabelling shuffles the pooled sample before it draws the sub-samples, so the test stays exact. By default (`chunk_unbiased=False`), the estimate is biased. A sub-sample of $c$ points counts the zero distance of a point to itself among its $c^2$ pairs, so the mean distance within it is $(1 - 1/c)$ times the mean over its pairs of distinct points, while the mean distance between the two sub-samples is not affected. With $\overline{d}_{XX}$ and $\overline{d}_{YY}$ the mean distances within the whole samples, the expectation of an estimate is the energy distance of the whole samples plus $\overline{d}_{XX} \left[1 - \frac{c - 1}{c} \frac{M}{M - 1}\right] + \overline{d}_{YY} \left[1 - \frac{c - 1}{c} \frac{N}{N - 1}\right]$, a positive term of order $1/c$ that `chunk_iter` does not reduce: it averages the noise of the estimate. Two samples of one distribution then have an expected statistic of about $2 \, \mathbb{E} \lVert x - x' \rVert / c$, and two identical samples a positive statistic, where the energy distance of the whole samples is 0. Setting `chunk_unbiased=True` (which requires `chunk_size >= 2` and both samples of size at least 2) removes the sub-sample self-pairs from the within-sample means and restores the whole samples' self-pair shares, multiplying the two sub-sample within-sample means by $\frac{M - 1}{M}\frac{c_1}{c_1 - 1}$ and $\frac{N - 1}{N}\frac{c_2}{c_2 - 1}$ (where $c_1 = \min(M, c)$ and $c_2 = \min(N, c)$). That estimator is strictly unbiased for the whole-sample V-statistic energy distance while keeping the permutation test exact; individual draws can then take small negative values (around 0 for identical samples).

The p-value is a multiple of $1/(1 + P)$ and never 0. `permutation_resolution(permutations=P)` returns that floor and the spacing of the attainable p-values; `permutation_resolution(alpha=a)` returns the smallest count that can reject at level $a$.

`energynd2s` draws no relabelling with `permutations=None`: it returns the statistic with the p-values of the closed-form null of Section 3 under `law`, at the cost of that law. Those p-values are not exact at any level. The chunked options, which change the statistic, are refused there. `p_lower` is None under `law="rank_one"` and `law="three_moment"`, which put zero probability below their lower support boundary where the permutation null still carries mass (Section 3), so their lower-tail p-value would be wrong there; under `law="quadratic"` both p-values are those of the law, `p_lower` being None again where the inversion fell back to the three-moment law past `work_cap`.

### The two p-values and the two-tailed p-value

The energy distance is 0 for two identical samples and positive for two random samples of one distribution, so an observed statistic below the relabelled ones is also evidence against the exchangeability: it says that the two samples are closer together than chance would produce. The tests return the two one-sided p-values of the permutation null next to the statistic,

$$
p_{\text{upper}} = \frac{1 + c_{\ge}}{1 + P}, \qquad p_{\text{lower}} = \frac{1 + c_{\le}}{1 + P},
$$

with $c_{\ge}$ and $c_{\le}$ the numbers of relabellings with a statistic at least and at most the observed one. The smaller of the two names the side of the null on which the observed statistic lies: $p_{\text{lower}}$ toward the low end, which is what a sample simulated from a model that was fitted to the first sample by minimizing the very distance produces, and $p_{\text{upper}}$ toward the high end. Whether the deviation is significant is read from it at the level of the caller. The two-tailed p-value is

$$
p = \min\bigl(1,\; 2 \min(p_{\text{upper}}, p_{\text{lower}})\bigr),
$$

and it is exact in the sense of the one-tailed one: with no tie the observed statistic takes each of the $1 + P$ ranks of the sorted statistics with the same probability, exactly $2k$ of them give $p \le 2k/(1 + P)$, and the test rejects at each level it can attain with a probability equal to that level. Its floor is $2/(1 + P)$: 39 relabellings are the least that can reject at 0.05, against 19 one-tailed. Doubling the smaller count instead of the smaller p-value, $(1 + \min(2 \min(c_{\ge}, c_{\le}), P))/(1 + P)$, rejects at each attainable level with a probability one step of $1/(1 + P)$ above it: with 99 relabellings, 0.06 at the level 0.05 and 0.02 at 0.01, against 0.04 and 0 under the formula above. Two identical samples give the floor $2/(1 + P)$ with $p_{\text{upper}} = 1$, and two samples from distributions that differ enough give the same p-value with $p_{\text{lower}} = 1$.

With `permutations=None` the two p-values are those of the quadratic law, when its inversion ran, and the two-tailed p-value is formed from them in the same way; the other two laws give no `p_lower` (Section 3).

## 3. The closed-form null

The permutation p-value is exact and stops at $1/(1+P)$. `energy_null` gives the null of the statistic in closed form, and `energynd2s` with `permutations=None` returns its p-value: the exact mean and standard deviation of the energy distance over every split of the pooled sample, and a p-value with no floor from one of three laws for the shape of the null.

### A quadratic form

Write $D$ for the $n \times n$ matrix of the pooled pairwise distances, $C = I - \mathbf{1}\mathbf{1}^\top / n$, $a \in \{0, 1\}^n$ the labelling ($a_i = 1$ for the first sample), $\rho = M / n$ and $u = a - \rho \mathbf{1}$. Expanding the three means of $E_{M,N}$ in $u$ gives

$$
E_{M,N} = -\frac{u^\top \tilde{D} u}{\rho^2 (1 - \rho)^2 n^2}, \qquad \tilde{D} = C D C,
$$

because $u$ is orthogonal to $\mathbf{1}$ and a constant added to all distances cancels. The Euclidean distance is of negative type, so $-\tilde{D}$ is positive semi-definite: $-\tilde{D} = \sum_k \lambda_k v_k v_k^\top$ with $\lambda_k \ge 0$, and

$$
E_{M,N} = \frac{1}{\rho^2 (1 - \rho)^2 n^2} \sum_k \lambda_k (v_k^\top u)^2.
$$

### Exact moments at any size

The mean and the variance of the null are identities of the permutation distribution, exact for any two samples of any size, and need no spectrum. With $A = -\tilde{D}$ the statistic is $T / (\rho^2 (1-\rho)^2 n^2)$ with $T = a^\top A a$, where $a$ is the indicator of a random subset of size $M$. Every term of $T$ and $T^2$ is a product of labels of its distinct indices, and the probability that $r$ given distinct indices all lie in the subset is the ratio of falling factorials $e_r = (M)_r / (n)_r$. With $\tau = \operatorname{tr} A$, $s_2 = \sum_{ij} A_{ij}^2$ and $d_2 = \sum_i A_{ii}^2$,

$$
\mathbb{E}_\pi[T] = (e_1 - e_2)\,\tau, \qquad \mathbb{E}_\pi[T^2] = (e_3 - e_4)\,Q_3 + (e_2 - e_4)\,Q_2 + (e_1 - e_4)\,Q_1,
$$

$$
Q_1 = d_2, \qquad Q_2 = \tau^2 + 2 s_2 - 7 d_2, \qquad Q_3 = 12 d_2 - 2 \tau^2 - 4 s_2,
$$

and $\mathrm{sd}_\pi[E] = \sqrt{\mathbb{E}_\pi[T^2] - \mathbb{E}_\pi[T]^2} \, / \, (\rho^2 (1-\rho)^2 n^2)$. `energy_null` returns the two as `mean` and `sd`, and $z = (E - \mathbb{E}_\pi[E]) / \mathrm{sd}_\pi[E]$. Over $10^6$ relabellings of each pooled sample of the table below, the standardized statistics have a mean within 0.002 of 0 and a standard deviation within 0.003 of 1, which is the sampling error of $10^6$ draws.

### Three laws for the shape

As $M$ and $N$ grow, the labelling restricted to the subspace orthogonal to $\mathbf{1}$ is nearly a standard normal vector, and the centered statistic converges in law to the Gaussian quadratic form (Hoeffding 1948; Gregory 1977; Székely & Rizzo 2013, section 8)

$$
Q = \sum_j \mu_j (Z_j^2 - 1), \qquad \mu_j = \frac{\lambda_j}{\sqrt{2 S_2}}, \qquad S_k = \sum_j \lambda_j^k,
$$

with independent standard normals $Z_j$: unit variance, so that $z$ compares with $Q$ directly. The shape of the null is fixed by the spectrum of the pooled sample alone. Its skewness is $\sqrt{8} \, S_3 / S_2^{3/2}$, largest when one eigenvalue carries the whole spectrum ($\sqrt{8}$) and smaller for every other. Three closed forms give the p-value of $Q$, each using more of the spectrum.

- **`law="rank_one"`.** One eigenvalue carries the spectrum: $1 + \sqrt{2} \, z$ is $\chi^2_1$ and the p-value is its survival function. It needs the trace and $S_2$ only. Of all the non-negative quadratic forms of standard normals with the same mean, this one has the widest upper tail beyond 1.54 times that mean (Székely & Bakirov 2003), so away from rank one its p-value is too large.
- **`law="three_moment"` (the default).** $Q$ as a scaled $\chi^2_d$ with $d = 8 / \mathrm{skew}^2$, which matches the mean, the variance and the skewness. $S_3 = \operatorname{tr} A^3$ is one matrix product.
- **`law="quadratic"`.** The distribution of $Q$ over all eigenvalues, by Imhof's (1961) inversion of its characteristic function. It needs the eigendecomposition of $A$. Where the inversion would integrate more than `work_cap` panel-and-term pairs ($2 \times 10^7$ by default; `None` removes the cap), the three-moment p-value stands in and `quadratic_exact` is False; `inversion_bytes` ($2^{24}$ bytes, 16 MiB, by default) bounds the float64 tensor of each integration panel chunk.

Imhof's inversion turns the p-value into an integral over $t$ of a damped oscillation, $\frac{1}{\pi} \int_0^\infty \sin(\theta(t)) \, e^{-\rho(t)} / t \, \mathrm{d}t$ with $\theta(t) = \tfrac12 \sum_j \arctan(2 t \mu_j) - t(z + \sum_j \mu_j)$ and $\rho(t) = -\tfrac14 \sum_j \log(1 + 4 t^2 \mu_j^2)$. The integrand is integrated period by period, 16 Gauss-Legendre nodes per period, and the number of periods grows with the distance of $z$ from the mean; each period is evaluated at every term $\mu_j$, so one chunk of periods holds a `(panels, 16, n_terms)` float64 tensor. `inversion_bytes` bounds that tensor: at 16 MiB it holds $2^{21}$ entries, that is $2^{21} / (16 \, n_{\text{terms}})$ periods per chunk, and the remaining periods are integrated in further chunks that change no digit of the sum (the chunks are summed in order). A smaller chunk keeps the tensor inside the CPU caches: on an Intel Xeon Gold 6248 the inversion runs 30% to 48% faster at 16 MiB than at 160 MB, and a further 10% to 20% faster at 1 to 4 MiB ([performance.md](performance.md#resource-budgets)).

The p-value is $\tfrac12$ minus the float64 sum of the integrand over every period, so below about $10^{-13}$ it is the rounding of that sum and not a measurement of the tail. On a Gaussian sample of 1,000 + 1,000 points in three dimensions, three summation orders of the same integral (numpy's, 20 joblib threads and a numba `prange` loop) gave $8.3 \times 10^{-16}$, $9.4 \times 10^{-16}$ and $5.2 \times 10^{-15}$ at $z = 273$, where 7.8 million panel-terms are summed, $2.1 \times 10^{-15}$, $2.1 \times 10^{-15}$ and 0 at $z = 484$ (14.3 million), and 0 three times at $z = 61$. A p-value of the law below that floor is read as smaller than $10^{-13}$, never as a number.

### Calibration

The table compares each law with the null itself. Every pooled sample is split 400 + 400 points unless stated, both samples drawn from the same distribution; the reference is the fraction of $10^6$ random relabellings whose standardized statistic reaches a threshold, at three levels. A cell gives the ratio of the law's p-value to that fraction at $10^{-2}$, $10^{-3}$ and $10^{-4}$: above 1 conservative, below 1 anti-conservative. At $10^{-4}$ about 100 relabellings reach the threshold, so the ratios there have a standard error of 10 percent.

| Pooled sample | Largest eigenvalue's share of $S_2$ | Skewness | Rank-one law | Three-moment law | Quadratic law |
|---|---|---|---|---|---|
| uniform, 1-D | 0.92 | 2.54 | 1.12 / 1.20 / 1.24 | 1.02 / 0.91 / 0.77 | 1.01 / 0.99 / 0.94 |
| standard normal, 1-D | 0.88 | 2.43 | 1.16 / 1.34 / 1.56 | 1.01 / 0.91 / 0.80 | 1.01 / 1.02 / 1.05 |
| a ridge: $\log_{10} y = 1.3 \log_{10} x + 0.1 + 0.2 \varepsilon$, $x$ uniform in $[0.1, 10]$ | 0.91 | 2.50 | 1.12 / 1.30 / 1.55 | 1.00 / 0.95 / 0.90 | 1.00 / 1.04 / 1.12 |
| the same ridge with a scatter of 0.02 | 0.93 | 2.56 | 1.10 / 1.21 / 1.12 | 1.00 / 0.93 / 0.71 | 1.00 / 1.01 / 0.86 |
| Gaussian, 3-D, axis ratios 10 / 3 / 2 | 0.88 | 2.41 | 1.16 / 1.32 / 1.48 | 1.01 / 0.88 / 0.74 | 1.01 / 1.01 / 0.99 |
| Gaussian, isotropic, 2-D | 0.47 | 1.80 | 1.47 / 2.69 / 4.85 | 0.99 / 0.97 / 0.85 | 1.00 / 1.05 / 1.03 |
| Gaussian, isotropic, 3-D | 0.34 | 1.50 | 1.67 / 3.70 / 8.18 | 0.99 / 0.99 / 0.87 | 1.00 / 1.05 / 1.00 |
| Gaussian, isotropic, 4-D | 0.27 | 1.32 | 1.83 / 4.58 / 11.91 | 0.99 / 1.02 / 0.97 | 1.00 / 1.07 / 1.09 |
| the ridge with a scatter of 0.2, 30 + 30 points | 0.89 | 2.44 | 1.15 / 1.49 / 2.23 | 1.01 / 1.04 / 1.24 | 1.01 / 1.16 / 1.55 |
| Gaussian, isotropic, 2-D, 30 + 30 points | 0.61 | 1.83 | 1.49 / 2.77 / 5.36 | 1.04 / 1.07 / 1.08 | 1.04 / 1.22 / 1.50 |

In every row $\varepsilon$ is standard normal. What the table says.

- **The three-moment law** is within 2% of the null at $10^{-2}$ on every sample and within 12% at $10^{-3}$. At $10^{-4}$ it is anti-conservative by 3% to 29% on the samples of 400 + 400 points (0.71 to 0.97) and conservative on those of 30 + 30 points, by a quarter on the ridge and by a twelfth on the isotropic sample (1.24 and 1.08).
- **The rank-one law** is conservative at every level on every sample. On the first six rows, where the largest eigenvalue holds 0.88 or more of $S_2$, it is within 16% at $10^{-2}$ and conservative by a factor 1.1 to 1.6 at $10^{-4}$; on the isotropic samples of the next three rows, by a factor 1.5 to 1.8 at $10^{-2}$ and 4.9 to 11.9 at $10^{-4}$. On 30 + 30 points it is farther from the null: 2.23 on the ridge and 5.36 on the isotropic sample at $10^{-4}$.
- **The quadratic law** is within 2% of the null at $10^{-2}$ and within 7% at $10^{-3}$ on every sample of 400 + 400 points; at $10^{-4}$ it lies between 0.86 and 1.12. On 30 + 30 points it is within 4% at $10^{-2}$ and within 22% at $10^{-3}$, and conservative by about a half at $10^{-4}$ (1.55 and 1.50).

In the **lower tail**, which `p_lower` reads, only the quadratic law stays usable. The rank-one law has no mass below $z = -1/\sqrt{2} \approx -0.71$, and the three-moment law has no mass below $z = -\sqrt{d/2} = -2/\mathrm{skew}$; by the Cauchy–Schwarz inequality $S_1 S_3 \ge S_2^2$, both boundaries lie strictly to the right of the quadratic form's lower endpoint $-\sum_j \mu_j$ whenever at least two eigenvalues differ. Over $10^6$ relabellings of four designs, the table gives the ratio of each law's lower-tail probability to the empirical level at $10^{-2}$, $10^{-3}$ and $10^{-4}$:

| Dimensions | Pooled sample | Three-moment lower boundary ($z$) | Null mass below boundary | Rank-one law | Three-moment law | Quadratic law |
|---|---|---|---|---|---|---|
| 2 | ridge, scatter 0.2, 400 + 400 | $-0.82$ | 0.114 | 0 / 0 / 0 | 0 / 0 / 0 | 0.99 / 0.98 / 0.99 |
| 2 | Gaussian, isotropic, 400 + 400 | $-1.11$ | 0.035 | 0 / 0 / 0 | 0 / 0 / 0 | 1.02 / 1.08 / 1.21 |
| 2 | Gaussian, isotropic, 30 + 30 | $-1.09$ | 0.045 | 0 / 0 / 0 | 0 / 0 / 0 | 0.93 / 1.09 / 1.39 |
| 3 | Gaussian, isotropic, 400 + 400 | $-1.32$ | 0.012 | 0 / 0 / 0 | 0 / 0 / 0 | 1.04 / 1.17 / 1.29 |

The permutation null puts 1.2% to 11.4% of its splits below the three-moment boundary, where both $\chi^2$ laws return $p = 0$ and would name the lower side of every split there. The quadratic law stays between 0.93 and 1.39 of the empirical level down to $10^{-4}$, so `energynd2s` and `energynd2s_jax` with `permutations=None` return `p_lower` under `law="quadratic"` only (the two-tailed p-value $\min(2 \min(p_{\text{upper}}, p_{\text{lower}}), 1)$ is formed from the two) and return None for it under the other two laws.

![Comparison of the rank-one, three-moment and quadratic-form probability densities with the empirical permutation null histogram on linear and logarithmic scales](figures/energy_lower_tail_pdf.svg)

The figure contrasts the three analytical densities against the empirical histogram of 500,000 random relabellings on two 400 + 400 pooled samples (top row: linear density clipped at 1.35; bottom row: logarithmic density down to $3 \times 10^{-4}$; thin vertical lines mark the left support boundaries $-1/\sqrt{2} \approx -0.71$ for `rank_one` and $-\sqrt{d_{\mathrm{eff}}/2}$ for `three_moment`; generated with `python tools/plot_energy_lower_tail.py`). On the 2-D ridge ($d_{\mathrm{eff}} = 1.29 < 2$, left), both `rank_one` ($d = 1$) and `three_moment` ($d < 2$) have $\chi^2_d$ densities that diverge as $(z - z_0)^{d/2 - 1}$ at their left boundaries while 11.9% of relabellings fall strictly left of $-0.80$ in the zero-density region. On the 2-D isotropic Gaussian ($d_{\mathrm{eff}} = 2.46 > 2$, right), `three_moment` vanishes cleanly to 0 at $-1.11$ rather than diverging, yet still assigns zero probability to the 3.5% of relabellings below $-1.11$. In both regimes the exact quadratic-form density tracks the permutation histogram smoothly into the deep lower tail toward $-\sum_j \mu_j$.

The time of each law is measured in [performance.md](performance.md#the-cost-of-the-three-laws).

## 4. Limits

1. **The laws are approximations with a measured range.** The mean and the standard deviation of `energy_null` are exact; the shape is the Gaussian quadratic form, exact only as the samples grow. The table of Section 3 states the range on the samples measured, at 30 + 30 and 400 + 400 points, and nothing is measured below $10^{-4}$: the reference there is the fraction of $10^6$ relabellings that reach a threshold, about 100 of them at $10^{-4}$ and one at $10^{-6}$, so a comparison at a smaller level needs $10^8$ relabellings per sample or more. Below about $10^{-13}$ the p-value of the quadratic law is the rounding of its inversion ([Section 3](#three-laws-for-the-shape)). A p-value from a law is read with its row of the table in mind; a decision at a level that the permutation test can reach is confirmed with a number of relabellings in `energynd2s`.
2. **The power of the test depends on the feature weights.** The distance weighs each feature by its spread, so `scale` decides which alternatives the test sees, and no scale is best against every alternative. In the test suite, on three pairs of samples of 400 points whose first feature carries a hundred times the spread of the second, a shift of 0.5 in the second feature leaves the median p-value above 0.05 without `scale`, and `scale=[0.01, 1]` gives the smallest p-value in every pair. The Kolmogorov–Smirnov test ranks every coordinate on its own and needs no scale; the [README](../README.md#kolmogorovsmirnov-test-or-energy-test) compares the two tests on this design.
3. **The device computes in float32.** `energynd2s_jax`, `energy_null_jax` and `energy_distance_jax` keep the dtype of a floating input and take jax's default float otherwise; without the 64-bit mode of jax a float64 input becomes float32, with it float64 stays float64. Each squared distance is the sum of the squared differences of the coordinates, and every sum is rounded in the working dtype; the matrix products of the masks with the distance matrix run at the full precision of the dtype. On three pairs of samples the statistic agreed with the numpy one to $1 \times 10^{-4}$ relative, at 1,000 and 4,000 points per sample. `energynd2s_jax` takes an integer `seed` and draws its relabellings with `jax.random`, where `energynd2s` takes `rng` as `numpy.random.default_rng` does; the p-values of the two are those of different relabellings. The device gives the closed-form null in the same float32: the device sums the centered matrix and the host forms the mean, the standard deviation and the p-value in float64, through the same `_assemble_energy_null` as the numpy path; under the quadratic law the skewness comes from the eigenvalues, and under the three-moment law the device computes the trace of the cube of the centered matrix as numpy does, from one product of the matrix with itself. With `batch_size` the quadratic law is refused, because it needs the whole matrix, and the three-moment law builds every slab of the matrix once more per slab, for the products of two slabs that the trace of its cube needs, on the device as on the CPU. The chunked mode takes no `batch_size`, since it builds no pooled distance matrix. The device takes `r_tol` with the default 0 and compares exactly: in float32 a tie lies within $1.4 \times 10^{-5}$ to $2.5 \times 10^{-5}$ of the mean pooled distance by the version of XLA, and the nearest statistic that is not a tie, on a continuous sample, at $10^{-7}$, so a tolerance wide enough for the ties takes in statistics that are not ties there ([energy_usage.md](energy_usage.md#ties-rtol)).
4. **The quadratic law is slow on a spectrum of one or two terms.** The inversion integrates the characteristic function period by period, and the period shortens as the statistic moves away from its mean. Real samples give spectra of thousands of terms, whose inversion takes less than a second; their time lies in the eigendecomposition. The times on spectra of one and two terms are in [performance.md](performance.md#the-quadratic-law-on-a-spectrum-of-few-terms).
5. **The measurements are narrower than the claims they support.** The laws are calibrated on the ten pooled samples of the table and on none other. The power that `scale` decides is measured on one design, that of limit 2. The exactness of the two-tailed p-value is a property of the ranks ([Section 2](#the-two-p-values-and-the-two-tailed-p-value)); its size under the null is held by one test of 200 pairs of samples, which bounds the number of rejections at the level 0.05 to at most 22 against the expected 8.

## 5. References

- Baringhaus, L. & Franz, C. (2004). On a new multivariate two-sample test. *Journal of Multivariate Analysis* 88, 190–206.
- Gregory, G. W. (1977). Large sample theory for U-statistics and tests of fit. *The Annals of Statistics* 5, 110–123.
- Hoeffding, W. (1948). A class of statistics with asymptotically normal distribution. *Annals of Mathematical Statistics* 19, 293–325.
- Imhof, J. P. (1961). Computing the distribution of quadratic forms in normal variables. *Biometrika* 48, 419–426.
- Phipson, B. & Smyth, G. K. (2010). Permutation P-values should never be zero: calculating exact P-values when permutations are randomly drawn. *Statistical Applications in Genetics and Molecular Biology* 9, Article 39.
- Sejdinovic, D., Sriperumbudur, B., Gretton, A. & Fukumizu, K. (2013). Equivalence of distance-based and RKHS-based statistics in hypothesis testing. *The Annals of Statistics* 41, 2277–2304.
- Székely, G. J. & Bakirov, N. K. (2003). Extremal probabilities for Gaussian quadratic forms. *Probability Theory and Related Fields* 126, 184–202.
- Székely, G. J. & Rizzo, M. L. (2013). Energy statistics: a class of statistics based on distances. *Journal of Statistical Planning and Inference* 143, 1249–1272.
