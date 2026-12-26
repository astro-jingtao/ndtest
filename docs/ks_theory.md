# The Kolmogorov–Smirnov test in several dimensions

ndtest compares two samples of points in any number of dimensions with the Kolmogorov–Smirnov statistic. This document states the definition of the statistic, what it detects, the two kinds of p-value and the algorithms behind the backends. The usage is in [ks_usage.md](ks_usage.md) and the [README](../README.md); timings, route crossovers and memory behaviour are in [performance.md](performance.md). The other test of the package, which measures a distribution by its distances instead of its distribution functions, is described in [energy_theory.md](energy_theory.md).

## 1. The statistic

In one dimension the Kolmogorov–Smirnov statistic is the largest difference between the two empirical distribution functions. In $d$ dimensions the points have no single order, so the comparison runs over the $2^d$ orthants that a data point cuts out. At a point $x_i$ of the first sample the $d$ coordinate planes through $x_i$ split the space, and in every orthant $R$ the fraction of each sample inside $R$ is compared. With $n_1$ and $n_2$ the sizes of the samples and $c_k(R)$ the number of points of sample $k$ inside $R$,

$$
D_1 = \max_{x_i \in \text{sample 1}} \max_{R} \left| \frac{c_1(R)}{n_1} - \frac{c_2(R)}{n_2} \right|, \qquad D = \frac{D_1 + D_2}{2},
$$

where $D_2$ takes the points of the second sample as origins, with the two samples exchanged. The test is due to Fasano & Franceschini (1987), a variant of an earlier idea of Peacock (1983); the average of the two directions is the form of Numerical Recipes (Press et al. 2007, section 14.8).

The statistic is the largest absolute difference between two empirical measures over a class of sets. Writing $F_k$ for the empirical measure of sample $k$, a direction is $\sup_{R \in \mathcal{R}} |F_1(R) - F_2(R)|$ over the class $\mathcal{R}$ of the $2^d$ orthants around each point of one sample, and the test averages the two classes, one per sample as origins. Every point of both samples is counted where it lies. Two consequences follow.

- Two identical samples give $D = 0$: the two empirical measures agree on every set of the classes.
- $D$ is a whole number over $2 n_1 n_2$. Every term is $|c_1 n_2 - c_2 n_1| / (n_1 n_2)$, so the statistic is compared across relabellings as that whole number, and a tie counts as a tie.

An example in the plane. The first sample holds $(-1, -1)$ twice and $(0, 0)$ twice; the second holds $(-1, -1)$ twice, $(-1, 1)$ and $(1, -1)$. At the origin $(-1, -1)$ of the first sample the four quadrants hold these fractions of the two samples:

| Quadrant | First sample | Second sample | Difference |
|---|---|---|---|
| $x \le -1, y \le -1$ | 2/4 | 2/4 | 0 |
| $x \le -1, y > -1$ | 0 | 1/4 | 1/4 |
| $x > -1, y \le -1$ | 0 | 1/4 | 1/4 |
| $x > -1, y > -1$ | 2/4 | 0 | 1/2 |

The origin lies in the first quadrant and is counted there. The largest absolute difference at this origin is $1/2$; the other origins give at most $1/2$, so $D_1 = D_2 = 1/2$ and $D = 1/2$.

Every orthant is bounded by the coordinate planes through $x_i$, with its lower half-lines closed and its upper half-lines open. A point therefore lies inside the orthant $\{x : x \le x_i\}$ when its coordinate equals the origin's: an origin is counted in its own orthant, and it sees the points that share a coordinate with it.

The coordinates enter only through their ranks along each axis, and a transformation of a coordinate that is strictly increasing leaves the statistic unchanged, ties included. A rescaling of a coordinate therefore changes nothing, and the test has no `scale` argument; the energy test does. A strictly decreasing transformation moves every point to the other side of the anchors that share that coordinate with it, and every origin into the opposite orthant, so the statistic can change. Take the first sample $(0, 2)$, $(4, 4)$, $(3, 0)$ and the second $(5, 5)$, $(1, 1)$, $(2, 3)$. The origin $(1, 1)$ of the second sample lies below and left of its two partners and of every point of the first sample; above and to the right of it the first sample has all three of its points and the second two, a difference of $1/3$, the largest anywhere, so $D = 1/3$. With both coordinates replaced by their negatives, the two partners lie in the orthant of the origin, together with one point of the first sample: 1 against $1/3$, and $D = 1/2$.

In one dimension both orthants of an origin give the same absolute difference, so a direction is the largest absolute difference of the two empirical distribution functions over the points of one sample. The larger of the two directions is the one-dimensional Kolmogorov–Smirnov statistic, the one that `scipy.stats.ks_2samp` returns, ties included; $D$ is at most that. The two share their null limit as the samples grow: scaled by $\sqrt{n_1 n_2 / (n_1 + n_2)}$ the process $F_1 - F_2$ converges to a Brownian bridge, the points of each sample grow dense in the unit interval, and the bridge is continuous, so the supremum of its absolute value over the points of either sample converges to the supremum over the interval, and the average of the two restricted suprema has the limit of the full one. $D$ therefore tends to the Kolmogorov distribution, the same limit as the classic statistic, from below: in scaled units the gap between the two statistics shrinks as $n^{-1/2}$.

### The conventions and their alternatives

Three conventions enter the statistic. This package keeps the first two choices below so that two identical samples always give $D = 0$ on a disjoint partition of $\mathbb{R}^d$, and keeps the third so that the two-dimensional analytic approximation of Section 3 remains calibrated.

- **The term is the absolute difference of two fractions of one orthant**, every point counted where it lies, giving $D = 0$ for two identical samples. The alternative (re-assigning the origin to maximize the difference, as in Press et al. 2007's listing) compares a fraction that holds a point outside the orthant with one that holds none, so it is not the difference of two empirical measures of one set: two identical samples give $1/n$ instead of 0, and in one dimension with tied values it lies above the statistic of `scipy.stats.ks_2samp` in 177 of 200 pairs of samples.
- **An orthant is closed below and open above** ($\le$ and $>$ along each coordinate). The $2^d$ orthants partition $\mathbb{R}^d$ disjointly, so every point is counted once and inclusion–exclusion recovers all $2^d$ orthants from one pass over the $2^d - 1$ lower corners; two identical samples give $D = 0$. Its cost is the one shown above: a strictly decreasing transformation of a coordinate can change the statistic by at most $1/n_k$. Symmetric alternatives exist: taking all $4^d$ mixed closed/open orthants ($\le, <, \ge, >$ per axis), all $2^d$ closed orthants ($\le, \ge$), or all $2^d$ open orthants ($<, >$). All three are invariant under decreasing coordinate transformations (ties included) and give $D = 0$ for identical samples, with distinct trade-offs shown in the table below.
- **The two directions are averaged**, $D = (D_1 + D_2) / 2$, the definition of Fasano & Franceschini (1987) and Press et al. (2007) for which the analytic approximation of Section 3 is calibrated. The alternative is the maximum over the points of both samples, $\max(D_1, D_2)$ (Peacock 1983). With half-open orthants, the maximum equals `scipy.stats.ks_2samp` in one dimension whereas the average lies below it (in 1,994 of 2,000 normal pairs 0.3 apart, by 3.9 percent at the median and 19 percent at most), while the maximum does not increase power in two dimensions (under a shift of 0.1 on 200 pairs of 1,000 points, the average rejected 0.255 and the maximum 0.240) and breaks the calibration of the analytic approximation (0.112 against 0.094 on 500 null pairs of Section 2, and 0.090 against 0.047 on 300 null pairs of 60 + 60 standard normal points).

The table compares the designs against four properties: compute scaling in the dimension $d$, invariance under a strictly decreasing transformation of any coordinate (ties included), $D = 0$ on identical samples, and exact equality with `scipy.stats.ks_2samp` in one dimension (continuous and tied, verified on 1,000 random pairs each).

| Design (orthants, direction rule) | Matmul / kernel scaling in $d$ | Decreasing-transform invariant | Identical samples $D = 0$ | 1-D equals scipy | Analytic approx. (2-D) / notes |
|---|---|---|---|---|---|
| Half-open ($\le, >$), average (**current**) | $2^d - 1$ / $1$ pass | No | Yes | No ($\le$ scipy) | Calibrated; disjoint partition of $\mathbb{R}^d$ |
| Half-open ($\le, >$), max (Peacock) | $2^d - 1$ / $1$ pass | No ($d \ge 2$) | Yes | Yes | Over-rejects (0.090 vs 0.047 at 60 + 60) |
| Origin re-assigned (NR3 listing), average | $2^d - 1$ / $1$ pass | Continuous only | No ($1/n$) | Continuous only | Not a difference of measures on one set |
| All-closed ($\le, \ge$), average | $2^d$ / $2^{d-1}$ passes | Yes | Yes | Yes | Calibrated (0.050 vs 0.047 at 60 + 60); orthants overlap on hyperplanes |
| All-closed ($\le, \ge$), max | $2^d$ / $2^{d-1}$ passes | Yes | Yes | Yes | Over-rejects (0.093 vs 0.047 at 60 + 60); orthants overlap on hyperplanes |
| All-open ($<, >$), average or max | $2^d$ / $2^{d-1}$ passes | Yes | Yes | Yes | Degenerates to $D = 0$ when a coordinate is constant across both samples |
| All mixed ($\le, <, \ge, >$), max | $4^d$ / $4^d$ | Yes | Yes | Yes | Over-rejects (0.110 vs 0.047); $2^d\times$ more orthants than current |

Two $2^d$-orthant families — all-closed ($\le, \ge$) and all-open ($<, >$) — satisfy all four properties simultaneously, even under averaging. In one dimension, if $F_1(x^*) - F_2(x^*) = D_{\mathrm{KS}} > 0$ at $x^* \in \text{sample 1}$, then the smallest point $y^* \in \text{sample 2}$ with $y^* > x^*$ (which must exist, since otherwise $F_2(x^*) = 1$) gives $|F_1([y^*, \infty)) - F_2([y^*, \infty))| = |F_1(y^{*-}) - F_2(y^{*-})| = D_{\mathrm{KS}}$, so $D_1 = D_2 = D_{\mathrm{KS}}$ identically (and symmetrically for all-open). Both carry trade-offs compared with the current half-open partition: because $\le$ and $\ge$ overlap on coordinate hyperplanes (and $<$ and $>$ omit them), inclusion–exclusion from one lower-corner pass no longer yields all orthants, so sub-quadratic kernels need $2^{d-1}$ sweep/divide-and-conquer passes (2 in 2-D, 4 in 3-D) instead of 1; furthermore, all-open orthants drop all points sharing a coordinate with the origin and collapse to $D = 0$ whenever all points lie on one hyperplane (for instance a constant feature in $d \ge 2$), whereas all-closed orthants double-count points on the origin's hyperplanes (including the origin itself in all $2^d$ orthants). This package retains half-open orthants with averaging and does not implement the alternatives.

## 2. What the statistic detects

The statistic is a difference of distribution functions. An alternative is easy to see when it moves a distribution function by a large amount, and hard otherwise. The table measures this on two samples of 1,000 points in the plane. The first sample has $x$ standard normal and $y = x + \varepsilon$ with $\varepsilon$ standard normal; the second sample changes one thing: the scatter of $\varepsilon$ or the location of $y$. Each rejection rate is the fraction of pairs of samples with a p-value at most 0.05 from 199 relabellings: 200 pairs for the four alternatives and 500 for the null row, with a standard error of 3 points at most.

| Second sample | Largest shift of a marginal distribution function | Kolmogorov–Smirnov rejection rate |
|---|---|---|
| same as the first | 0 | 0.050 |
| scatter of $y$ given $x$ wider by 20% | 0.044 | 0.170 |
| scatter of $y$ given $x$ wider by 50% | 0.097 | 0.965 |
| $y$ shifted by 0.1 | 0.028 | 0.265 |
| $y$ shifted by 0.3 | 0.084 | 1.000 |

The rejection rate grows with the shift of the distribution function in three of the four comparisons, and the two smaller changes break the order: a conditional scatter 20% wider moves the marginal distribution function of $y$ more than a shift of 0.1 does and is rejected less often, 0.170 against 0.265, a difference of about two standard errors. The statistic counts the two samples in the regions that the points cut out. A location shift carries the points of the second sample across many of these regions in the same direction; a wider conditional scatter carries them in opposite directions on the two sides of the ridge, and the largest difference between the fractions grows more slowly. The energy test on the same samples is compared with these numbers in the [README](../README.md#kolmogorovsmirnov-test-or-energy-test).

## 3. The p-values

### The analytic approximation in two dimensions

The distribution of $D$ under the null hypothesis is unknown beyond its limits. With `permutations=None` `ksnd2s` in two dimensions uses the approximation of Press et al. (2007) and in one dimension the distribution of the classic statistic at the effective sample size (next subsections); by default, `permutations=200`, the p-value comes from relabellings as in every other case. With $n_e = \sqrt{n_1 n_2 / (n_1 + n_2)}$ and $r_k$ the correlation coefficient of the two coordinates in sample $k$,

$$
p = Q\left( \frac{D \, n_e}{1 + \rho \, (0.25 - 0.75 / n_e)} \right), \qquad \rho = \sqrt{1 - \tfrac{1}{2} (r_1^2 + r_2^2)},
$$

where $Q$ is the survival function of the limiting distribution of the one-dimensional Kolmogorov–Smirnov statistic. The factor with $\rho$ corrects for the linear correlation of the coordinates.

The approximation holds at the usual levels and loses accuracy above them. On 1,000 pairs of samples of 1,000 points each, drawn from one distribution, it gives these rejection rates:

| Distribution of a pair | Median p-value | Rejection rate at 0.05 | Rejection rate at 0.2 |
|---|---|---|---|
| independent standard normal coordinates | 0.26 | 0.065 | 0.38 |
| a ridge: $\log_{10} y = 1.3 \log_{10} x + 0.1 + 0.2 \varepsilon$, $x$ uniform in $[0.1, 10]$ | 0.30 | 0.061 | 0.32 |
| the same ridge with a scatter of 0.02 | 0.48 | 0.057 | 0.20 |

At level 0.05 the approximation rejects in 5.7% to 6.5% of the null pairs, at a standard error of 0.8 points. At level 0.2 it rejects in 20% to 38% of them. A p-value above about 0.1 from the approximation shows that the samples are not significantly different and little more.

### The analytic p-value in one dimension

With `permutations=None` `ksnd2s` and `ksnd2s_jax` in one dimension return the survival function, at $D$, of the classic two-sided Kolmogorov–Smirnov statistic of a sample of $n_e = \mathrm{round}(n_1 n_2 / (n_1 + n_2))$ points, the effective sample size: the distribution `scipy.stats.kstwo`, the one `scipy.stats.ks_2samp(method='asymp')` evaluates for the classic statistic. Two facts from section 1 fix the choice. Scaled by $\sqrt{n_1 n_2 / (n_1 + n_2)}$ the process $F_1 - F_2$ converges to a Brownian bridge and $D$, the average of the two restricted suprema, has the limit of the full supremum, so the survival function of the Kolmogorov distribution at $\sqrt{n_1 n_2 / (n_1 + n_2)} \, D$ is the asymptotic p-value of $D$. At finite sizes $D$ lies below the classic statistic $D_{\mathrm{KS}}$, by a gap that shrinks as $n^{-1/2}$ in scaled units, so the asymptotic p-value rejects less than it should. The finite-sample distribution of the classic statistic lies below its own limit by a gap of the same order, its 95% quantile in scaled units being 1.332 at $n_e = 25$, 1.340 at 50 and 1.346 at 100 against 1.358 for the limit, and the two gaps partly cancel.

The exact null of $D$ has no closed form, so the two p-values are measured against it: at each size $10^6$ random relabellings of one pooled sample of distinct points, the statistic depending on the ordering only, give the null (standard error 0.02 points at 0.05), and the exact p-value of a draw is the fraction of the relabellings whose statistic is at least its own. The level of a p-value at a nominal level is the fraction of null draws whose p-value is at most the nominal one; the error is the absolute difference between a p-value and the exact p-value of its draw, averaged over the draws of the upper tail $p \le 0.2$ or taken at its largest there:

| $n_1 + n_2$ | $n_e$ | p-value | 0.10 | 0.05 | 0.025 | 0.01 | mean error, $p \le 0.2$ | largest error, $p \le 0.2$ |
|---|---|---|---|---|---|---|---|---|
| 50 + 50 | 25 | exact test | 0.068 | 0.039 | 0.022 | 0.006 | — | — |
| 50 + 50 | 25 | Kolmogorov limit | 0.068 | 0.022 | 0.012 | 0.006 | 0.028 | 0.091 |
| 50 + 50 | 25 | $n_e$ points | 0.068 | 0.039 | 0.022 | 0.006 | 0.008 | 0.058 |
| 100 + 100 | 50 | exact test | 0.079 | 0.037 | 0.024 | 0.010 | — | — |
| 100 + 100 | 50 | Kolmogorov limit | 0.079 | 0.037 | 0.016 | 0.006 | 0.016 | 0.056 |
| 100 + 100 | 50 | $n_e$ points | 0.079 | 0.037 | 0.016 | 0.006 | 0.005 | 0.035 |
| 200 + 200 | 100 | exact test | 0.088 | 0.040 | 0.022 | 0.009 | — | — |
| 200 + 200 | 100 | Kolmogorov limit | 0.088 | 0.040 | 0.016 | 0.006 | 0.012 | 0.042 |
| 200 + 200 | 100 | $n_e$ points | 0.088 | 0.040 | 0.022 | 0.009 | 0.004 | 0.028 |
| 500 + 500 | 250 | exact test | 0.095 | 0.049 | 0.024 | 0.009 | — | — |
| 500 + 500 | 250 | Kolmogorov limit | 0.081 | 0.041 | 0.020 | 0.009 | 0.008 | 0.028 |
| 500 + 500 | 250 | $n_e$ points | 0.095 | 0.041 | 0.024 | 0.009 | 0.003 | 0.019 |
| 1,000 + 1,000 | 500 | exact test | 0.097 | 0.049 | 0.022 | 0.010 | — | — |
| 1,000 + 1,000 | 500 | Kolmogorov limit | 0.087 | 0.043 | 0.022 | 0.008 | 0.006 | 0.020 |
| 1,000 + 1,000 | 500 | $n_e$ points | 0.097 | 0.049 | 0.022 | 0.010 | 0.002 | 0.013 |
| 50 + 200 | 40 | exact test | 0.096 | 0.049 | 0.024 | 0.010 | — | — |
| 50 + 200 | 40 | Kolmogorov limit | 0.069 | 0.034 | 0.016 | 0.006 | 0.034 | 0.059 |
| 50 + 200 | 40 | $n_e$ points | 0.081 | 0.038 | 0.019 | 0.008 | 0.018 | 0.033 |
| 100 + 300 | 75 | exact test | 0.094 | 0.044 | 0.023 | 0.009 | — | — |
| 100 + 300 | 75 | Kolmogorov limit | 0.081 | 0.037 | 0.019 | 0.007 | 0.019 | 0.045 |
| 100 + 300 | 75 | $n_e$ points | 0.081 | 0.044 | 0.019 | 0.007 | 0.009 | 0.028 |

The p-value at the effective sample size is closer to the exact test than the limit at every size and every level of the table: its mean error on the tail is 1.9 to 3.5 times smaller, 0.002 to 0.018 against 0.006 to 0.034, and its largest error smaller too. It never rejects more than the exact test, and its level at 0.05 is the exact level at 50 + 50, 100 + 100, 200 + 200, 1,000 + 1,000 and 100 + 300 points and 0.8 to 1.1 points below it at 500 + 500 and 50 + 200. The limit rejects 1.5 to 1.7 points below the exact level at 0.05 at 50 + 50 and 50 + 200, and 16 to 47 percent below it at 0.025 at every size but 1,000 + 1,000. The exact test itself rejects below the nominal level at small sizes because the statistic is discrete: 3.9 percent at 0.05 and 50 + 50 points. The p-value is not exact on tied data and has no lower tail.

### The permutation p-value in any number of dimensions

With `permutations=N` the p-value comes from $N$ random relabellings of the pooled sample: each relabelling splits the pooled points again into two samples of the sizes $n_1$ and $n_2$, and

$$
p = \frac{1 + \#\{\pi : D_\pi \ge D\}}{1 + N}.
$$

Under the null hypothesis the two samples come from one distribution, the pooled sample is exchangeable, and $\Pr(p \le \alpha)$ is at most $\alpha$ at every sample size (Phipson & Smyth 2010 for the $+1$ in the numerator and the denominator). Three consequences follow.

- The p-value is exact: over 1,000 pairs of samples of 1,000 points drawn from one distribution, the independent normal and the ridge pairs of the table above, the fraction with $p \le 0.05$ is 0.044 and 0.055.
- The smallest p-value is $1/(1 + N)$: 0.005 at `N = 199`. A smaller p-value needs more relabellings.
- The p-value is a multiple of $1/(1 + N)$ and never 0. The relabellings are compared with the observed statistic as whole numbers, so a relabelling whose statistic equals the observed one counts.

### The two p-values and the two-tailed p-value

The statistic is 0 for two identical samples and positive for two random samples of one distribution, so an observed statistic below the relabelled ones is also evidence against the exchangeability: it says that the two samples are closer together than chance would produce. `ksnd2s` and `ksnd2s_jax` return the two one-sided p-values of the permutation null next to the statistic,

$$
p_{\text{upper}} = \frac{1 + c_{\ge}}{1 + P}, \qquad p_{\text{lower}} = \frac{1 + c_{\le}}{1 + P},
$$

with $c_{\ge}$ and $c_{\le}$ the numbers of relabellings with a statistic at least and at most the observed one. The smaller of the two names the side of the null on which the observed statistic lies: $p_{\text{lower}}$ toward the low end, which is what a sample drawn from a model fitted to the other sample produces, and $p_{\text{upper}}$ toward the high end. Whether the deviation is significant is read from it at the level of the caller. The two-tailed p-value is

$$
p = \min\bigl(1,\; 2 \min(p_{\text{upper}}, p_{\text{lower}})\bigr),
$$

and it is exact in the sense of the one-tailed one. With no tie the observed statistic takes each of the $1 + P$ ranks of the sorted statistics, its own and the relabelled ones, with the same probability, and the ranks with $p \le 2k/(1 + P)$ are exactly the $k$ lowest and the $k$ highest, $2k$ of them: the test rejects at each level it can attain with a probability equal to that level, and with a smaller probability at every other level. Its floor is $2/(1 + P)$, so 39 relabellings are the least that can reject at 0.05 (`permutation_resolution(alpha=0.05, two_tailed=True)`), against 19 one-tailed. Doubling the smaller count instead of the smaller p-value, $(1 + \min(2 \min(c_{\ge}, c_{\le}), P))/(1 + P)$, gives a p-value one step of $1/(1 + P)$ below this one and rejects at each attainable level with a probability one step above it: with 99 relabellings, 0.06 at the level 0.05 and 0.02 at 0.01, against 0.04 and 0 under the formula above. The analytic approximation of the two-dimensional p-value has no lower tail, so $p_{\text{lower}}$ is None with `permutations=None`. The two p-values are those of the energy test ([energy_theory.md](energy_theory.md#the-two-p-values-and-the-two-tailed-p-value)); they are distinct from the two-sidedness of the statistic of Section 1, which counts deviations of either sign and is judged by the upper tail.

## 4. How the backends compute

**The kernel, one dimension.** In one dimension the two orthants of an origin are the rays at most and above its coordinate, and they give the same absolute difference of the fractions; the ray at most the coordinate holds the whole tie group of the origin, so the term of an origin is $|c_1 n - h n_1| / (n_1 n_2)$ with $c_1$ the points of the first sample among the first $h$ points of the sorted pooled sample and $h$ the end of the tie group. The Fortran kernel of one dimension takes the pooled sample once in the order of its coordinate, as dense ranks, with the labels of every split in that order, and makes one pass over the labels of each split: the splits of a block cost the block alone, and the whole numbers are those of the matrix products.

**The Fortran kernel, two dimensions.** `ksnd2s` in two dimensions sorts both samples by $x$, ranks the $y$ coordinates over the pooled sample, and sweeps the points in the order of $x$: the quadrant counts of an origin are the sums of the numbers of points so far in the two halves of the $y$ ranks, which two Fenwick trees keep up to date. One evaluation takes $(n_1 + n_2) \log(n_1 + n_2)$ steps. For a permutation p-value the pooled sample is sorted and ranked once, and a relabelling only splits it.

**Matrix products, other dimensions.** `ksnd2s` outside one to four dimensions and `ksnd2s_jax` compare every pair of pooled points once, along every coordinate, and keep the comparisons as 0/1 matrices: one for each coordinate and one for each product of coordinates that an orthant needs. The orthant counts of every split, the observed one and every relabelling, are then matrix products of these matrices with the labels of the splits. The time is quadratic in the size of the pooled sample and linear in the number of relabellings, where the kernel's is sub-quadratic and linear.

The origins are walked in blocks: a block is a range of pooled points taken as origins together whose $2^d - 1$ indicator matrices are built into a fixed-size workspace, multiplied with the labels of every split, and reduced to the largest term of the block before the next block overwrites the buffers.

**The kernel, three dimensions.** The three-dimensional Fortran kernel ranks the three coordinates once and lays out the sweeps and the divide-and-conquer levels into a read-only plan shared across relabellings, so each relabelling changes only the point labels and costs one evaluation of the plan. A corner of an origin is a subset of dimensions, and its count is the number of points that lie at most the origin along each of them; the seven corners of three dimensions give the eight orthant counts by inclusion and exclusion. Three sweeps along a rank give the corners of one dimension and of two dimensions that share the dimension of the sweep, over Fenwick trees in a second rank. The corner of all three dimensions comes from a divide and conquer on the sweep along $x$: at every level the sweep is cut in blocks, and the points of the left half of a block are inserted for the queries of the right half, in the order of $y$ and over a Fenwick tree in $z$, so that every pair of an insertion and a query that follows it meets at exactly one level. One split takes $(n_1 + n_2) \log^2(n_1 + n_2)$ steps and returns the same whole numbers as the matrix products.

**The kernel, four dimensions.** Four sweeps along a rank give the corners of one and two dimensions. The four corners of three dimensions come each from a divide and conquer on the sweep of its first two dimensions, over a Fenwick tree in the third, and the corner of all four dimensions from a nested divide and conquer: at every level of the sweep along $x$ the events of the left half of a block are inserted for the queries of the right half, in the order of $y$, and at every level of that order the points of the left half of a block are inserted for the queries of the right half, over a Fenwick tree in $w$. One split takes $(n_1 + n_2) \log^3(n_1 + n_2)$ steps and returns the same whole numbers as the matrix products.

A linear Fortran kernel is implemented for one dimension, and sub-quadratic kernels for two dimensions ($n \log n$), three dimensions ($n \log^2 n$) and four dimensions ($n \log^3 n$); five or more dimensions use the matrix-product route. Automatic route selection (`method="auto"`), crossover sizes, block-budget tuning (`indicator_bytes`, `count_entries`, `max_block_rows`), timings and device memory are documented in [performance.md](performance.md), and the options in [ks_usage.md](ks_usage.md).

The counts are whole numbers. The 0/1 matrices are float32 and their products with the labels hold counts below $2^{24}$ exactly; the terms of the statistic are formed in int64 (`ksnd2s`) or in int32 (`ksnd2s_jax`, exact while $n_1 n_2 / \gcd(n_1, n_2) < 2^{31}$, which holds at every size for two samples of one size; the common factor of the sizes cancels in the comparison of the fractions, so it is divided out from $n_1 n_2 = 2^{31}$ on, and beyond the bound the numerators are int64 under jax's 64-bit mode). Both backends therefore return the same statistic and compare the relabellings with the observed one exactly. `ksnd2s` draws its relabellings on the host from `numpy.random.default_rng(rng)`; `ksnd2s_jax` takes an integer `seed` and draws them with `jax.random` as the ranks of the random keys that it gives to the pooled points of a relabelling, so the p-values of the two are those of different relabellings.

## 5. References

- Fasano, G. & Franceschini, A. (1987). A multidimensional version of the Kolmogorov–Smirnov test. *Monthly Notices of the Royal Astronomical Society* 225, 155–170.
- Peacock, J. A. (1983). Two-dimensional goodness-of-fit testing in astronomy. *Monthly Notices of the Royal Astronomical Society* 202, 615–627.
- Phipson, B. & Smyth, G. K. (2010). Permutation P-values should never be zero: calculating exact P-values when permutations are randomly drawn. *Statistical Applications in Genetics and Molecular Biology* 9, Article 39.
- Press, W. H., Teukolsky, S. A., Vetterling, W. T. & Flannery, B. P. (2007). *Numerical Recipes: The Art of Scientific Computing*, 3rd edition, section 14.8. Cambridge University Press.
