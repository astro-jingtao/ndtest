# The Kolmogorov–Smirnov test in several dimensions

ndtest compares two samples of points in any number of dimensions with the Kolmogorov–Smirnov statistic. This document states the definition of the statistic, what it detects, the two kinds of p-value and how the backends compute. The usage is in the [README](../README.md). The other test of the package, which measures a distribution by its distances instead of its distribution functions, is described in [energy_theory.md](energy_theory.md).

## 1. The statistic

In one dimension the Kolmogorov–Smirnov statistic is the largest difference between the two empirical distribution functions. In $d$ dimensions the points have no single order, so the comparison runs over the $2^d$ orthants that a data point cuts out. At a point $x_i$ of the first sample the $d$ coordinate planes through $x_i$ split the space, and in every orthant $R$ the fraction of each sample inside $R$ is compared. With $n_1$ and $n_2$ the sizes of the samples and $c_k(R)$ the number of points of sample $k$ inside $R$, the difference of the fractions in $R$ is

$$
x = \frac{c_1(R)}{n_1} - \frac{c_2(R)}{n_2}.
$$

Each orthant contributes its larger term, and

$$
D_1 = \max_{x_i \in \text{sample 1}} \max_{R} \left( \text{the larger term of } R \right), \qquad D = \frac{D_1 + D_2}{2},
$$

where $D_2$ takes the points of the second sample as origins, with the two samples exchanged. The test is due to Fasano & Franceschini (1987), a variant of an earlier idea of Peacock (1983); the average of the two directions is the form of Numerical Recipes (Press et al. 2007, section 14.8).

Three details of the terms matter for ties and for the exact comparison of relabellings.

- Every orthant is bounded by the coordinate planes through $x_i$, with its lower half-lines closed and its upper half-lines open. A point therefore lies inside the orthant $\{x : x \le x_i\}$ when its coordinate equals the origin's, and an origin sees the points that share a coordinate with it.
- The origin lies in exactly one of its orthants. There the two terms are $x$, the origin counted, and $-x + 1/n_1$, the origin left out. In every other orthant they are $x + 1/n_1$ and $-x$: the positive term counts one point of the first sample more than the orthant holds. The orthants of a point of the second sample have the same terms with the two samples exchanged.
- $D$ is a whole number over $2 n_1 n_2$. Every term is $(c_1 n_2 - c_2 n_1)/(n_1 n_2)$ with or without an added $1/n_1$, so the statistic is compared across relabellings as that whole number, and a tie counts as a tie.

In one dimension, where the two orthants are the half-lines through the origin, these terms give the one-dimensional Kolmogorov–Smirnov statistic: for samples without ties it is the statistic that `scipy.stats.ks_2samp` returns.

The $1/n_1$ makes the statistic differ from the largest absolute difference between the fractions, $|x|$, over the origins and their orthants: the statistic of a direction lies between that largest absolute difference and its value plus $1/n_k$, where $k$ is the sample of the origins. Two identical samples of $n$ points give $1/n$, where the largest absolute difference is 0. On 200 pairs of samples of 1,000 standard normal points in the plane, $D$ is above the largest absolute difference in 187 pairs: by $1/(2n)$ in 175 of them and by $1/n$ in 12; the excess is 0.9% of the statistic in the median pair.

The coordinates enter only through their ranks along each axis, and a transformation of a coordinate that is strictly increasing leaves the statistic unchanged, ties included. A rescaling of a coordinate therefore changes nothing, and the test has no `scale` argument; the energy test does. A strictly decreasing transformation leaves the statistic unchanged when no two points of the pooled sample share the coordinate. With ties it can change it: an orthant is closed below the origin and open above it, so the points that share a coordinate with an origin lie on the origin's side, and a decreasing transformation moves them to the other side.

## 2. What the statistic detects

The statistic is a difference of distribution functions. An alternative is easy to see when it moves a distribution function by a large amount, and hard otherwise. The table measures this on two samples of 1,000 points in the plane. The first sample has $x$ standard normal and $y = x + \varepsilon$ with $\varepsilon$ standard normal; the second sample changes one thing: the scatter of $\varepsilon$ or the location of $y$. Each rejection rate is the fraction of pairs of samples with a p-value at most 0.05 from 199 relabellings: 200 pairs for the four alternatives and 500 for the null row, with a standard error of 3 points at most.

| Second sample | Largest shift of a marginal distribution function | Kolmogorov–Smirnov rejection rate |
|---|---|---|
| same as the first | 0 | 0.05 |
| scatter of $y$ given $x$ wider by 20% | 0.044 | 0.22 |
| scatter of $y$ given $x$ wider by 50% | 0.097 | 0.93 |
| $y$ shifted by 0.1 | 0.028 | 0.22 |
| $y$ shifted by 0.3 | 0.084 | 1.00 |

A conditional scatter 20% wider moves the marginal distribution function of $y$ by less than a location shift of 0.3 does, and is seen about as rarely as a shift of 0.1. The rejection rate follows the shift of the distribution function, not the size of the change in the conditional distribution. The energy test on the same samples is compared with these numbers in the [README](../README.md#kolmogorovsmirnov-test-or-energy-test).

## 3. The p-values

### The analytic approximation in two dimensions

The distribution of $D$ under the null hypothesis is unknown. With `nboot=None` `ks2d2s` uses the approximation of Press et al. (2007). With $n_e = \sqrt{n_1 n_2 / (n_1 + n_2)}$ and $r_k$ the correlation coefficient of the two coordinates in sample $k$,

$$
p = Q\left( \frac{D \, n_e}{1 + \rho \, (0.25 - 0.75 / n_e)} \right), \qquad \rho = \sqrt{1 - \tfrac{1}{2} (r_1^2 + r_2^2)},
$$

where $Q$ is the survival function of the limiting distribution of the one-dimensional Kolmogorov–Smirnov statistic. The factor with $\rho$ corrects for the linear correlation of the coordinates.

The approximation holds at the usual levels and loses accuracy above them. On 1,000 pairs of samples of 1,000 points each, drawn from one distribution, it gives these rejection rates:

| Distribution of a pair | Median p-value | Rejection rate at 0.05 | Rejection rate at 0.2 |
|---|---|---|---|
| independent standard normal coordinates | 0.25 | 0.070 | 0.40 |
| a ridge: $\log_{10} y = 1.3 \log_{10} x + 0.1 + 0.2 \varepsilon$, $x$ uniform in $[0.1, 10]$ | 0.29 | 0.066 | 0.34 |
| the same ridge with a scatter of 0.02 | 0.47 | 0.059 | 0.21 |

At level 0.05 the approximation rejects in 6% to 7% of the null pairs, at a standard error of 0.8 points. At level 0.2 it rejects in 21% to 40% of them. A p-value above about 0.1 from the approximation shows that the samples are not significantly different and little more.

### The permutation p-value in any number of dimensions

With `nboot=N` (named `permutations` in the other functions) the p-value comes from $N$ random relabellings of the pooled sample: each relabelling splits the pooled points again into two samples of the sizes $n_1$ and $n_2$, and

$$
p = \frac{1 + \#\{\pi : D_\pi \ge D\}}{1 + N}.
$$

Under the null hypothesis the two samples come from one distribution, the pooled sample is exchangeable, and $\Pr(p \le \alpha)$ is at most $\alpha$ at every sample size (Phipson & Smyth 2010 for the $+1$ in the numerator and the denominator). Three consequences follow.

- The p-value is exact: over 1,000 pairs of samples of 1,000 points drawn from one distribution, the independent normal and the ridge pairs of the table above, the fraction with $p \le 0.05$ is 0.044 and 0.054.
- The smallest p-value is $1/(1 + N)$: 0.005 at `N = 199`. A smaller p-value needs more relabellings.
- The p-value is a multiple of $1/(1 + N)$ and never 0. The relabellings are compared with the observed statistic as whole numbers, so a relabelling whose statistic equals the observed one counts.

## 4. How the backends compute

**The Fortran kernel, two dimensions.** `ks2d2s` and `kstest` sort both samples by $x$, rank the $y$ coordinates over the pooled sample, and sweep the points in the order of $x$: the quadrant counts of an origin are the sums of the numbers of points so far in the two halves of the $y$ ranks, which two Fenwick trees keep up to date. One evaluation takes $(n_1 + n_2) \log(n_1 + n_2)$ steps: 1.6 ms at 10,000 points per sample. For a permutation p-value the pooled sample is sorted and ranked once, and a relabelling only splits it: 0.21 ms per relabelling at 1,000 points per sample and 2.1 ms at 10,000.

**Matrix products, other dimensions.** `kstest` outside two dimensions and `kstest_jax` compare every pair of pooled points once, along every coordinate, and keep the comparisons as 0/1 matrices: one for each coordinate and one for each product of coordinates that an orthant needs. The orthant counts of every split, the observed one and every relabelling, are then matrix products of these matrices with the labels of the splits. The time is quadratic in the size of the pooled sample and linear in the number of relabellings, where the kernel's is linearithmic and linear.

The counts are whole numbers. The 0/1 matrices are float32 and their products with the labels hold counts below $2^{24}$ exactly; the terms of the statistic are formed in int64 (`kstest`) or in int32 (`kstest_jax`, exact while $n_1 n_2 < 2^{31}$). Both backends therefore return the same statistic and the same p-value for the same `rng`, and the relabellings are drawn on the host from `numpy.random.default_rng(rng)` in both.

## 5. References

- Fasano, G. & Franceschini, A. (1987). A multidimensional version of the Kolmogorov–Smirnov test. *Monthly Notices of the Royal Astronomical Society* 225, 155–170.
- Peacock, J. A. (1983). Two-dimensional goodness-of-fit testing in astronomy. *Monthly Notices of the Royal Astronomical Society* 202, 615–627.
- Phipson, B. & Smyth, G. K. (2010). Permutation P-values should never be zero: calculating exact P-values when permutations are randomly drawn. *Statistical Applications in Genetics and Molecular Biology* 9, Article 39.
- Press, W. H., Teukolsky, S. A., Vetterling, W. T. & Flannery, B. P. (2007). *Numerical Recipes: The Art of Scientific Computing*, 3rd edition, section 14.8. Cambridge University Press.
