# The Kolmogorov–Smirnov test in several dimensions

ndtest compares two samples of points in any number of dimensions with the Kolmogorov–Smirnov statistic. This document states the definition of the statistic, what it detects, the two kinds of p-value and how the backends compute. The usage is in the [README](../README.md). The other test of the package, which measures a distribution by its distances instead of its distribution functions, is described in [energy_theory.md](energy_theory.md).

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

In one dimension both orthants of an origin give the same absolute difference, so a direction is the largest absolute difference of the two empirical distribution functions over the points of one sample. The larger of the two directions is the one-dimensional Kolmogorov–Smirnov statistic, the one that `scipy.stats.ks_2samp` returns, ties included; $D$ is at most that.

### The conventions and their alternatives

Three conventions enter the statistic, and each has an alternative.

- **The term is the absolute difference of two fractions of one orthant**, every point counted where it lies. The alternative lets the origin count with its own sample in every orthant where that enlarges the difference, and not at all where its absence enlarges it. Such a term compares a fraction that holds a point outside the orthant with one that holds none, so it is not the difference of two empirical measures of one set: two identical samples give $1/n$ instead of 0, and in one dimension with tied values it lies above the statistic of `scipy.stats.ks_2samp` in 177 of 200 pairs of samples.
- **An orthant is closed below and open above.** The convention reduces to one dimension as the Kolmogorov–Smirnov statistic is defined there: every term is $|F_1(x) - F_2(x)|$ with $F_k(x)$ the fraction of sample $k$ at most $x$, the quantity `scipy.stats.ks_2samp` evaluates, ties included. Its cost is the one shown above: a decreasing transformation of a coordinate can change the statistic. A family of sets that a decreasing transformation leaves unchanged takes, at every origin, the largest term over the sets whose sides are closed or open coordinate by coordinate: $4^d$ sets against $2^d$. In one dimension the larger direction of that statistic is the one of `scipy.stats.ks_2samp` as well. In the plane it differs from the present statistic: on 200 pairs of samples of 20 to 60 points, in 169 pairs without ties and in 77 with ties.
- **The two directions are averaged**, the definition of Fasano & Franceschini (1987) and Press et al. (2007), and the statistic that the analytic approximation of Section 3 is written for. The alternative is the maximum over the points of both samples, the definition of Peacock (1983). In one dimension the maximum is the statistic of `scipy.stats.ks_2samp` itself, where the average lies below it: in 1,994 of 2,000 pairs of samples of 20 to 200 points from two normal distributions 0.3 apart, by 3.9 percent at the median and 19 percent at most. The maximum does not detect more on the designs measured: with 199 relabellings and 1,000 points per sample in the plane, the two rejected 0.047 to 0.056 of the null pairs in each of four designs, and under a location shift of 0.1 the average rejected 0.255 of 200 pairs and the maximum 0.240. The approximation of Press et al. is written for the average: under the null hypothesis of the design of Section 2 it rejected 0.094 of 500 pairs with the average and 0.112 with the maximum, where the permutation p-value rejected 0.054.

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

The distribution of $D$ under the null hypothesis is unknown. With `permutations=None` `ks2d2s` uses the approximation of Press et al. (2007). With $n_e = \sqrt{n_1 n_2 / (n_1 + n_2)}$ and $r_k$ the correlation coefficient of the two coordinates in sample $k$,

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

### The permutation p-value in any number of dimensions

With `permutations=N` the p-value comes from $N$ random relabellings of the pooled sample: each relabelling splits the pooled points again into two samples of the sizes $n_1$ and $n_2$, and

$$
p = \frac{1 + \#\{\pi : D_\pi \ge D\}}{1 + N}.
$$

Under the null hypothesis the two samples come from one distribution, the pooled sample is exchangeable, and $\Pr(p \le \alpha)$ is at most $\alpha$ at every sample size (Phipson & Smyth 2010 for the $+1$ in the numerator and the denominator). Three consequences follow.

- The p-value is exact: over 1,000 pairs of samples of 1,000 points drawn from one distribution, the independent normal and the ridge pairs of the table above, the fraction with $p \le 0.05$ is 0.044 and 0.055.
- The smallest p-value is $1/(1 + N)$: 0.005 at `N = 199`. A smaller p-value needs more relabellings.
- The p-value is a multiple of $1/(1 + N)$ and never 0. The relabellings are compared with the observed statistic as whole numbers, so a relabelling whose statistic equals the observed one counts.

## 4. How the backends compute

**The Fortran kernel, two dimensions.** `ks2d2s` and `ksnd2s` sort both samples by $x$, rank the $y$ coordinates over the pooled sample, and sweep the points in the order of $x$: the quadrant counts of an origin are the sums of the numbers of points so far in the two halves of the $y$ ranks, which two Fenwick trees keep up to date. One evaluation takes $(n_1 + n_2) \log(n_1 + n_2)$ steps: 1.6 ms at 10,000 points per sample. For a permutation p-value the pooled sample is sorted and ranked once, and a relabelling only splits it: 0.25 ms per relabelling at 1,000 points per sample and 2.3 ms at 10,000.

**Matrix products, other dimensions.** `ksnd2s` outside two dimensions and `ksnd2s_jax` compare every pair of pooled points once, along every coordinate, and keep the comparisons as 0/1 matrices: one for each coordinate and one for each product of coordinates that an orthant needs. The orthant counts of every split, the observed one and every relabelling, are then matrix products of these matrices with the labels of the splits. The time is quadratic in the size of the pooled sample and linear in the number of relabellings, where the kernel's is linearithmic and linear.

The origins are walked in blocks. A block is a range of pooled points taken as origins together: its 0/1 matrices are built, multiplied with the labels of every split, and the largest term of the block is kept; the statistic is the largest term over the blocks. The size of a block follows from a fixed number of entries of its matrices, so a block holds few origins when the sample, the number of dimensions or the number of relabellings is large: the memory of a walk stays the same and a walk of more blocks takes longer.

**The kernel, three dimensions.** From 8,192 pooled points on, and at every size when `permutations=0`, `ksnd2s` takes the kernel by default (`method="auto"`); `method="kernel"` and `method="matmul"` select either route explicitly. Below 8,192 pooled points the matrix products are the faster route when relabellings are asked: they build the comparisons once for all the splits, and the kernel evaluates its plan once for each split. The two routes take the same time at about 6,000 pooled points with one job and at about 2,000 with four, and return the same whole numbers. The kernel ranks the three coordinates once and lays the order of the sweeps and of the levels of the divide and conquer out for every relabelling: the plan, which every job reads and none writes. A relabelling changes the labels of the points only, so it costs one evaluation of the plan: 54 ms build the plan at 10,000 points per sample and each split takes 10 ms more. A corner of an origin is a set of dimensions, and its count is the number of points that lie at most the origin along each of them; the seven corners of three dimensions give the eight orthant counts by inclusion and exclusion. Three sweeps along a rank give the corners of one dimension and of two dimensions that share the dimension of the sweep, over Fenwick trees in a second rank. The corner of the three dimensions comes from a divide and conquer on the sweep along $x$: at every level the sweep is cut in blocks, and the points of the left half of a block are inserted for the queries of the right half, in the order of $y$ and over a Fenwick tree in $z$, so that every pair of an insertion and a query that follows it meets at exactly one level. One split takes $(n_1 + n_2) \log^2(n_1 + n_2)$ steps: 10 ms at 10,000 points per sample, where the matrix products take 40 ms per split. The kernel returns the whole numbers of the matrix products. A fourth dimension would need the divide and conquer one level deeper for every pair of dimensions, and the matrix products stay the faster route there and in two dimensions, where the kernel above is linearithmic.

The counts are whole numbers. The 0/1 matrices are float32 and their products with the labels hold counts below $2^{24}$ exactly; the terms of the statistic are formed in int64 (`ksnd2s`) or in int32 (`ksnd2s_jax`, exact while $n_1 n_2 < 2^{31}$). Both backends therefore return the same statistic and compare the relabellings with the observed one exactly. `ksnd2s` draws its relabellings on the host from `numpy.random.default_rng(rng)`; `ksnd2s_jax` takes an integer `seed` and draws them with `jax.random` as the ranks of the random keys that it gives to the pooled points of a relabelling, so the p-values of the two are those of different relabellings.

## 5. References

- Fasano, G. & Franceschini, A. (1987). A multidimensional version of the Kolmogorov–Smirnov test. *Monthly Notices of the Royal Astronomical Society* 225, 155–170.
- Peacock, J. A. (1983). Two-dimensional goodness-of-fit testing in astronomy. *Monthly Notices of the Royal Astronomical Society* 202, 615–627.
- Phipson, B. & Smyth, G. K. (2010). Permutation P-values should never be zero: calculating exact P-values when permutations are randomly drawn. *Statistical Applications in Genetics and Molecular Biology* 9, Article 39.
- Press, W. H., Teukolsky, S. A., Vetterling, W. T. & Flannery, B. P. (2007). *Numerical Recipes: The Art of Scientific Computing*, 3rd edition, section 14.8. Cambridge University Press.
