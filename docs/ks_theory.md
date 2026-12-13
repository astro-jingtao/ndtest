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

**Matrix products, other dimensions.** `ksnd2s` outside two, three and four dimensions and `ksnd2s_jax` compare every pair of pooled points once, along every coordinate, and keep the comparisons as 0/1 matrices: one for each coordinate and one for each product of coordinates that an orthant needs. The orthant counts of every split, the observed one and every relabelling, are then matrix products of these matrices with the labels of the splits. The time is quadratic in the size of the pooled sample and linear in the number of relabellings, where the kernel's is sub-quadratic and linear.

The origins are walked in blocks. A block is a range of pooled points taken as origins together: its 0/1 matrices are built into a workspace of exactly $2^d - 1$ indicator buffers, multiplied with the labels of every split, and the largest term of the block is kept; the statistic is the largest term over the blocks. The size of a block follows from a fixed budget for its indicator matrices and orthant-count buffers (and, on a jax device, a 1,024-row cap by default), so a block holds few origins when the sample, the number of dimensions or the number of relabellings is large: the memory of a walk stays bounded and a walk of more blocks takes longer. Callers can override these limits with `block_bytes`, `count_entries` and `max_block_rows`.

**The kernel, three dimensions.** From 8,192 pooled points on, and at every size when `permutations=0`, `ksnd2s` takes the kernel by default (`method="auto"`); `method="kernel"` and `method="matmul"` select either route explicitly. Below 8,192 pooled points the matrix products are the faster route when relabellings are asked: they build the comparisons once for all the splits, and the kernel evaluates its plan once for each split. The two routes take the same time at about 6,000 pooled points with one job and at about 2,000 with four, and return the same whole numbers. The kernel ranks the three coordinates once and lays the order of the sweeps and of the levels of the divide and conquer out for every relabelling: the plan, which every job reads and none writes. A relabelling changes the labels of the points only, so it costs one evaluation of the plan: 54 ms build the plan at 10,000 points per sample and each split takes 10 ms more. A corner of an origin is a set of dimensions, and its count is the number of points that lie at most the origin along each of them; the seven corners of three dimensions give the eight orthant counts by inclusion and exclusion. Three sweeps along a rank give the corners of one dimension and of two dimensions that share the dimension of the sweep, over Fenwick trees in a second rank. The corner of the three dimensions comes from a divide and conquer on the sweep along $x$: at every level the sweep is cut in blocks, and the points of the left half of a block are inserted for the queries of the right half, in the order of $y$ and over a Fenwick tree in $z$, so that every pair of an insertion and a query that follows it meets at exactly one level. One split takes $(n_1 + n_2) \log^2(n_1 + n_2)$ steps: 10 ms at 10,000 points per sample, where the matrix products take 40 ms per split. The kernel returns the whole numbers of the matrix products.

**The kernel, four dimensions.** `ksnd2s` takes it in four dimensions under the same rules: from 8,192 pooled points on, and with `permutations=0` from 1,024 pooled points on; `method="kernel"` and `method="matmul"` select either route explicitly. Below the crossover the matrix products are faster: they build the comparisons once for all the splits, and the kernel evaluates its plan once for each split. Four sweeps along a rank give the corners of one and two dimensions. The four corners of three dimensions come each from a divide and conquer on the sweep of its first two dimensions, over a Fenwick tree in the third, and the corner of the four dimensions from a divide and conquer nested in one: at every level of the sweep along $x$ the events of the left half of a block are inserted for the queries of the right half, in the order of $y$, and at every level of that order the points of the left half of a block are inserted for the queries of the right half, over a Fenwick tree in $w$. One split takes $(n_1 + n_2) \log^3(n_1 + n_2)$ steps: 10.4 ms at 3,000 points per sample and 45 ms at 10,000, where the matrix products average 7.8 ms and 105 ms per split across 201 splits; building the plan takes 119 ms and 409 ms. The kernel returns the whole numbers of the matrix products.

Sub-quadratic Fortran kernels are implemented for two dimensions ($n \log n$), three dimensions ($n \log^2 n$) and four dimensions ($n \log^3 n$); one dimension and five or more dimensions use the matrix-product route.

### Where the routes take the same time and why `permutations=0` favours the kernel

Three scaling effects separate the two routes as the number of splits $S = 1 + P$ grows from $S = 1$ (`permutations=0`) to $S = 201$ (`permutations=200`).

1. **Fixed $O(2^d N^2)$ indicator construction in `matmul`.** Building the $2^d - 1$ comparison and product matrices costs $O(2^d N^2)$ work once per call, independent of $S$. At $S = 1$ that single split bears 100% of the build cost, which accounts for 81% to 92% of the entire `matmul` runtime across the sizes measured below; at $S = 201$ the same build is amortized over 201 splits.
2. **Level-2 versus Level-3 BLAS throughput in `matmul`.** Multiplying each $(r, N)$ indicator matrix by the $(N, S + 1)$ label matrix streams the same $r \times N$ indicator entries from memory regardless of $S$. At $S = 1$ (`both` has 2 columns) each loaded float32 performs only 2 multiply-adds and the product is memory-bandwidth bound; at $S = 201$ (`both` has 202 columns) each loaded float32 is reused across 202 columns inside Level-3 BLAS `SGEMM`. Scaling from 1 split to 201 splits raises the multiplication time by only about $10\times$ (roughly $20\times$ higher throughput per split), and total `matmul` time by only $2.2\times$ to $2.8\times$.
3. **Linear per-split cost in the kernel.** Inside `ksnd3eval` and `ksnd4eval`, the Fenwick trees hold scalar counts for one labelling at a time, so each split re-walks the $O(N \log^{d-1} N)$ plan from scratch. Total kernel time therefore grows as $T_{\mathrm{plan}}(N) + S \cdot T_{\mathrm{eval}}(N)$: dropping from $S = 201$ to $S = 1$ cuts kernel time by $17\times$ to $31\times$ while cutting `matmul` time by less than $3\times$, widening the kernel's relative lead by an order of magnitude at `permutations=0`.

Measured single-job cost breakdown on the CPU of the [README](../README.md#performance) (all times in milliseconds):

| Dimensions | Pooled points $N$ | `matmul` $P = 0$ (build / GEMM / fold = total) | `matmul` $P = 200$ (build / GEMM / fold = total) | Kernel (plan + $1\times$ eval = $P = 0$) | Kernel ($P = 200$) |
|---|---|---|---|---|---|
| 3 | 2,000 | 41.9 / 3.2 / 0.7 = 45.8 | 34.9 / 36.4 / 27.9 = 99.2 | 5.1 + 0.84 = 6.0 | 173.9 |
| 3 | 6,000 | 311 / 24.2 / 3.3 = 339 | 331 / 230 / 80.4 = 642 | 16.2 + 2.83 = 19.1 | 584 |
| 4 | 2,000 | 76.8 / 9.8 / 1.4 = 87.9 | 61.6 / 97.6 / 50.1 = 209 | 38.7 + 2.95 = 41.7 | 632 |
| 4 | 6,000 | 582 / 73.6 / 6.9 = 662 | 641 / 764 / 159 = 1,564 | 119 + 10.4 = 129 | 2,206 |
| 4 | 20,000 | 6,100 / 1,337 / 54 = 7,491 | 7,453 / 12,980 / 575 = 21,008 | 409 + 44.9 = 454 | 9,427 |

Because `permutations=0` removes the $201\times$ amortization of `matmul`, the crossover drops steeply when no relabellings are requested: in three dimensions the kernel wins at every size, and in four dimensions from about 800 pooled points on (routed at 1,024 under `method="auto"`, below which the 4-D plan build outweighs the tiny matrix product). With 200 relabellings, the two routes take the same time at about 6,000 pooled points with one job and 2,000 with four in three dimensions, and at about 8,200 pooled points with one job and 4,200 with four in four dimensions (routed at 8,192 in both dimensions); four jobs favour the kernel further because its threads evaluate independent splits against a read-only plan whereas the matrix products split the origins and contend on memory bandwidth.

| Dimensions | Pooled points | Relabellings | Jobs | Matrix products | Kernel |
|---|---|---|---|---|---|
| 4 | 1,000 | 0 | 1 | 32 ms | 19 ms |
| 4 | 6,000 | 0 | 1 | 701 ms | 111 ms |
| 4 | 20,000 | 0 | 1 | 8.07 s | 0.44 s |
| 4 | 6,000 | 200 | 1 | 1.63 s | 2.22 s |
| 4 | 6,000 | 200 | 4 | 0.82 s | 0.67 s |
| 4 | 8,000 | 200 | 1 | 3.00 s | 3.06 s |
| 4 | 20,000 | 200 | 1 | 22.2 s | 9.6 s |
| 4 | 20,000 | 200 | 4 | 12.4 s | 2.84 s |
| 4 | 100,000 | 200 | 4 | — | 20.4 s |

The times are the smallest of two or three calls on the CPU of the [README](../README.md#performance). The plan of the kernel holds 23.7 MB at 20,000 pooled points in four dimensions and 140 MB at 100,000; because the matrix products grow with the square of the pooled size from 12.4 s at 20,000 pooled points with four jobs, they would take about five minutes at 100,000 pooled points with four jobs, against 20.4 s for the kernel.

The counts are whole numbers. The 0/1 matrices are float32 and their products with the labels hold counts below $2^{24}$ exactly; the terms of the statistic are formed in int64 (`ksnd2s`) or in int32 (`ksnd2s_jax`, exact while $n_1 n_2 < 2^{31}$). Both backends therefore return the same statistic and compare the relabellings with the observed one exactly. `ksnd2s` draws its relabellings on the host from `numpy.random.default_rng(rng)`; `ksnd2s_jax` takes an integer `seed` and draws them with `jax.random` as the ranks of the random keys that it gives to the pooled points of a relabelling, so the p-values of the two are those of different relabellings.

### GPU block sizing and peak device memory

In `ksnd2s_jax`, `block_bytes` (default `2**28`, 256 MiB) budgets the $2^d - 1$ float32 indicator matrices of one device block, $(2^d - 1) \cdot r \cdot N \cdot 4$ bytes for $r$ origin rows and $N = n_1 + n_2$ pooled points. Actual peak device memory (`device.memory_stats()["peak_bytes_in_use"]`) on a Tesla V100 (CUDA 12, jax 0.4.30) is governed by two regimes:

- **Block-buffer regime (`_numerators`).** Inside each compiled block, XLA allocates the indicator matrices together with the boolean `below` tensor ($r N d$ bytes, about $11\%$ of the indicator budget in 3-D and $6.7\%$ in 4-D), the int32 `counts`/`orthant` tensors ($2^d r (S + 1) \cdot 4$ bytes, about $1\%$ at $N = 20{,}000, P = 200$ and $36\%$ at $N = 6{,}000, P = 2{,}000$), and 15–70 MiB of XLA/cuBLAS scratch. Above the relabelling floor, static XLA scratch (`compiled.memory_analysis().temp_size_in_bytes`) and total runtime peak VRAM stay within $1.05\times$ to $1.29\times$ of `block_bytes` for budgets of 256 MiB or more.
- **Relabelling-sort floor (`_split_labels`).** Before `_numerators` runs, drawing `permutations` random splits sorts a $(P, N)$ array of 32-bit random keys on the device, peaking at roughly 48 bytes per $(P, N)$ entry on CUDA: about 183 MiB at $N = 20{,}000, P = 200$, 917 MiB at $N = 100{,}000, P = 200$, and 550 MiB at $N = 6{,}000, P = 2{,}000$. Lowering `block_bytes` or `count_entries` below this floor does not reduce the call's peak device memory; it only shrinks the block height and slows the walk.

Measured on a Tesla V100-PCIE-32GB (jax 0.4.30, CUDA 12, fresh process per row, minimum of 5 timed batches; `count_entries=None` unless noted):

| Dimensions | Pooled points $N$ | Relabellings $P$ | `block_bytes` | `max_block_rows` | Block rows | XLA scratch | Peak VRAM | Time |
|---|---|---|---|---|---|---|---|---|
| 3 | 20,000 | 200 | 64 MiB | 1024 | 119 | 86 MiB | 183 MiB | 173 ms |
| 3 | 20,000 | 200 | 256 MiB | 1024 | 479 | 276 MiB | 307 MiB | 152 ms |
| 3 | 20,000 | 200 | 512 MiB | 1024 | 958 | 532 MiB | 563 MiB | 143 ms |
| 3 | 20,000 | 200 | 1,024 MiB | None | 1,917 | 1,045 MiB | 1,076 MiB | 135 ms |
| 3 | 100,000 | 200 | 64 MiB | 1024 | 23 | 152 MiB | 917 MiB | 5.29 s |
| 3 | 100,000 | 200 | 256 MiB | 1024 | 95 | 336 MiB | 917 MiB | 3.32 s |
| 3 | 100,000 | 200 | 512 MiB | 1024 | 191 | 592 MiB | 917 MiB | 3.20 s |
| 3 | 100,000 | 200 | 1,024 MiB | 1024 | 383 | 1,105 MiB | 1,260 MiB | 3.47 s |
| 4 | 6,000 | 200 | 256 MiB | 1024 | 745 | 273 MiB | 366 MiB | 37.9 ms |
| 4 | 6,000 | 200 | 512 MiB | 1024 | 1,024 | 372 MiB | 469 MiB | 35.6 ms |
| 4 | 6,000 | 200 | 1,024 MiB | None | 2,982 | 1,035 MiB | 1,044 MiB | 43.4 ms |
| 4 | 20,000 | 200 | 256 MiB | 1024 | 223 | 288 MiB | 319 MiB | 322 ms |
| 4 | 20,000 | 200 | 512 MiB | 1024 | 447 | 561 MiB | 592 MiB | 321 ms |
| 4 | 20,000 | 200 | 1,024 MiB | 1024 | 894 | 1,107 MiB | 1,138 MiB | 304 ms |
| 4 | 20,000 | 200 | 2,048 MiB | 1024 | 1,024 | 1,265 MiB | 1,297 MiB | 298 ms |
| 4 | 20,000 | 200 | 2,048 MiB | None | 1,789 | 2,199 MiB | 2,231 MiB | 304 ms |
| 4 | 20,000 | 0 | 256 MiB | 1024 | 223 | 281 MiB | 340 MiB | 142 ms |
| 4 | 20,000 | 0 | 512 MiB | 1024 | 447 | 546 MiB | 547 MiB | 96.2 ms |
| 4 | 100,000 | 200 | 256 MiB | 1024 | 44 | 349 MiB | 918 MiB | 9.98 s |
| 4 | 100,000 | 200 | 512 MiB | 1024 | 89 | 622 MiB | 918 MiB | 7.73 s |
| 4 | 100,000 | 200 | 1,024 MiB | 1024 | 178 | 1,164 MiB | 1,321 MiB | 7.43 s |
| 4 | 100,000 | 200 | 2,048 MiB | 1024 | 357 | 2,256 MiB | 2,413 MiB | 8.04 s |

The default `block_bytes=2**28` (256 MiB) with `max_block_rows=1024` stays within about 6% of peak throughput up to 20,000 pooled points while keeping peak VRAM around 310–370 MiB. Raising `block_bytes` to 512 MiB pays off most at 100,000 pooled points in 4-D (cutting 200 relabellings from 9.98 s to 7.73 s with zero increase above the 918 MiB relabelling-sort peak) and in 4-D with `permutations=0` (142 ms to 96 ms). Removing `max_block_rows=1024` adds device memory without speeding up 4-D (at $N = 20{,}000$, 1,024 capped rows take 298 ms at 1,297 MiB against 304 ms at 2,231 MiB uncapped; at $N = 6{,}000$, 35.6 ms against 43.4 ms). With many relabellings (4-D, $N = 6{,}000, P = 2{,}000$, 256 MiB budget), the `counts` tensor adds 91 MiB on top of the 256 MiB indicators (XLA scratch 347 MiB, total peak 550 MiB from the relabelling sort, 224 ms); setting `count_entries=2**21` or `2**19` drops block rows from 745 to 65 or 16 and slows execution to 321 ms or 576 ms while the 550 MiB sort peak remains unchanged.

## 5. References

- Fasano, G. & Franceschini, A. (1987). A multidimensional version of the Kolmogorov–Smirnov test. *Monthly Notices of the Royal Astronomical Society* 225, 155–170.
- Peacock, J. A. (1983). Two-dimensional goodness-of-fit testing in astronomy. *Monthly Notices of the Royal Astronomical Society* 202, 615–627.
- Phipson, B. & Smyth, G. K. (2010). Permutation P-values should never be zero: calculating exact P-values when permutations are randomly drawn. *Statistical Applications in Genetics and Molecular Biology* 9, Article 39.
- Press, W. H., Teukolsky, S. A., Vetterling, W. T. & Flannery, B. P. (2007). *Numerical Recipes: The Art of Scientific Computing*, 3rd edition, section 14.8. Cambridge University Press.
