"""Fixtures shared by the test modules."""

import numpy as np
import pytest


@pytest.fixture
def reference_maxdist():
    """The statistic of one direction by its definition, in any number of dimensions.

    At every point of the first sample the space is cut into the 2^d orthants and the
    fractions of both samples in each orthant are compared. An orthant holds every point on
    its low edges, so a point sees the points that share a coordinate. The definition is
    evaluated in double precision, origin by origin, without sorting or matrix products, so
    it is slow and independent of every implementation in the package.
    """

    def reference(x1, x2):
        n1, dims = x1.shape
        largest = 0.0
        for i in range(n1):
            best = 0.0
            for mask in range(2**dims):
                # the dimensions of the mask hold the points at most the origin's coordinate
                sides1 = [(x1[:, m] <= x1[i, m]) == bool(mask >> m & 1) for m in range(dims)]
                sides2 = [(x2[:, m] <= x1[i, m]) == bool(mask >> m & 1) for m in range(dims)]
                f1 = np.mean(np.all(sides1, axis=0))
                f2 = np.mean(np.all(sides2, axis=0))
                difference = f1 - f2 - (1 / n1 if mask == 2**dims - 1 else 0.0)
                best = max(best, difference + 1 / n1, -difference)
            largest = max(largest, best)
        return largest

    return reference


@pytest.fixture
def reference_avgmaxdist(reference_maxdist):
    """The statistic of the test: the average of the two directions of the definition."""

    def reference(x1, x2):
        return (reference_maxdist(x1, x2) + reference_maxdist(x2, x1)) / 2

    return reference
