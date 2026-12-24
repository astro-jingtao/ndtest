"""Two-sample Kolmogorov-Smirnov and energy tests in any number of dimensions."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("ndtest")
except PackageNotFoundError:  # pragma: no cover - imported from a checkout without an install
    __version__ = "0.0.0"
