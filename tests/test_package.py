"""Tests of the package itself: its version and its typed marker."""

import importlib.metadata
from pathlib import Path

import ndtest


class TestPackage:
    def test_the_version_is_the_one_of_the_installed_metadata(self):
        # meson.build declares the version; the installed metadata carries it, and the
        # attribute reports that, as `pip show ndtest` does
        assert ndtest.__version__ == importlib.metadata.version("ndtest")

    def test_the_package_is_marked_typed(self):
        # PEP 561: the marker next to `__init__.py` tells type checkers to read the annotations
        assert (Path(ndtest.__file__).parent / "py.typed").is_file()
