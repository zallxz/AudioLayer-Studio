"""AudioLayer Studio — detect, classify, separate and remove audio layers in AI-generated video."""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version

try:  # the installed distribution (pyproject.toml) is the single source of truth
    __version__ = _dist_version("audiolayer-studio")
except PackageNotFoundError:  # running from a source checkout that was never installed
    __version__ = "0.0.0+source"
