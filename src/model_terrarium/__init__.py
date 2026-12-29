"""Observability for what happens inside a language model. Start with core.load, core.trace and core.prove."""
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("model-terrarium")
except PackageNotFoundError:  # running from a source folder that isn't installed
    __version__ = "0"
