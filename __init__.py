"""Hermes directory-plugin entry point.

`hermes plugins install <git url>` drops this repository into ~/.hermes/plugins/ and loads the
folder itself, calling ``register(ctx)`` here. The implementation lives in the
``context_mode_hermes`` package, which is also shipped as a pip entry-point plugin
(``hermes_agent.plugins``); this file is what lets the same code install through Hermes' own
plugin mechanism, so it survives an update that publishes a new dependency generation.
"""
from context_mode_hermes import register  # noqa: F401

__version__ = "1.4.0"
