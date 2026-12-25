"""Hermes directory-plugin entry point.

`hermes plugins install <git url>` drops this repository into ~/.hermes/plugins/ and loads the
folder itself, calling ``register(ctx)`` here. The implementation lives in the
``context_mode_hermes`` package next to this file.

Hermes loads the folder by path without adding it to ``sys.path``, so a bare
``from context_mode_hermes import ...`` raises ModuleNotFoundError inside the plugin host (and
the loader swallows it — the plugin simply never registers). Put the plugin folder on the path
first, then import. The pip entry point (``hermes_agent.plugins``) still works for installs that
do ship the package into the environment.
"""
import os as _os
import sys as _sys

_HERE = _os.path.dirname(_os.path.abspath(__file__))
if _HERE not in _sys.path:
    _sys.path.insert(0, _HERE)

from context_mode_hermes import register  # noqa: E402

__version__ = "1.4.0"
