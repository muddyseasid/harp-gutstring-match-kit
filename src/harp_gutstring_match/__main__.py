"""Module execution entrypoint for `python3 -m harp_gutstring_match`."""

from __future__ import annotations

import sys

from .cli import main


def _run_entrypoint() -> None:
    """Invoke CLI main and propagate exit status cleanly."""
    exit_code = main(sys.argv[1:])
    if exit_code != 0:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    _run_entrypoint()
