"""Enable `python -m drivevla <subcommand> ...`."""

from __future__ import annotations

from drivevla.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
