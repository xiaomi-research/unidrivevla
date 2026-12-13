"""CI wrapper executing the vendored NAVSIM 1.1 / 2.0 regression checks via run_checks.py."""

from __future__ import annotations

import sys
from pathlib import Path

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

import test_navsim_vendored


def main() -> int:
    test_navsim_vendored.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
