"""Allow invoking the decision engine via ``python -m expertshell``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
