"""Module entrypoint for `python -m bondengine`."""

import sys

from bondengine.cli import main

if __name__ == "__main__":
    sys.exit(main())
