"""Entry point so `python -m pca` works. All the argument parsing lives in cli.py."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
