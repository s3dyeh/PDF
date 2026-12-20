"""Process multiple documents with session reuse and per-document error handling."""

import argparse
from pathlib import Path

from s3dyeh import parse_many


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("sources", type=Path, nargs="+")
    cli.add_argument("--config", type=Path)
    args = cli.parse_args()
    failures = 0
    for path, result in parse_many(args.sources, config=args.config, image_analysis=False):
        if isinstance(result, Exception):
            failures += 1
            print("Failed", path, type(result).__name__, str(result))
        else:
            print(path, "pages:", len(result.pages), "tables:", len(result.tables))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
