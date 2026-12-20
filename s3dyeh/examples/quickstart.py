"""Parse a real document or a generated PDF and inspect its text and tables."""

import argparse
from pathlib import Path

from s3dyeh import parse
from s3dyeh.examples.sample import example_source


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path, nargs="?")
    cli.add_argument("--output", type=Path, help="Optional empty export directory")
    args = cli.parse_args()
    with example_source(args.source) as path:
        document = parse(path, ocr_mode="txt", image_analysis=False)
        print(document.markdown())
        for table in document.tables:
            print("Table", table.locator, table.column_header_paths, table.cells)
        if args.output is not None:
            document.save(args.output)
            print("Saved", args.output)


if __name__ == "__main__":
    main()
