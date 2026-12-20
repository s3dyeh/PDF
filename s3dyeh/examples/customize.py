"""Choose per-document parser settings and observe page processing decisions."""

import argparse
import json
from pathlib import Path

from s3dyeh import DocumentParser
from s3dyeh.examples.sample import example_source


def progress(completed: int, total: int) -> None:
    print(f"Pages: {completed}/{total}")


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path, nargs="?")
    cli.add_argument("--config", type=Path)
    cli.add_argument("--pages", default="1")
    cli.add_argument("--tier", choices=("auto", "flash", "basic", "standard", "advanced"), default="auto")
    cli.add_argument("--ocr-mode", choices=("auto", "txt", "ocr"), default="txt")
    cli.add_argument("--batch-size", type=int, default=10)
    cli.add_argument("--images", action="store_true")
    cli.add_argument("--preserve-styles", action="store_true")
    args = cli.parse_args()
    with example_source(args.source) as path, DocumentParser(
        tier=args.tier, config=args.config, ocr_mode=args.ocr_mode,
        batch_size=args.batch_size, image_analysis=args.images,
        on_progress=progress,
    ) as parser:
        document = parser.parse(path, page_range=args.pages, preserve_styles=args.preserve_styles)
        for page in document.pages:
            print(json.dumps({"page": page.page_idx + 1, "status": page.status, "processing": page.processing},
                             ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
