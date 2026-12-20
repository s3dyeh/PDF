"""Prepare a retrieval export with configurable budgets, delimiter and optional tokenizer."""

import argparse
from pathlib import Path

from s3dyeh import RagChunking, parse
from s3dyeh.examples.sample import example_source


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path, nargs="?")
    cli.add_argument("--config", type=Path)
    cli.add_argument("--output", type=Path, help="New Markdown file")
    cli.add_argument("--audit", type=Path, help="New JSON audit file")
    cli.add_argument("--tokenizer", type=Path)
    cli.add_argument("--max-tokens", type=int, default=256)
    cli.add_argument("--separator", default="<<<CHUNK>>>")
    cli.add_argument("--detailed", action="store_true")
    args = cli.parse_args()
    policy = RagChunking(args.tokenizer, max_tokens=args.max_tokens) if args.tokenizer else None
    with example_source(args.source) as path:
        document = parse(path, config=args.config, ocr_mode="auto" if args.config else "txt", image_analysis=False)
        evidence = document.pre_ingest(max_chunk_tokens=args.max_tokens, languages=("ar", "en"))
        print("Released passages:", sum(1 for _ in evidence.retrieval_passages()))
        if args.output:
            evidence.save(args.output, separator=args.separator, detailed=args.detailed, chunking=policy)
            print("Saved retrieval Markdown:", args.output)
        else:
            print(evidence.rag_markdown(separator=args.separator, detailed=args.detailed, chunking=policy))
        if args.audit:
            evidence.save(args.audit)
            print("Saved audit:", args.audit)


if __name__ == "__main__":
    main()
