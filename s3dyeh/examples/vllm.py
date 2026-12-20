"""Use the same configured VLLM to parse and prepare evidence."""

import argparse
import json
from pathlib import Path

from s3dyeh import VLLM, DocumentParser
from s3dyeh.examples.extensions import CustomReader, decline_visual_reading
from s3dyeh.examples.sample import example_source


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path, nargs="?")
    cli.add_argument("--config", type=Path, help="Enabled provider configuration. Omit for an offline example.")
    cli.add_argument("--review-tables", type=int, default=0, metavar="MAX_CALLS")
    cli.add_argument("--relations", action="store_true")
    args = cli.parse_args()
    model = VLLM.from_config(args.config) if args.config else CustomReader(decline_visual_reading)
    with example_source(args.source) as source, DocumentParser(config=args.config, vllm=model) as parser:
        document = parser.parse(source)
        evidence = document.pre_ingest(
            vllm=model, source=source, extract_triples=args.relations,
            review_tables=args.review_tables > 0, max_table_reviews=args.review_tables,
        )
        print(f"Model: {model.provider}/{model.model}")
        print(json.dumps(evidence.usage["vllm"], ensure_ascii=False, indent=2))
        print("Released passages:", sum(1 for _ in evidence.retrieval_passages()))


if __name__ == "__main__":
    main()
