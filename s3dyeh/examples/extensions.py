"""Connect a custom document model and an in-memory writer."""

import argparse
import json
from collections.abc import Callable
from pathlib import Path

from s3dyeh import VLLM, DataWriter, parse
from s3dyeh.examples.sample import example_source
from s3dyeh.vision import Reading, Task


class MemoryWriter:
    def __init__(self) -> None:
        self.assets: dict[str, bytes] = {}

    def write(self, path: str, data: bytes) -> None:
        self.assets[path] = data


class CustomReader(VLLM):
    def __init__(self, handler: Callable[[bytes, Task], Reading]) -> None:
        super().__init__(provider="custom", model="offline-example")
        self.handler = handler

    def recognize(self, data: bytes, task: Task) -> Reading:
        return self.handler(data, task)

    def generate(self, prompt: str) -> str:
        return "[]"

    def request(self, phase: str, instruction: str, schema: dict, image: bytes, *, max_tokens: int = 6200) -> dict:
        if phase == "table_layout":
            request = json.loads(instruction.splitlines()[-1])
            return {"id": request["id"], "choices": []}
        raise ValueError("The offline example abstains from unsupported tasks")


def decline_visual_reading(data: bytes, task: Task) -> Reading:
    """Safe offline example; replace this function with an authorized model."""
    return "" if task == "formula" else []


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path, nargs="?")
    cli.add_argument("--config", type=Path)
    args = cli.parse_args()
    reader = CustomReader(decline_visual_reading)
    writer = MemoryWriter()
    writer_contract: DataWriter = writer
    with example_source(args.source) as path:
        document = parse(path, config=args.config, vllm=reader)
        document.save(writer_contract)
        evidence = document.pre_ingest(vllm=reader, source=path, review_tables=True, max_table_reviews=2)
        print("Assets:", sorted(writer.assets))
        print("Released passages:", sum(1 for _ in evidence.retrieval_passages()))
        print("Proposed relations:", len(evidence.triples))


if __name__ == "__main__":
    main()
